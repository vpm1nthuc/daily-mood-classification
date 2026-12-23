"""Train and evaluate the mood classifier, with and without the leaking column.

Run:  python train.py
Writes reports/metrics.json, reports/figures/*.png and models/best_mood_classifier.pkl.
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/processed/Morning_Routine_With_Weather.csv"
SEED = 42

TARGET = "Mood"
LEAK = "Productivity Score (1-10)"
NUMERIC = [
    "Sleep Duration (hrs)", "Meditation (mins)", "Exercise (mins)",
    "wake_minutes", "prep_time", "total_wellness_time", "day_of_week",
    "temp_mean", "rain_sum", "note_sentiment", "note_length", "note_complexity",
]
CATEGORICAL = ["Breakfast Type", "Journaling (Y/N)"]

MODELS = {
    "Majority class": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, min_samples_leaf=5, random_state=SEED
    ),
}


def load_data(path=DATA):
    df = pd.read_csv(path)
    df["prep_time"] = df["work_start_minutes"] - df["wake_minutes"]
    df["total_wellness_time"] = df["Meditation (mins)"] + df["Exercise (mins)"]
    return df


def build_pipeline(model, with_leak=False):
    # The transformer drops every column it does not name, so LEAK is only used when asked for.
    numeric = NUMERIC + ([LEAK] if with_leak else [])
    preprocess = ColumnTransformer([
        ("numeric", StandardScaler(), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    return make_pipeline(preprocess, model)


def evaluate(df, with_leak):
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    results = {}
    for name, model in MODELS.items():
        scores = cross_validate(
            build_pipeline(model, with_leak), df, df[TARGET],
            cv=folds, scoring=["accuracy", "f1_macro"],
        )
        results[name] = {
            metric: {
                "mean": round(float(np.mean(scores[f"test_{metric}"])), 4),
                "std": round(float(np.std(scores[f"test_{metric}"])), 4),
            }
            for metric in ("accuracy", "f1_macro")
        }
    return results


def plot_comparison(metrics, path):
    names = list(MODELS)
    positions = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    for offset, key, label, color in (
        (-0.2, "with_leak", "With Productivity Score", "#9ca3af"),
        (0.2, "without_leak", "Without Productivity Score", "#2563eb"),
    ):
        values = [metrics[key][name]["accuracy"]["mean"] for name in names]
        ax.bar_label(ax.bar(positions + offset, values, 0.38, label=label, color=color), fmt="%.2f")
    ax.set_xticks(positions, names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy (5-fold CV, 3 repeats)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    df = load_data()
    metrics = {
        "rows": len(df),
        "with_leak": evaluate(df, with_leak=True),
        "without_leak": evaluate(df, with_leak=False),
    }

    candidates = {k: v for k, v in metrics["without_leak"].items() if k != "Majority class"}
    best = max(candidates, key=lambda name: candidates[name]["f1_macro"]["mean"])
    metrics["saved_model"] = best
    pipeline = build_pipeline(MODELS[best])

    figures = ROOT / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    plot_comparison(metrics, figures / "leakage_comparison.png")
    predicted = cross_val_predict(
        pipeline, df, df[TARGET], cv=StratifiedKFold(5, shuffle=True, random_state=SEED)
    )
    display = ConfusionMatrixDisplay.from_predictions(
        df[TARGET], predicted, cmap="Blues", colorbar=False
    )
    display.ax_.set_title(f"{best}, without Productivity Score")
    display.figure_.tight_layout()
    display.figure_.savefig(figures / "confusion_matrix.png", dpi=150)
    plt.close(display.figure_)

    (ROOT / "reports/metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    joblib.dump(pipeline.fit(df, df[TARGET]), ROOT / "models/best_mood_classifier.pkl")

    for key in ("with_leak", "without_leak"):
        print(key)
        for name, result in metrics[key].items():
            acc, f1 = result["accuracy"], result["f1_macro"]
            print(f"  {name:20} accuracy {acc['mean']:.3f} ± {acc['std']:.3f}   macro F1 {f1['mean']:.3f}")
    print("Saved:", best)


if __name__ == "__main__":
    main()
