import json

import joblib

import train


def test_dataset_is_complete():
    df = train.load_data()
    assert len(df) == 900
    assert set(df[train.TARGET]) == {"Happy", "Neutral", "Sad"}
    assert not df[train.NUMERIC + train.CATEGORICAL].isna().any().any()


def test_leaking_column_cannot_change_a_prediction():
    df = train.load_data()
    pipeline = train.build_pipeline(train.MODELS["Logistic Regression"]).fit(df, df[train.TARGET])
    changed = df.assign(**{train.LEAK: 1})
    assert (pipeline.predict(df) == pipeline.predict(changed)).all()


def test_saved_model_works_without_the_leaking_column():
    model = joblib.load(train.ROOT / "models/best_mood_classifier.pkl")
    df = train.load_data().drop(columns=[train.LEAK, train.TARGET])
    assert set(model.predict(df.head(20))) <= {"Happy", "Neutral", "Sad"}


def test_report_covers_both_experiments():
    metrics = json.loads((train.ROOT / "reports/metrics.json").read_text(encoding="utf-8"))
    for key in ("with_leak", "without_leak"):
        assert set(metrics[key]) == set(train.MODELS)
    assert metrics["saved_model"] in train.MODELS
