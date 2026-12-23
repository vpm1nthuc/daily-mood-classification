# Daily Mood Classification

Predicts a day's mood (Happy, Neutral, Sad) from sleep, morning routine, journal notes and weather. The main lesson of the project is data leakage: one column made the models look almost perfect, and removing it shows what they can really do.

![Accuracy with and without the leaking column](reports/figures/leakage_comparison.png)

## Results

Accuracy from 5-fold cross-validation repeated 3 times on 900 days:

| Model | With `Productivity Score` | Without it |
| --- | ---: | ---: |
| Majority class (baseline) | 35.0% | 35.0% |
| Logistic Regression | 92.1% | **75.3% ± 2.1** |
| Decision Tree | 99.9% | 72.5% |
| Random Forest | 99.4% | 74.9% |

`Productivity Score` almost determines `Mood` in this dataset (correlation about 0.88) and would not be known before the day ends, so it is excluded. The saved model is the Logistic Regression without it: macro F1 74.4%.

A single 80/20 split in the notebook gives 78.3% accuracy and 78.1% macro F1. The cross-validated figure above is the more reliable one.

Most errors involve Neutral; Happy and Sad are rarely confused with each other ([confusion matrix](reports/figures/confusion_matrix.png)). All numbers are in [reports/metrics.json](reports/metrics.json).

## Run

Python 3.12.

```bash
git clone https://github.com/vpm1nthuc/daily-mood-classification.git
cd daily-mood-classification
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python train.py               # rebuilds the metrics, figures and model
python -m pytest
```

## Files

| Path | Content |
| --- | --- |
| `train.py` | Features, models, evaluation and figures |
| `notebooks/daily_mood_classification.ipynb` | Exploration: data checks, weather lookup, feature ideas, tuning |
| `data/raw/`, `data/processed/` | Original data, and the same data with note and weather features |
| `models/best_mood_classifier.pkl` | Trained pipeline, needs the scikit-learn version in `requirements.txt` |

## Limits

- The notes read like randomly generated words, so the text features carry little meaning and the dataset is probably synthetic. The scores say nothing certain about real people.
- Weather is for Ho Chi Minh City, which is an assumption; the dataset does not say where it was recorded.
- This is a learning project, not a tool for assessing mental health.
