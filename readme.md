# Freight Rate Prediction - ML Engineer Assessment

## Objective

Predict `posted_rate` for the unlabeled validation loads and generate a rate chart for the fixed December 2025 scenario.

## Repository contents

- `ML_task.ipynb` - data exploration, preprocessing, model comparison, and prediction workflow.
- `train-test.csv` - 48,000 labeled loads from January through October 2025.
- `validation.csv` - 12,000 unlabeled loads dated November 2025.
- `validation-predictions-template.csv` - required validation prediction IDs and output format.
- `validation_predictions.csv` - completed validation predictions.
- `december-chart-inputs.csv` - 31 fixed December scenarios with predicted rates.
- `candidate_december.png` - fixed-scenario December prediction chart.
- `score.py` - output schema checks and December chart generation.

## Data preparation

The target is `posted_rate`. Model features include pickup and delivery locations and coordinates, distance, equipment, weight, date-derived features, `market_index`, and `quote_signal`.

The notebook found 300 missing training weights and 374 missing `market_index` values. It converted negative weights to absolute values and imputed missing weights and `market_index` values using medians from the labeled data. These choices assume negative weights are sign errors; that assumption should be verified against the source data. Unseen pickup and delivery categories were mapped to `Other`.

The December input contains only the fixed scenario fields and does not include coordinates, `market_index`, or `quote_signal`. The notebook derives coordinates from historical location records and fills the unavailable market features with labeled-data medians.

## Validation and model comparison

The notebook used a random 80/20 row split with `random_state=42`: 38,400 training rows and 9,600 holdout rows.

| Model | MAE | RMSE |
|---|---:|---:|
| Ridge Regression | 134.70 | 535.13 |
| LightGBM Regressor | 146.32 | 551.82 |
| CatBoost Regressor | **101.61** | **526.62** |

CatBoost had the lowest reported MAE and RMSE on this random holdout. The comparison used 500 iterations. The selected model was retrained on all 48,000 labeled rows using 600 iterations to generate the final predictions.

**Validation limitation:** the random split does not measure performance on a later month. The supplied validation data is from November, after the January-October labeled period. A chronological holdout would provide a more representative estimate of future-month performance. The metrics above are random-holdout results, not measured November validation scores.

The notebook also calculates imputation medians before making the random split, so holdout rows contribute to these preprocessing statistics. For a stricter evaluation, fit imputers separately within each training fold.

## Setup

Use Python 3.11 or later. Create an environment and install the listed dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

To reproduce the model workflow, open and run `ML_task.ipynb` in Jupyter or Google Colab. The notebook currently uses `/content/...` paths; update those paths to the repository location when running outside Colab. The notebook must be run to regenerate model predictions.

## Validate outputs and generate the chart

From the repository root, run:

```bash
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions december-chart-inputs.csv \
  --output-dir scorer_results
```

The scorer checks the prediction output schemas and creates `scorer_results/candidate_december.png`. It does not calculate model accuracy; final validation metrics are calculated by the assessment provider.
