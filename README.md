# Road Accident Kaggle

This repository contains a notebook-based machine learning workflow for predicting `accident_risk` from road and environmental features.

## Kaggle Competition

- Competition: Road Accident Kaggle
- Competition URL: https://www.kaggle.com/competitions/playground-series-s5e10/overview

The main work is done in [road_accident.ipynb](road_accident.ipynb), including:
- data loading and basic cleaning
- exploratory data analysis (EDA)
- feature engineering
- preprocessing pipeline construction
- model training and hyperparameter search
- prediction export for Kaggle submissions

## Project Structure

- [road_accident.ipynb](road_accident.ipynb): End-to-end training and inference workflow
- [Datasets/train.csv](Datasets/train.csv): Training dataset
- [Datasets/test.csv](Datasets/test.csv): Test dataset used for submission predictions
- [Datasets/sample_submission.csv](Datasets/sample_submission.csv): Submission format reference
- [Datasets/submission*.csv](Datasets): Generated submissions
- [catboost_info](catboost_info): CatBoost training logs/artifacts

## Environment Setup

Recommended Python version: 3.10+

Install required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn xgboost lightgbm catboost scipy
```

If you are using Jupyter:

```bash
pip install notebook ipykernel
```

## How to Run

1. Open [road_accident.ipynb](road_accident.ipynb) in VS Code or Jupyter.
2. Run cells from top to bottom.
3. The notebook trains a pipeline and performs hyperparameter search using `RandomizedSearchCV`.
4. Final predictions are transformed back with `np.expm1` and saved as a CSV submission file (for example [Datasets/submission13.csv](Datasets/submission13.csv)).

## Current Modeling Notes

- Target transformation: `np.log1p(accident_risk)` during training.
- Core model family: `XGBRegressor` inside a scikit-learn `Pipeline`.
- Feature engineering includes interaction-style columns such as `score`, `cur_spd`, and weather/time combinations.

## Reproducibility Tips

- Keep dataset files in the same relative paths under [Datasets](Datasets).
- Use fixed `random_state` values already present in the notebook for stable results.
- If you update feature engineering, rerun the full notebook before generating a new submission file.

## Output

Submission files are written to the [Datasets](Datasets) folder in Kaggle-compatible format:
- `id`
- `accident_risk`
