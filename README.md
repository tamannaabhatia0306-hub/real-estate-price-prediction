# Real Estate Price Prediction with Feature Engineering

A reproducible machine-learning project that predicts median house values using the California Housing dataset.

> **Dataset note:** The project uses `fetch_california_housing` from scikit-learn. The first run downloads the public dataset from the source configured by scikit-learn and caches it locally. No dataset is fabricated or included in this repository.

## Project goals

- Explore and understand a real-world housing dataset.
- Check data quality and inspect distributions and relationships.
- Engineer interpretable housing-related features.
- Compare a baseline model with nonlinear models.
- Evaluate predictions using MAE, RMSE and R².
- Save the best fitted pipeline and a metrics report.

## Repository structure

```text
real-estate-price-prediction/
├── data/
│   ├── raw/                 # optional local copies; ignored by Git
│   └── processed/           # generated outputs; ignored by Git
├── notebooks/
│   └── 01_real_estate_eda_and_modeling.ipynb
├── reports/                 # generated metrics and plots
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── features.py
│   └── train.py
├── tests/
│   └── test_features.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

Python 3.10–3.12 is recommended.

### Windows (PowerShell)

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

From the repository root:

```bash
python -m src.train
```

The script will:
1. Load the California Housing dataset.
2. Create a reproducible train/test split.
3. Engineer additional features.
4. Fit a `DummyRegressor` baseline, `LinearRegression`, `RandomForestRegressor` and `HistGradientBoostingRegressor`.
5. Compare the models on the held-out test set.
6. Save the best pipeline to `reports/best_model.joblib`, metrics to `reports/model_metrics.csv`, and a comparison plot to `reports/model_comparison.png`.

The test set is used only for final comparison, not for fitting.

## Dataset and target

The dataset contains 20,640 California census-block-group observations and eight numeric input features. The target is median house value, expressed in units of $100,000. It is a historical teaching dataset, not a live property listing feed. The target has a documented upper cap, so predictions at the upper end should be interpreted carefully.

Original dataset documentation:
- https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset

## Feature engineering

The pipeline adds:
- `rooms_per_person_proxy` = average rooms / average occupants
- `bedrooms_per_room` = average bedrooms / average rooms
- `bedrooms_per_person_proxy` = average bedrooms / average occupants

Ratios are calculated safely to avoid division by zero. The original columns are retained.

## Evaluation

- **MAE:** average absolute prediction error, in target units.
- **RMSE:** square root of mean squared error; penalizes larger errors more strongly.
- **R²:** proportion of target variance explained by the model relative to a mean-prediction baseline.

Do not compare models using a metric alone. Inspect residuals, data limitations and the target cap as well.

## Reproducibility

- Fixed random seed (`42`) for the split and estimators where applicable.
- All preprocessing and feature engineering are part of the fitted scikit-learn pipeline.
- The fitted pipeline is saved with `joblib`.
- Package versions are bounded in `requirements.txt`.

## Limitations and responsible use

This is an educational regression project. The dataset is historical, geographically limited to California, aggregated at census-block-group level, and does not represent individual property transactions. It may encode historical geographic and socioeconomic disparities. It should not be used to set real-world property prices, make lending decisions, or assess individuals.

## Suggested next improvements

1. Add cross-validation and hyperparameter tuning using training data only.
2. Compare permutation importance with model-based feature importance.
3. Inspect residuals by location and target-value range.
4. Try a newer, property-level dataset with clear licensing and provenance.
5. Package a small prediction interface after validating the model.

## Author

Add your name, internship batch and project date here before publishing. Clearly disclose any AI assistance in accordance with your internship's rules.
