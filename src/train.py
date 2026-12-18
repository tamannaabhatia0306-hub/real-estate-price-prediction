"""Train, compare, evaluate and persist housing price regression models."""
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import load_housing_data
from src.features import HousingFeatureEngineer


RANDOM_STATE = 42
ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def build_models():
    """Return candidate estimators. Feature engineering is inside each pipeline."""
    candidates = {
        "Dummy baseline": DummyRegressor(strategy="mean"),
        "Linear regression": LinearRegression(),
        "Random forest": RandomForestRegressor(
            n_estimators=180, min_samples_leaf=2, random_state=RANDOM_STATE,
            n_jobs=-1
        ),
        "Hist gradient boosting": HistGradientBoostingRegressor(
            max_iter=180, learning_rate=0.08, max_leaf_nodes=20,
            l2_regularization=0.1, random_state=RANDOM_STATE
        ),
    }
    return {
        name: Pipeline([
            ("feature_engineering", HousingFeatureEngineer()),
            ("regressor", estimator),
        ])
        for name, estimator in candidates.items()
    }


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    X, y, _ = load_housing_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    rows = []
    fitted_models = {}
    for name, pipeline in build_models().items():
        print(f"Training: {name}")
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        rows.append({
            "model": name,
            "mae": mean_absolute_error(y_test, predictions),
            "rmse": rmse,
            "r2": r2_score(y_test, predictions),
        })
        fitted_models[name] = pipeline

    metrics = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    metrics.to_csv(REPORTS / "model_metrics.csv", index=False)

    best_name = metrics.loc[0, "model"]
    best_model = fitted_models[best_name]
    joblib.dump(best_model, REPORTS / "best_model.joblib")

    best_predictions = best_model.predict(X_test)
    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, best_predictions, alpha=0.25, s=12)
    low = min(float(y_test.min()), float(best_predictions.min()))
    high = max(float(y_test.max()), float(best_predictions.max()))
    plt.plot([low, high], [low, high], linestyle="--")
    plt.xlabel("Actual median house value ($100,000 units)")
    plt.ylabel("Predicted median house value ($100,000 units)")
    plt.title(f"Actual vs predicted — {best_name}")
    plt.tight_layout()
    plt.savefig(REPORTS / "model_comparison.png", dpi=160)
    plt.close()

    summary = {
        "best_model": best_name,
        "selection_metric": "lowest test RMSE",
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "target_unit": "$100,000",
        "metrics": metrics.to_dict(orient="records"),
    }
    (REPORTS / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\nModel comparison (held-out test set):")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print(f"\nBest model: {best_name}")
    print(f"Artifacts saved in: {REPORTS}")


if __name__ == "__main__":
    main()
