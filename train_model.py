"""Model selection, training, evaluation, and artifact export for Car Resale Price Prediction."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "Car details v3.csv"
PREPROCESSED_CSV = BASE_DIR / "preprocessed_car_details.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

NUMERIC_FEATURES = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats",
]
CATEGORICAL_FEATURES = ["brand", "fuel", "seller_type", "transmission", "owner"]


def _extract_numeric(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    match = re.search(r"([0-9]+\.?[0-9]*)", str(value))
    return float(match.group(1)) if match else float("nan")


def _parse_torque_nm(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    cleaned = str(value).replace(",", "")
    match = re.search(r"([0-9]+\.?[0-9]*)", cleaned)
    if not match:
        return float("nan")
    val = float(match.group(1))
    if "kgm" in cleaned.lower() and val < 65.0:
        val *= 9.80665
    return round(val, 2)


def build_preprocessing_reference(raw_csv: Path) -> dict:
    """Recompute exact scaling/imputation params and per-model UI catalog from raw CSV."""
    raw_df = pd.read_csv(raw_csv).drop_duplicates().reset_index(drop=True)
    raw_df["brand"] = raw_df["name"].astype(str).str.strip().str.split().str[0]
    raw_df["mileage_num"] = raw_df["mileage"].apply(_extract_numeric)
    raw_df["engine_num"] = raw_df["engine"].apply(_extract_numeric)
    raw_df["max_power_num"] = raw_df["max_power"].apply(_extract_numeric)
    raw_df["torque_num"] = raw_df["torque"].apply(_parse_torque_nm)

    clean_num = raw_df[
        ["year", "km_driven", "mileage_num", "engine_num", "max_power_num", "torque_num", "seats"]
    ].copy()
    clean_num.columns = NUMERIC_FEATURES

    imputer = SimpleImputer(strategy="mean")
    imputed_vals = imputer.fit_transform(clean_num)
    scaler = StandardScaler()
    scaler.fit(imputed_vals)

    raw_df_clean = raw_df.copy()
    for i, col in enumerate(NUMERIC_FEATURES):
        raw_df_clean[col + "_clean"] = imputed_vals[:, i]

    # Linear mapping from torque -> engine / max_power for custom unknown car models
    torque_to_engine = LinearRegression().fit(
        raw_df_clean[["torque_clean"]], raw_df_clean["engine_clean"]
    )
    torque_to_power = LinearRegression().fit(
        raw_df_clean[["torque_clean"]], raw_df_clean["max_power_clean"]
    )

    # Build catalog of known car models for smooth homepage selection and spec lookup
    car_catalog: dict[str, dict] = {}
    for model_name, grp in raw_df_clean.groupby("name"):
        car_catalog[str(model_name)] = {
            "brand": str(grp["brand"].mode().iloc[0]),
            "year": int(round(grp["year_clean"].median())),
            "km_driven": int(round(grp["km_driven_clean"].median())),
            "mileage": round(float(grp["mileage_clean"].median()), 2),
            "engine": round(float(grp["engine_clean"].median()), 1),
            "max_power": round(float(grp["max_power_clean"].median()), 1),
            "torque": round(float(grp["torque_clean"].median()), 1),
            "seats": int(round(grp["seats_clean"].mode().iloc[0])),
            "transmission": str(grp["transmission"].mode().iloc[0]),
            "fuel": str(grp["fuel"].mode().iloc[0]),
            "seller_type": str(grp["seller_type"].mode().iloc[0]),
            "owner": str(grp["owner"].mode().iloc[0]),
            "avg_price": round(float(grp["selling_price"].mean()), 0),
            "count": int(len(grp)),
        }

    brand_defaults: dict[str, dict] = {}
    for brand, grp in raw_df_clean.groupby("brand"):
        brand_defaults[str(brand)] = {
            "engine": round(float(grp["engine_clean"].median()), 1),
            "max_power": round(float(grp["max_power_clean"].median()), 1),
            "fuel": str(grp["fuel"].mode().iloc[0]),
        }

    return {
        "imputer_means": {col: float(val) for col, val in zip(NUMERIC_FEATURES, imputer.statistics_)},
        "scaler_mean": {col: float(val) for col, val in zip(NUMERIC_FEATURES, scaler.mean_)},
        "scaler_scale": {col: float(val) for col, val in zip(NUMERIC_FEATURES, scaler.scale_)},
        "brands": sorted(raw_df_clean["brand"].unique().tolist()),
        "car_catalog": car_catalog,
        "brand_defaults": brand_defaults,
        "torque_to_engine_coef": [float(torque_to_engine.coef_[0]), float(torque_to_engine.intercept_)],
        "torque_to_power_coef": [float(torque_to_power.coef_[0]), float(torque_to_power.intercept_)],
    }


def train_and_evaluate() -> dict:
    """Compare regression models on preprocessed_car_details.csv and save best model."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(PREPROCESSED_CSV)

    X = df.drop(columns=["selling_price"])
    y = df["selling_price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Extra Trees Regressor": ExtraTreesRegressor(
            n_estimators=250, random_state=42, n_jobs=-1
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=250, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=5, random_state=42
        ),
    }

    comparison: list[dict] = []
    trained_models: dict[str, object] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        y_pred = estimator.predict(X_test)
        r2 = float(r2_score(y_test, y_pred))
        rmse = float(root_mean_squared_error(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        cv_scores = cross_val_score(estimator, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        comparison.append(
            {
                "model": name,
                "r2_score": round(r2, 4),
                "cv_r2_mean": round(float(cv_scores.mean()), 4),
                "rmse": round(rmse, 2),
                "mae": round(mae, 2),
            }
        )
        trained_models[name] = estimator
        predictions[name] = y_pred

    comparison.sort(key=lambda row: row["r2_score"], reverse=True)
    best_entry = comparison[0]
    best_name = best_entry["model"]
    best_model = trained_models[best_name]
    best_pred = predictions[best_name]

    # Feature importances (aggregated cleanly for readable plots + raw columns)
    raw_importances = getattr(best_model, "feature_importances_", None)
    feature_importance_rows = []
    if raw_importances is not None:
        for col, imp in zip(X.columns, raw_importances):
            feature_importance_rows.append({"feature": col, "importance": float(imp)})
        feature_importance_rows.sort(key=lambda item: item["importance"], reverse=True)

    ref = build_preprocessing_reference(RAW_CSV)

    bundle = {
        "best_model_name": best_name,
        "model": best_model,
        "feature_columns": list(X.columns),
        "numeric_features": NUMERIC_FEATURES,
        "comparison": comparison,
        "best_metrics": best_entry,
        "eval_y_test": y_test.to_numpy(dtype=float),
        "eval_y_pred": np.asarray(best_pred, dtype=float),
        "feature_importances": feature_importance_rows,
        "reference": ref,
    }

    joblib_path = ARTIFACTS_DIR / "car_price_model.joblib"
    joblib.dump(bundle, joblib_path, compress=3)

    metrics_path = ARTIFACTS_DIR / "model_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_name,
                "best_metrics": best_entry,
                "comparison": comparison,
                "top_features": feature_importance_rows[:12],
                "dataset_rows": int(len(df)),
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
            },
            f,
            indent=2,
        )

    print("Model Comparison (sorted by Test R2):")
    for row in comparison:
        print(
            f"  {row['model']:28s} | Test R2={row['r2_score']:.4f} | "
            f"CV R2={row['cv_r2_mean']:.4f} | RMSE={row['rmse']:,.0f} | MAE={row['mae']:,.0f}"
        )
    print(f"\nSelected Best Model: {best_name} (Test R2={best_entry['r2_score']:.4f})")
    print(f"Saved model bundle to {joblib_path}")
    return bundle


if __name__ == "__main__":
    train_and_evaluate()
