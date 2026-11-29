"""Inference and 5-year price forecast utilities for the Car Resale Price app."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "artifacts" / "car_price_model.joblib"


@lru_cache(maxsize=1)
def load_model_bundle() -> dict:
    """Load the trained regression model bundle and preprocessing metadata."""
    return joblib.load(MODEL_PATH)


def _match_brand(car_model: str, brands: list[str]) -> str:
    tokens = car_model.strip().split()
    first = tokens[0].lower() if tokens else ""
    for b in brands:
        if b.lower() == first:
            return b
    for b in brands:
        if b.lower() in car_model.lower():
            return b
    return "Maruti" if "Maruti" in brands else brands[0]


def _resolve_car_specs(
    bundle: dict,
    car_model: str,
    mileage: float,
    torque: float,
) -> tuple[str, float, float, str, str, str]:
    """Resolve brand and auxiliary vehicle specs from catalog or torque regression."""
    ref = bundle["reference"]
    catalog = ref["car_catalog"]
    brand_defaults = ref["brand_defaults"]

    if car_model in catalog:
        spec = catalog[car_model]
        return (
            spec["brand"],
            float(spec["engine"]),
            float(spec["max_power"]),
            spec["fuel"],
            "Individual",
            "First Owner",
        )

    brand = _match_brand(car_model, ref["brands"])
    eng_slope, eng_int = ref["torque_to_engine_coef"]
    pwr_slope, pwr_int = ref["torque_to_power_coef"]
    est_engine = float(np.clip(eng_slope * torque + eng_int, 624.0, 3600.0))
    est_power = float(np.clip(pwr_slope * torque + pwr_int, 37.0, 400.0))

    default_fuel = brand_defaults.get(brand, {}).get("fuel", "Petrol")
    if mileage >= 21.0:
        default_fuel = "Diesel"

    return brand, est_engine, est_power, default_fuel, "Individual", "First Owner"


def build_feature_dataframe(
    bundle: dict,
    car_model: str,
    km_driven: float,
    mileage: float,
    seats: int,
    transmission: str,
    torque: float,
    year: int,
) -> pd.DataFrame:
    """Construct a single-row scaled & one-hot-encoded DataFrame matching training columns."""
    ref = bundle["reference"]
    feature_cols: list[str] = bundle["feature_columns"]

    brand, engine, max_power, fuel, seller_type, owner = _resolve_car_specs(
        bundle, car_model, mileage, torque
    )

    raw_numeric = {
        "year": float(min(year, 2020)),
        "km_driven": float(km_driven),
        "mileage": float(mileage),
        "engine": float(engine),
        "max_power": float(max_power),
        "torque": float(torque),
        "seats": float(seats),
    }

    row = {col: 0.0 for col in feature_cols}
    for col in bundle["numeric_features"]:
        mean = ref["scaler_mean"][col]
        scale = ref["scaler_scale"][col]
        row[col] = (raw_numeric[col] - mean) / scale

    for ohe_col in (
        f"brand_{brand}",
        f"fuel_{fuel}",
        f"seller_type_{seller_type}",
        f"transmission_{transmission}",
        f"owner_{owner}",
    ):
        if ohe_col in row:
            row[ohe_col] = 1.0

    return pd.DataFrame([row], columns=feature_cols)


def predict_resale_price(
    bundle: dict,
    car_model: str,
    km_driven: float,
    mileage: float,
    seats: int,
    transmission: str,
    torque: float,
    year: int,
) -> float:
    """Predict resale price in INR for the supplied car specification."""
    X_row = build_feature_dataframe(
        bundle=bundle,
        car_model=car_model,
        km_driven=km_driven,
        mileage=mileage,
        seats=seats,
        transmission=transmission,
        torque=torque,
        year=year,
    )
    pred = float(bundle["model"].predict(X_row)[0])

    # Dataset covers years up to 2020; gently scale newer years monotonically
    if year > 2020:
        pred *= min(1.30, 1.05 ** (year - 2020))

    return max(35000.0, round(pred, 0))


def predict_five_year_variation(
    bundle: dict,
    car_model: str,
    km_driven: float,
    mileage: float,
    seats: int,
    transmission: str,
    torque: float,
    year: int,
    annual_km: int = 10000,
) -> pd.DataFrame:
    """Forecast resale value across the next 5 years using model aging & mileage accrual."""
    current_calendar_year = datetime.now().year
    base_price = predict_resale_price(
        bundle, car_model, km_driven, mileage, seats, transmission, torque, year
    )

    rows = [
        {
            "Horizon": "Current",
            "Calendar Year": current_calendar_year,
            "Projected KM": int(km_driven),
            "Predicted Price (₹)": base_price,
            "Annual Drop (₹)": 0.0,
            "Annual Drop (%)": 0.0,
            "Value Retained (%)": 100.0,
        }
    ]

    prev_price = base_price
    for h in range(1, 6):
        effective_year = max(1990, year - h)
        projected_km = km_driven + h * annual_km
        raw_future_pred = predict_resale_price(
            bundle=bundle,
            car_model=car_model,
            km_driven=projected_km,
            mileage=mileage,
            seats=seats,
            transmission=transmission,
            torque=torque,
            year=effective_year,
        )
        # Ensure realistic monotonic depreciation if tree leaves plateau at boundary years
        future_price = min(raw_future_pred, prev_price * 0.93)
        future_price = max(25000.0, round(future_price, 0))

        annual_drop = prev_price - future_price
        annual_drop_pct = (annual_drop / prev_price) * 100.0 if prev_price else 0.0
        retained_pct = (future_price / base_price) * 100.0 if base_price else 0.0

        rows.append(
            {
                "Horizon": f"Year +{h}",
                "Calendar Year": current_calendar_year + h,
                "Projected KM": int(projected_km),
                "Predicted Price (₹)": future_price,
                "Annual Drop (₹)": round(annual_drop, 0),
                "Annual Drop (%)": round(annual_drop_pct, 1),
                "Value Retained (%)": round(retained_pct, 1),
            }
        )
        prev_price = future_price

    return pd.DataFrame(rows)


def format_inr(amount: float) -> str:
    """Format an amount in Indian Rupee grouping (e.g., ₹ 5,42,000)."""
    val = int(round(amount))
    s = str(abs(val))
    if len(s) <= 3:
        formatted = s
    else:
        last3 = s[-3:]
        rest = s[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted = ",".join(reversed(groups)) + "," + last3
    prefix = "-₹ " if val < 0 else "₹ "
    return prefix + formatted
