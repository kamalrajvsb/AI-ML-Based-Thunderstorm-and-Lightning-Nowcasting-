"""
ml_models/preprocessing.py
Module 2 – Data Preprocessing & Module 3 – Data Integration.

Steps performed:
1. Load Weather Model, Radar, Satellite, and Lightning CSV datasets.
2. Parse timestamps cleanly & standardize column types.
3. Remove duplicate rows based on (timestamp, location_name).
4. Validate physical ranges (e.g., humidity 0-100%, reflectivity >= 0 dBZ).
5. Handle missing values carefully (median imputation for numeric sensor gaps,
   note: model-level imputers are also used inside scikit-learn Pipelines to
   avoid any leakage during train/test evaluation).
6. Integrate all 4 atmospheric datasets aligned on timestamp + location_name.
7. Save the integrated CSV to datasets/processed/integrated_atmospheric_data.csv.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import numpy as np

from config import Config
from backend.data_collection import generate_training_datasets


def _clean_dataframe(df: pd.DataFrame, name: str) -> tuple[pd.DataFrame, dict]:
    """Clean an individual source DataFrame and return (cleaned_df, audit_stats)."""
    stats = {"source": name, "raw_rows": len(df)}

    # Convert timestamp to standard datetime
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    bad_ts = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"])
    stats["dropped_bad_timestamps"] = bad_ts

    # Clean location text
    df["location_name"] = df["location_name"].astype(str).str.strip()

    # Drop exact duplicate observations per timestamp & location
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["timestamp", "location_name"], keep="first")
    stats["duplicates_removed"] = before_dedup - len(df)

    # Track missing values before cleaning
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    missing_before = int(df[num_cols].isna().sum().sum()) if num_cols else 0
    stats["missing_values_detected"] = missing_before

    # Physical range validation (clamp extreme sensor glitches instead of blind drops)
    range_rules = {
        "humidity_pct": (0.0, 100.0),
        "cloud_cover_pct": (0.0, 100.0),
        "wind_speed_kmh": (0.0, 200.0),
        "wind_direction_deg": (0.0, 360.0),
        "storm_direction_deg": (0.0, 360.0),
        "pressure_hpa": (870.0, 1085.0),
        "precipitation_mm": (0.0, 250.0),
        "reflectivity_dbz": (0.0, 75.0),
        "rainfall_rate_mmh": (0.0, 250.0),
        "echo_top_km": (0.0, 22.0),
        "convective_index": (0.0, 1.0),
        "strike_count": (0, 500),
    }
    for col, (lo, hi) in range_rules.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=lo, upper=hi)

    # Sort chronologically for time-safe splits
    df = df.sort_values(["timestamp", "location_name"]).reset_index(drop=True)
    stats["clean_rows"] = len(df)
    return df, stats


def load_and_integrate_datasets(force_regenerate: bool = False) -> tuple[pd.DataFrame, dict]:
    """
    Execute Modules 2 & 3 end-to-end.
    Returns (integrated_df, report_dict).
    """
    paths = generate_training_datasets(force=force_regenerate)

    weather_raw = pd.read_csv(paths["weather_model"])
    radar_raw = pd.read_csv(paths["radar"])
    sat_raw = pd.read_csv(paths["satellite"])
    light_raw = pd.read_csv(paths["lightning"])

    weather_clean, w_stats = _clean_dataframe(weather_raw, "weather_model")
    radar_clean, r_stats = _clean_dataframe(radar_raw, "radar")
    sat_clean, s_stats = _clean_dataframe(sat_raw, "satellite")
    light_clean, l_stats = _clean_dataframe(light_raw, "lightning")

    # Drop duplicate geo/metadata columns before merging so column names stay tidy
    join_keys = ["timestamp", "location_name"]

    radar_cols = join_keys + [
        "reflectivity_dbz", "rainfall_rate_mmh", "storm_speed_kmh",
        "storm_direction_deg", "echo_top_km",
    ]
    sat_cols = join_keys + [
        "cloud_top_temp_c", "ir_brightness_k", "convective_index",
    ]
    light_cols = join_keys + [
        "strike_count", "flash_density", "peak_current_ka",
        "polarity", "distance_km", "lightning_occurred",
    ]

    merged = (
        weather_clean
        .merge(radar_clean[radar_cols], on=join_keys, how="inner")
        .merge(sat_clean[sat_cols], on=join_keys, how="inner")
        .merge(light_clean[light_cols], on=join_keys, how="inner")
    )

    # Distance is NaN when no lightning occurred; fill with safe far-field value (100 km)
    if "distance_km" in merged.columns:
        merged["distance_km"] = merged["distance_km"].fillna(100.0)

    # Fill remaining rare numeric missing values? We leave weather/radar/sat NaNs to the
    # scikit-learn Pipeline SimpleImputer (fitted ONLY on training rows = zero leakage!)
    merged = merged.sort_values("timestamp").reset_index(drop=True)

    # Save integrated file for transparency & EDA notebook
    out_path = Config.PROCESSED_DATA_DIR / "integrated_atmospheric_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)

    report = {
        "integrated_path": str(out_path),
        "integrated_rows": int(len(merged)),
        "integrated_columns": int(merged.shape[1]),
        "sources": [w_stats, r_stats, s_stats, l_stats],
        "missing_values_remaining": int(merged.isna().sum().sum()),
        "thunderstorm_positive_rate": round(float(merged["thunderstorm_occurred"].mean()), 4),
        "lightning_positive_rate": round(float(merged["lightning_occurred"].mean()), 4),
    }
    return merged, report


if __name__ == "__main__":
    df, rep = load_and_integrate_datasets()
    print("Integration complete:")
    print(f"  Rows: {rep['integrated_rows']}, Columns: {rep['integrated_columns']}")
    print(f"  Thunderstorm rate: {rep['thunderstorm_positive_rate']:.2%}")
    print(f"  Lightning rate:    {rep['lightning_positive_rate']:.2%}")
    print(f"  Saved to: {rep['integrated_path']}")

