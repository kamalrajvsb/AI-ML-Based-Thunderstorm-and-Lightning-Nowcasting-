"""
ml_models/feature_extraction.py
Module 4 – Atmospheric Feature Engineering.

Extracts meaningful meteorological features from the integrated dataset:
- Pressure anomaly (drop below standard 1013.25 hPa hints at storm lows)
- Dew point estimate (Magnus approximation from temperature & humidity)
- Moisture-temperature dew-point spread (smaller spread = saturated air)
- Wind vector components (sin/cos of wind direction for ML friendliness)
- Time-of-day cyclical encoding (hour_sin, hour_cos)
- Log-transformed lightning strike count (handles skewed strike bursts)
- Radar-Satellite convective energy index
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Exact ordered feature lists used consistently during BOTH training and inference
THUNDERSTORM_FEATURES = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "wind_u",
    "wind_v",
    "pressure_hpa",
    "pressure_anomaly_hpa",
    "precipitation_mm",
    "cloud_cover_pct",
    "dew_point_spread_c",
    "reflectivity_dbz",
    "rainfall_rate_mmh",
    "storm_speed_kmh",
    "echo_top_km",
    "cloud_top_temp_c",
    "convective_index",
    "radar_sat_energy",
    "hour_sin",
    "hour_cos",
]

LIGHTNING_FEATURES = [
    "temperature_c",
    "humidity_pct",
    "wind_speed_kmh",
    "pressure_hpa",
    "pressure_anomaly_hpa",
    "precipitation_mm",
    "cloud_cover_pct",
    "reflectivity_dbz",
    "echo_top_km",
    "cloud_top_temp_c",
    "convective_index",
    "radar_sat_energy",
    "log_strike_count",
    "flash_density",
    "distance_km",
    "hour_sin",
    "hour_cos",
]


def _estimate_dew_point_c(temp_c: pd.Series, humidity_pct: pd.Series) -> pd.Series:
    """Simple Magnus-Tetens approximation for atmospheric dew point (°C)."""
    a, b = 17.27, 237.7
    rh = np.clip(humidity_pct.fillna(60.0), 1.0, 100.0) / 100.0
    t = temp_c.fillna(26.0)
    alpha = (a * t) / (b + t) + np.log(rh)
    return (b * alpha) / (a - alpha)


def extract_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived atmospheric features without altering row ordering or using targets.
    Works on both full historical DataFrames and single-row live prediction inputs.
    """
    out = df.copy()

    # Ensure timestamp is datetime so we can pull hour-of-day
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        hour = ts.dt.hour.fillna(12).astype(float)
    else:
        hour = pd.Series(12.0, index=out.index)

    out["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    # Pressure drop relative to standard sea-level atmosphere (1013.25 hPa)
    out["pressure_anomaly_hpa"] = out["pressure_hpa"] - 1013.25

    # Wind direction decomposed into East-West (u) and North-South (v) components
    rad = np.deg2rad(out["wind_direction_deg"].fillna(0.0))
    out["wind_u"] = out["wind_speed_kmh"].fillna(0.0) * np.sin(rad)
    out["wind_v"] = out["wind_speed_kmh"].fillna(0.0) * np.cos(rad)

    # Dew-point spread (T - Td): lower values indicate very moist convective air
    dew_pt = _estimate_dew_point_c(out["temperature_c"], out["humidity_pct"])
    out["dew_point_spread_c"] = (out["temperature_c"].fillna(26.0) - dew_pt).clip(lower=0.0)

    # Combined Radar + Satellite convective storm indicator
    refl_norm = out["reflectivity_dbz"].fillna(15.0) / 70.0
    cold_top_norm = np.clip((-out["cloud_top_temp_c"].fillna(0.0)) / 80.0, 0.0, 1.0)
    conv_norm = out["convective_index"].fillna(0.3)
    out["radar_sat_energy"] = 0.4 * refl_norm + 0.35 * cold_top_norm + 0.25 * conv_norm

    # Lightning strike compression using log(1 + count)
    if "strike_count" in out.columns:
        out["log_strike_count"] = np.log1p(out["strike_count"].fillna(0.0).clip(lower=0.0))
    else:
        out["log_strike_count"] = 0.0

    if "flash_density" not in out.columns:
        out["flash_density"] = 0.0
    if "distance_km" not in out.columns:
        out["distance_km"] = 100.0

    return out

