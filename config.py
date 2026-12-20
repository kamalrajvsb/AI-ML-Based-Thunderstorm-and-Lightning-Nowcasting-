"""
config.py
Central configuration for the Thunderstorm and Lightning Nowcasting System.

Why this file exists:
- Keeps file paths, API settings, and security options in one place.
- Reads sensitive values (like SECRET_KEY) from environment variables (.env)
  instead of hardcoding secrets in source code.
"""

import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

# Base directory = root folder of the project ("d:/Sem pro")
BASE_DIR = Path(__file__).resolve().parent

# Load variables from .env if present (safe no-op if .env does not exist)
load_dotenv(BASE_DIR / ".env")


class Config:
    """Application settings shared across Flask, database, and ML modules."""

    # --- Security ---
    # Uses FLASK_SECRET_KEY from .env; falls back to a random per-run key for safety.
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or secrets.token_hex(32)
    DEBUG = os.environ.get("FLASK_DEBUG", "True").lower() in ("1", "true", "yes")

    # Cookie hardening for Flask sessions
    SESSION_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SAMESITE = "Lax"
    PERMANENT_SESSION_LIFETIME = 60 * 60 * 24 * 7  # 7 days for "Remember Me"

    # --- Paths ---
    FRONTEND_DIR = BASE_DIR / "frontend"
    TEMPLATE_DIR = FRONTEND_DIR / "templates"
    STATIC_DIR = FRONTEND_DIR / "static"

    DATASETS_DIR = BASE_DIR / "datasets"
    RADAR_DATA_DIR = DATASETS_DIR / "radar"
    SATELLITE_DATA_DIR = DATASETS_DIR / "satellite"
    LIGHTNING_DATA_DIR = DATASETS_DIR / "lightning"
    WEATHER_MODEL_DIR = DATASETS_DIR / "weather_model"
    PROCESSED_DATA_DIR = DATASETS_DIR / "processed"

    SAVED_MODELS_DIR = BASE_DIR / "ml_models" / "saved_models"

    # SQLite database path
    _db_env = os.environ.get("DATABASE_PATH", "database/weather.db")
    DATABASE_PATH = str((BASE_DIR / _db_env).resolve())

    # --- External Weather API (Open-Meteo: free, no API key needed) ---
    OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
    OPEN_METEO_GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
    API_TIMEOUT_SECONDS = 10

    # --- Default Monitoring Location ---
    DEFAULT_LOCATION_NAME = os.environ.get("DEFAULT_LOCATION_NAME", "Chennai, India")
    DEFAULT_LATITUDE = float(os.environ.get("DEFAULT_LATITUDE", "13.0827"))
    DEFAULT_LONGITUDE = float(os.environ.get("DEFAULT_LONGITUDE", "80.2707"))

    # --- Project Metadata ---
    PROJECT_NAME = "Thunderstorm and Lightning Nowcasting System"
    PROJECT_SHORT_NAME = "StormPulse AI"
    GITHUB_USER = "kamalrajvsb"
    GITHUB_REPO = "AI-ML-Based-Thunderstorm-and-Lightning-Nowcasting-"

