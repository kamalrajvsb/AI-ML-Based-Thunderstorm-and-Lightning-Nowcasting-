"""
backend/database.py
SQLite database connection helper and schema initializer.

Tables created (matching project requirements):
  1. users          - Registered user accounts with hashed passwords
  2. weather_data   - Surface / weather model atmospheric observations
  3. radar_data     - Radar reflectivity & storm movement observations
  4. satellite_data - Satellite cloud coverage & cloud-top temperature data
  5. lightning_data - Lightning strike counts, flash density & distance
  6. predictions    - Stored AI/ML thunderstorm & lightning predictions
  7. alerts         - Early warnings & system notifications
"""

import sqlite3
from pathlib import Path
from typing import Optional
from config import Config


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """Open a SQLite connection with Row access (dict-like) and foreign keys ON."""
    target_path = db_path or Config.DATABASE_PATH
    # Ensure the parent "database/" directory exists before connecting
    Path(target_path).parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(target_path, timeout=15)
    conn.row_factory = sqlite3.Row  # Access columns by name, e.g., row["username"]
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(db_path: Optional[str] = None) -> None:
    """Create all required tables and helpful indexes if they do not exist."""
    conn = get_db_connection(db_path)
    try:
        cursor = conn.cursor()

        # 1. Users table (stores Werkzeug password hashes, NEVER plain-text passwords)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                last_login TEXT
            );
        """)

        # 2. Weather model / surface observation data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS weather_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                temperature_c REAL,
                humidity_pct REAL,
                wind_speed_kmh REAL,
                wind_direction_deg REAL,
                pressure_hpa REAL,
                precipitation_mm REAL,
                cloud_cover_pct REAL,
                weather_code INTEGER,
                data_source TEXT NOT NULL,
                is_sample INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
        """)

        # 3. Radar observation data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS radar_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                reflectivity_dbz REAL,
                rainfall_rate_mmh REAL,
                storm_speed_kmh REAL,
                storm_direction_deg REAL,
                echo_top_km REAL,
                data_source TEXT NOT NULL,
                is_sample INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
        """)

        # 4. Satellite observation data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS satellite_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                cloud_cover_pct REAL,
                cloud_top_temp_c REAL,
                ir_brightness_k REAL,
                convective_index REAL,
                data_source TEXT NOT NULL,
                is_sample INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
        """)

        # 5. Lightning observation data
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS lightning_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                strike_count INTEGER DEFAULT 0,
                flash_density REAL DEFAULT 0,
                peak_current_ka REAL,
                polarity TEXT,
                distance_km REAL,
                data_source TEXT NOT NULL,
                is_sample INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );
        """)

        # 6. Prediction history table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                location_name TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                forecast_window TEXT NOT NULL DEFAULT '0–2 Hours',
                thunderstorm_prob REAL NOT NULL,
                thunderstorm_status TEXT NOT NULL,
                thunderstorm_risk TEXT NOT NULL,
                lightning_prob REAL NOT NULL,
                lightning_risk TEXT NOT NULL,
                lightning_status TEXT NOT NULL,
                overall_risk TEXT NOT NULL,
                input_summary_json TEXT,
                model_version TEXT,
                data_source TEXT NOT NULL,
                is_sample INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE SET NULL
            );
        """)

        # 7. Alerts & notifications table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER,
                created_at TEXT NOT NULL DEFAULT (datetime('now')),
                location_name TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                is_read INTEGER NOT NULL DEFAULT 0,
                is_resolved INTEGER NOT NULL DEFAULT 0,
                FOREIGN KEY (prediction_id) REFERENCES predictions (id) ON DELETE SET NULL
            );
        """)

        # Helpful indexes for fast dashboard queries
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_weather_time ON weather_data (timestamp DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_radar_time ON radar_data (timestamp DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_satellite_time ON satellite_data (timestamp DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_lightning_time ON lightning_data (timestamp DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_predictions_time ON predictions (created_at DESC);")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts (is_resolved, is_read, created_at DESC);")

        conn.commit()
    finally:
        conn.close()


def get_table_counts() -> dict:
    """Return row counts for all 7 tables (useful for diagnostics & About page)."""
    tables = [
        "users",
        "weather_data",
        "radar_data",
        "satellite_data",
        "lightning_data",
        "predictions",
        "alerts",
    ]
    conn = get_db_connection()
    try:
        counts = {}
        for tbl in tables:
            row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {tbl}").fetchone()
            counts[tbl] = int(row["cnt"]) if row else 0
        return counts
    finally:
        conn.close()

