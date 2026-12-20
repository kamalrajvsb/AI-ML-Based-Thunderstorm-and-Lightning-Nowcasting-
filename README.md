# AI/ML-Based Thunderstorm and Lightning Nowcasting System

A full-stack B.Tech Information Technology academic web application that combines multi-source atmospheric observations (**Weather Model, Radar, Satellite, and Lightning**) with beginner-friendly machine learning models to estimate short-range thunderstorm and lightning risks.

- **GitHub Repository:** `https://github.com/kamalrajvsb/AI-ML-Based-Thunderstorm-and-Lightning-Nowcasting-`
- **Theme:** Dark Purple + Neon Violet Glassmorphism Dashboard (`#0B0B24`, `#151538`, `#762BFF`, `#A855F7`, `#20BFFF`)

---

## Project Modules (8 Core Modules)

1. **Data Collection (`backend/data_collection.py`)** – Fetches live/hourly weather data from **Open-Meteo API** (free, no key required) and generates clearly labelled sample Radar, Satellite IR, and Lightning observations/CSV datasets.
2. **Data Preprocessing (`ml_models/preprocessing.py`)** – Cleans timestamps, removes duplicate observations, validates physical atmospheric ranges, and tracks missing values.
3. **Data Integration (`ml_models/preprocessing.py`)** – Merges Weather, Radar, Satellite, and Lightning datasets aligned on `timestamp` and `location_name`.
4. **Feature Extraction (`ml_models/feature_extraction.py`)** – Computes pressure anomaly, Magnus dew-point spread, wind vector components (`u`, `v`), cyclical time features, log lightning strikes, and combined radar-satellite energy index.
5. **AI/ML Model Training & Evaluation (`ml_models/evaluation.py`)** – Compares **Logistic Regression**, **Decision Tree**, and **Random Forest** using a **chronological 80/20 train/test split** and sklearn `Pipeline` imputers/scalers to prevent data leakage.
6. **Thunderstorm Prediction (`ml_models/thunderstorm_model.py`)** – Predicts thunderstorm probability, status (`Unlikely` / `Possible` / `Likely` / `High Risk`), risk level, and forecast window.
7. **Lightning Prediction (`ml_models/lightning_model.py`)** – Separate ML model predicting lightning risk score, category (`Low` / `Medium` / `High`), and 30/30 safety guidance.
8. **Dashboard & Alert System (`app.py`, `backend/routes.py`, `frontend/`)** – Flask web dashboard, Leaflet multi-layer map, Chart.js trend graphs, SQLite prediction history with CSV export, and automatic alert generation.

---

## Data Source Transparency (Academic Integrity)

| Source | Status | Details |
| :--- | :--- | :--- |
| **Open-Meteo Weather API** | Real API (with offline sample fallback) | Free live & 24-hour hourly temperature, humidity, wind, pressure, cloud cover, and precipitation. |
| **Doppler Radar Data** | Clearly Labelled Demo / Sample Mode | Unrestricted real-time raw reflectivity APIs are not freely available for arbitrary locations. |
| **Satellite IR Cloud-Top** | Clearly Labelled Demo / Sample Mode | Surface cloud cover comes from Open-Meteo; IR brightness temperatures are simulated for demo purposes. |
| **Lightning Strike Feed** | Clearly Labelled Demo / Sample Mode | Global low-latency strike feeds are generally restricted/commercial. |
| **ML Historical Training Set** | Synthetic Sample Historical Dataset | Generated locally under `datasets/` with realistic atmospheric noise, missing values, and duplicates to demonstrate preprocessing & evaluation. |

> **Important:** Do **not** present sample/demo data or academic ML probabilities as official weather warnings. For real warnings in India, always follow the India Meteorological Department (IMD).

---

## Folder Structure

```text
├── app.py                     # Main Flask entry point
├── config.py                  # Paths, API URLs & env configuration
├── init_db.py                 # Safe SQLite schema & admin setup script
├── requirements.txt           # Python package dependencies
├── .env.example               # Sample environment variable template
├── .gitignore                 # Keeps .env, .venv & *.db out of Git
├── backend/
│   ├── database.py            # SQLite schema (7 tables) & connection helpers
│   ├── auth.py                # Password hashing, login & @login_required
│   ├── routes.py              # All 9 web pages & JSON API endpoints
│   └── data_collection.py     # Open-Meteo API + sample datasets generator
├── ml_models/
│   ├── preprocessing.py       # Modules 2 & 3: cleaning & integration
│   ├── feature_extraction.py  # Module 4: atmospheric feature engineering
│   ├── evaluation.py          # Metrics & Matplotlib dark-purple charts
│   ├── thunderstorm_model.py  # Modules 5 & 6: thunderstorm ML pipeline
│   ├── lightning_model.py     # Modules 5 & 7: lightning ML pipeline
│   └── saved_models/          # Trained .joblib models & JSON metrics
├── datasets/                  # radar/, satellite/, lightning/, weather_model/, processed/
├── database/                  # weather.db (created locally via init_db.py)
├── frontend/
│   ├── templates/             # 10 Jinja2 HTML pages (base + 9 required pages)
│   └── static/                # css/style.css, js/script.js, images/
└── notebooks/
    └── data_analysis.ipynb    # Exploratory Data Analysis notebook
```

---

## Installation & Execution (Windows PowerShell)

### 1. Create and activate virtual environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies
```powershell
pip install -r requirements.txt
```

### 3. (Optional) Configure `.env`
```powershell
Copy-Item .env.example .env
# Edit .env to set a strong FLASK_SECRET_KEY (never commit .env!)
```

### 4. Initialize SQLite database & create your secure admin account
```powershell
python init_db.py
```
*(Prompts you securely for name, username, email, and hidden password — no hardcoded passwords!)*

### 5. Train & evaluate both AI/ML models
```powershell
python -m ml_models.thunderstorm_model
python -m ml_models.lightning_model
```

### 6. Start the Flask web server
```powershell
python app.py
```
Open your browser at: **`http://127.0.0.1:5000`**

---

## Uploading to GitHub

```powershell
git init
git add .
git commit -m "Initial commit: AI/ML Thunderstorm and Lightning Nowcasting System"
git branch -M main
git remote add origin https://github.com/kamalrajvsb/AI-ML-Based-Thunderstorm-and-Lightning-Nowcasting-.git
git push -u origin main
```

---

## Tech Stack
- **Frontend:** HTML5, CSS3, JavaScript, Leaflet.js, Chart.js, Font Awesome
- **Backend:** Python 3.13, Flask, Werkzeug
- **Database:** SQLite (7 normalized tables)
- **AI/ML:** Pandas, NumPy, Scikit-learn, Joblib, Matplotlib

