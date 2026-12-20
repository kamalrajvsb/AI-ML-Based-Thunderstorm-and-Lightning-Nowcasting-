"""
backend/routes.py
All Flask web page routes and JSON API endpoints.

Organized cleanly using a Flask Blueprint ("main") so app.py stays tiny and readable.
All monitoring, dashboard, prediction, map, history, alerts, and about routes
are protected by @login_required.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import datetime, timezone

from flask import (
    Blueprint,
    Response,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from config import Config
from backend.auth import (
    any_user_exists,
    authenticate_user,
    get_current_user,
    log_support_request,
    login_required,
)
from backend.data_collection import (
    PRESET_LOCATIONS,
    collect_full_snapshot,
    geocode_city,
    get_recent_observations,
)
from backend.database import get_db_connection, get_table_counts
from ml_models.lightning_model import load_lightning_metrics, predict_lightning
from ml_models.thunderstorm_model import load_thunderstorm_metrics, predict_thunderstorm

main_bp = Blueprint("main", __name__)


def _get_selected_location() -> dict:
    """Read active monitoring location from query params, session, or defaults."""
    query_city = request.args.get("city", "").strip()
    if query_city:
        found = geocode_city(query_city)
        if found:
            session["location"] = found
            return found
        flash(f"Could not locate '{query_city}'. Showing previous location.", "warning")

    lat_arg = request.args.get("lat")
    lon_arg = request.args.get("lon")
    name_arg = request.args.get("name")
    if lat_arg and lon_arg:
        try:
            loc = {
                "name": name_arg or f"Custom ({float(lat_arg):.2f}, {float(lon_arg):.2f})",
                "lat": round(float(lat_arg), 4),
                "lon": round(float(lon_arg), 4),
            }
            session["location"] = loc
            return loc
        except ValueError:
            pass

    if "location" in session:
        return session["location"]

    return {
        "name": Config.DEFAULT_LOCATION_NAME,
        "lat": Config.DEFAULT_LATITUDE,
        "lon": Config.DEFAULT_LONGITUDE,
    }


def _combine_observation_for_ml(snapshot: dict) -> dict:
    """Flatten collected multi-source snapshot into a single dict for ML inference."""
    w = snapshot["weather"]
    r = snapshot["radar"]
    s = snapshot["satellite"]
    l = snapshot["lightning"]
    return {
        "timestamp": w["timestamp"],
        "temperature_c": w["temperature_c"],
        "humidity_pct": w["humidity_pct"],
        "wind_speed_kmh": w["wind_speed_kmh"],
        "wind_direction_deg": w["wind_direction_deg"],
        "pressure_hpa": w["pressure_hpa"],
        "precipitation_mm": w["precipitation_mm"],
        "cloud_cover_pct": w["cloud_cover_pct"],
        "reflectivity_dbz": r["reflectivity_dbz"],
        "rainfall_rate_mmh": r["rainfall_rate_mmh"],
        "storm_speed_kmh": r["storm_speed_kmh"],
        "storm_direction_deg": r["storm_direction_deg"],
        "echo_top_km": r["echo_top_km"],
        "cloud_top_temp_c": s["cloud_top_temp_c"],
        "ir_brightness_k": s["ir_brightness_k"],
        "convective_index": s["convective_index"],
        "strike_count": l["strike_count"],
        "flash_density": l["flash_density"],
        "distance_km": l["distance_km"] if l["distance_km"] is not None else 100.0,
    }


def _compute_overall_risk(ts_prob: float, lt_prob: float) -> str:
    top = max(ts_prob, lt_prob)
    if top >= 70:
        return "High"
    if top >= 40:
        return "Medium"
    return "Low"


def _save_prediction_and_alert(
    user_id: int | None,
    location_name: str,
    lat: float | None,
    lon: float | None,
    forecast_window: str,
    ts_res: dict,
    lt_res: dict,
    input_obs: dict,
    data_source: str,
    is_sample: int,
) -> int:
    """Save prediction into SQLite and automatically create an Alert when risk is elevated."""
    overall = _compute_overall_risk(ts_res["probability"], lt_res["probability"])
    conn = get_db_connection()
    try:
        cur = conn.execute(
            """
            INSERT INTO predictions (
                user_id, location_name, latitude, longitude, forecast_window,
                thunderstorm_prob, thunderstorm_status, thunderstorm_risk,
                lightning_prob, lightning_risk, lightning_status,
                overall_risk, input_summary_json, model_version, data_source, is_sample
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id, location_name, lat, lon, forecast_window,
                ts_res["probability"], ts_res["status"], ts_res["risk_level"],
                lt_res["probability"], lt_res["risk_level"], lt_res["status"],
                overall, json.dumps(input_obs),
                f"TS:{ts_res['model_used']} | LT:{lt_res['model_used']}",
                data_source, is_sample,
            ),
        )
        pred_id = cur.lastrowid

        # Auto-generate alerts for High or Medium-High conditions
        if ts_res["probability"] >= 50 or lt_res["probability"] >= 50:
            if ts_res["probability"] >= 75 or lt_res["probability"] >= 65:
                severity = "Critical"
            else:
                severity = "Warning"

            alert_type = "Combined" if (ts_res["probability"] >= 50 and lt_res["probability"] >= 50) else (
                "Thunderstorm" if ts_res["probability"] >= lt_res["probability"] else "Lightning"
            )
            title = f"{severity} {alert_type} Alert — {location_name}"
            message = (
                f"Forecast ({forecast_window}): Thunderstorm probability {ts_res['probability']}% ({ts_res['status']}), "
                f"Lightning risk {lt_res['probability']}% ({lt_res['risk_level']}). "
                f"{lt_res['advisory'] if alert_type == 'Lightning' else ts_res['advisory']}"
            )
            conn.execute(
                """
                INSERT INTO alerts (prediction_id, location_name, alert_type, severity, title, message)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (pred_id, location_name, alert_type, severity, title, message),
            )

        conn.commit()
        return pred_id
    finally:
        conn.close()


def _unread_alert_count() -> int:
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM alerts WHERE is_read = 0 AND is_resolved = 0").fetchone()
        return int(row["cnt"]) if row else 0
    finally:
        conn.close()


@main_bp.app_context_processor
def inject_globals():
    """Make common values available to every Jinja template."""
    return {
        "project_name": Config.PROJECT_NAME,
        "project_short_name": Config.PROJECT_SHORT_NAME,
        "current_user": get_current_user(),
        "unread_alerts": _unread_alert_count() if "user_id" in session else 0,
        "preset_locations": PRESET_LOCATIONS,
        "now_year": datetime.now(timezone.utc).year,
    }


# ==============================================================================
# AUTHENTICATION ROUTES
# ==============================================================================

@main_bp.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("main.dashboard"))

    if request.method == "POST":
        identifier = request.form.get("identifier", "").strip()
        password = request.form.get("password", "")
        remember = bool(request.form.get("remember_me"))

        user = authenticate_user(identifier, password)
        if user:
            session.clear()
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            session["role"] = user["role"]
            session.permanent = remember
            flash(f"Welcome back, {user['full_name']}!", "success")
            next_url = request.args.get("next")
            if next_url and next_url.startswith("/"):
                return redirect(next_url)
            return redirect(url_for("main.dashboard"))
        else:
            flash("Invalid username/email or password. Please try again.", "danger")

    return render_template("login.html", has_users=any_user_exists())


@main_bp.route("/support-request", methods=["POST"])
def support_request():
    """Handle Forgot Password & Contact Admin forms on the login page."""
    req_type = request.form.get("request_type", "contact")
    identifier = request.form.get("identifier", "").strip()
    message = request.form.get("message", "").strip()

    if not identifier:
        flash("Please provide your username or email so the admin can assist you.", "warning")
        return redirect(url_for("main.login"))

    log_support_request(req_type, identifier, message)
    if req_type == "forgot":
        flash("Password reset request logged securely. Please contact your project admin to reset your password.", "info")
    else:
        flash("Your message has been logged for the administrator.", "success")
    return redirect(url_for("main.login"))


@main_bp.route("/logout")
def logout():
    session.clear()
    flash("You have been safely signed out.", "info")
    return redirect(url_for("main.login"))


# ==============================================================================
# MAIN DASHBOARD
# ==============================================================================

@main_bp.route("/")
@main_bp.route("/dashboard")
@login_required
def dashboard():
    loc = _get_selected_location()
    snapshot = collect_full_snapshot(loc["lat"], loc["lon"], loc["name"], save_db=True)
    combined = _combine_observation_for_ml(snapshot)

    ts_pred = predict_thunderstorm(combined, forecast_window="0–2 Hours")
    lt_pred = predict_lightning(combined, forecast_window="0–2 Hours")

    conn = get_db_connection()
    try:
        recent_preds = [dict(r) for r in conn.execute(
            "SELECT * FROM predictions ORDER BY created_at DESC, id DESC LIMIT 6"
        ).fetchall()]
        active_alerts = [dict(r) for r in conn.execute(
            "SELECT * FROM alerts WHERE is_resolved = 0 ORDER BY created_at DESC, id DESC LIMIT 4"
        ).fetchall()]
    finally:
        conn.close()

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        location=loc,
        weather=snapshot["weather"],
        hourly=snapshot["hourly"],
        radar=snapshot["radar"],
        satellite=snapshot["satellite"],
        lightning=snapshot["lightning"],
        api_note=snapshot.get("note", ""),
        ts_pred=ts_pred,
        lt_pred=lt_pred,
        recent_predictions=recent_preds,
        active_alerts=active_alerts,
    )


# ==============================================================================
# THUNDERSTORM PREDICTION PAGE (Module 6)
# ==============================================================================

@main_bp.route("/thunderstorm", methods=["GET", "POST"])
@login_required
def thunderstorm():
    loc = _get_selected_location()
    snapshot = collect_full_snapshot(loc["lat"], loc["lon"], loc["name"], save_db=False)
    defaults = _combine_observation_for_ml(snapshot)
    defaults["location_name"] = loc["name"]
    defaults["forecast_window"] = "0–2 Hours"

    result = None
    lt_result = None
    form_values = dict(defaults)

    if request.method == "POST":
        try:
            obs_location = request.form.get("location_name", loc["name"]).strip() or loc["name"]
            forecast_window = request.form.get("forecast_window", "0–2 Hours")
            obs = {
                "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M"),
                "temperature_c": float(request.form.get("temperature_c", defaults["temperature_c"])),
                "humidity_pct": float(request.form.get("humidity_pct", defaults["humidity_pct"])),
                "wind_speed_kmh": float(request.form.get("wind_speed_kmh", defaults["wind_speed_kmh"])),
                "wind_direction_deg": float(request.form.get("wind_direction_deg", defaults["wind_direction_deg"])),
                "pressure_hpa": float(request.form.get("pressure_hpa", defaults["pressure_hpa"])),
                "precipitation_mm": float(request.form.get("precipitation_mm", defaults["precipitation_mm"])),
                "cloud_cover_pct": float(request.form.get("cloud_cover_pct", defaults["cloud_cover_pct"])),
                "reflectivity_dbz": float(request.form.get("reflectivity_dbz", defaults["reflectivity_dbz"])),
                "rainfall_rate_mmh": float(request.form.get("rainfall_rate_mmh", defaults["rainfall_rate_mmh"])),
                "storm_speed_kmh": float(request.form.get("storm_speed_kmh", defaults["storm_speed_kmh"])),
                "echo_top_km": float(request.form.get("echo_top_km", defaults["echo_top_km"])),
                "cloud_top_temp_c": float(request.form.get("cloud_top_temp_c", defaults["cloud_top_temp_c"])),
                "convective_index": float(request.form.get("convective_index", defaults["convective_index"])),
                "strike_count": int(float(request.form.get("strike_count", defaults["strike_count"]))),
                "flash_density": float(request.form.get("flash_density", defaults["flash_density"])),
                "distance_km": float(request.form.get("distance_km", defaults["distance_km"])),
            }
            form_values = {**obs, "location_name": obs_location, "forecast_window": forecast_window}

            result = predict_thunderstorm(obs, forecast_window=forecast_window)
            lt_result = predict_lightning(obs, forecast_window=forecast_window)

            input_mode = request.form.get("input_mode", "Manual Input")
            is_sample = 1 if input_mode != "Live Open-Meteo" else snapshot["weather"]["is_sample"]
            _save_prediction_and_alert(
                session.get("user_id"), obs_location, loc["lat"], loc["lon"],
                forecast_window, result, lt_result, obs,
                f"Thunderstorm Module ({input_mode})", is_sample,
            )
            flash("Thunderstorm prediction generated and saved to Prediction History.", "success")
        except ValueError:
            flash("Please enter valid numeric values for all atmospheric fields.", "danger")

    return render_template(
        "thunderstorm.html",
        active_page="thunderstorm",
        location=loc,
        form_values=form_values,
        result=result,
        lt_result=lt_result,
        metrics=load_thunderstorm_metrics(),
        weather_source=snapshot["weather"]["data_source"],
    )


# ==============================================================================
# LIGHTNING PREDICTION PAGE (Module 7)
# ==============================================================================

@main_bp.route("/lightning", methods=["GET", "POST"])
@login_required
def lightning():
    loc = _get_selected_location()
    snapshot = collect_full_snapshot(loc["lat"], loc["lon"], loc["name"], save_db=False)
    defaults = _combine_observation_for_ml(snapshot)
    defaults["location_name"] = loc["name"]
    defaults["forecast_window"] = "0–2 Hours"

    result = None
    ts_result = None
    form_values = dict(defaults)

    if request.method == "POST":
        try:
            obs_location = request.form.get("location_name", loc["name"]).strip() or loc["name"]
            forecast_window = request.form.get("forecast_window", "0–2 Hours")
            obs = {
                "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M"),
                "temperature_c": float(request.form.get("temperature_c", defaults["temperature_c"])),
                "humidity_pct": float(request.form.get("humidity_pct", defaults["humidity_pct"])),
                "wind_speed_kmh": float(request.form.get("wind_speed_kmh", defaults["wind_speed_kmh"])),
                "wind_direction_deg": float(defaults["wind_direction_deg"]),
                "pressure_hpa": float(request.form.get("pressure_hpa", defaults["pressure_hpa"])),
                "precipitation_mm": float(request.form.get("precipitation_mm", defaults["precipitation_mm"])),
                "cloud_cover_pct": float(request.form.get("cloud_cover_pct", defaults["cloud_cover_pct"])),
                "reflectivity_dbz": float(request.form.get("reflectivity_dbz", defaults["reflectivity_dbz"])),
                "rainfall_rate_mmh": float(defaults["rainfall_rate_mmh"]),
                "storm_speed_kmh": float(defaults["storm_speed_kmh"]),
                "echo_top_km": float(request.form.get("echo_top_km", defaults["echo_top_km"])),
                "cloud_top_temp_c": float(request.form.get("cloud_top_temp_c", defaults["cloud_top_temp_c"])),
                "convective_index": float(request.form.get("convective_index", defaults["convective_index"])),
                "strike_count": int(float(request.form.get("strike_count", defaults["strike_count"]))),
                "flash_density": float(request.form.get("flash_density", defaults["flash_density"])),
                "distance_km": float(request.form.get("distance_km", defaults["distance_km"])),
            }
            form_values = {**obs, "location_name": obs_location, "forecast_window": forecast_window}

            result = predict_lightning(obs, forecast_window=forecast_window)
            ts_result = predict_thunderstorm(obs, forecast_window=forecast_window)

            input_mode = request.form.get("input_mode", "Manual Input")
            _save_prediction_and_alert(
                session.get("user_id"), obs_location, loc["lat"], loc["lon"],
                forecast_window, ts_result, result, obs,
                f"Lightning Module ({input_mode})", 1,
            )
            flash("Lightning risk prediction generated and saved to Prediction History.", "success")
        except ValueError:
            flash("Please enter valid numeric values for all fields.", "danger")

    recent_strikes = get_recent_observations("lightning_data", limit=8)
    return render_template(
        "lightning.html",
        active_page="lightning",
        location=loc,
        form_values=form_values,
        result=result,
        ts_result=ts_result,
        metrics=load_lightning_metrics(),
        recent_strikes=recent_strikes,
    )


# ==============================================================================
# WEATHER MONITORING PAGE
# ==============================================================================

@main_bp.route("/monitoring")
@login_required
def monitoring():
    loc = _get_selected_location()
    snapshot = collect_full_snapshot(loc["lat"], loc["lon"], loc["name"], save_db=True)

    return render_template(
        "monitoring.html",
        active_page="monitoring",
        location=loc,
        weather=snapshot["weather"],
        hourly=snapshot["hourly"],
        radar=snapshot["radar"],
        satellite=snapshot["satellite"],
        lightning=snapshot["lightning"],
        api_note=snapshot.get("note", ""),
        weather_log=get_recent_observations("weather_data", limit=8),
        radar_log=get_recent_observations("radar_data", limit=8),
        satellite_log=get_recent_observations("satellite_data", limit=8),
        lightning_log=get_recent_observations("lightning_data", limit=8),
    )


# ==============================================================================
# MAP VISUALIZATION PAGE
# ==============================================================================

@main_bp.route("/map")
@login_required
def map_view():
    loc = _get_selected_location()
    return render_template(
        "map.html",
        active_page="map",
        location=loc,
        preset_locations=PRESET_LOCATIONS,
    )


# ==============================================================================
# PREDICTION HISTORY PAGE
# ==============================================================================

@main_bp.route("/history")
@login_required
def history():
    q_location = request.args.get("location", "").strip()
    q_risk = request.args.get("risk", "").strip()
    q_date = request.args.get("date", "").strip()

    sql = "SELECT * FROM predictions WHERE 1=1"
    params = []
    if q_location:
        sql += " AND location_name LIKE ?"
        params.append(f"%{q_location}%")
    if q_risk in ("Low", "Medium", "High"):
        sql += " AND overall_risk = ?"
        params.append(q_risk)
    if q_date:
        sql += " AND date(created_at) = ?"
        params.append(q_date)

    sql += " ORDER BY created_at DESC, id DESC LIMIT 200"

    conn = get_db_connection()
    try:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()

    return render_template(
        "history.html",
        active_page="history",
        predictions=rows,
        filters={"location": q_location, "risk": q_risk, "date": q_date},
    )


@main_bp.route("/history/export")
@login_required
def export_history_csv():
    conn = get_db_connection()
    try:
        rows = conn.execute(
            """
            SELECT id, created_at, location_name, forecast_window,
                   thunderstorm_prob, thunderstorm_status, thunderstorm_risk,
                   lightning_prob, lightning_risk, lightning_status,
                   overall_risk, model_version, data_source, is_sample
            FROM predictions ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
    finally:
        conn.close()

    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "ID", "Created At", "Location", "Forecast Window",
        "Thunderstorm Prob (%)", "Thunderstorm Status", "Thunderstorm Risk",
        "Lightning Prob (%)", "Lightning Risk", "Lightning Status",
        "Overall Risk", "Models", "Data Source", "Is Sample"
    ])
    for r in rows:
        writer.writerow(list(r))

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"},
    )


@main_bp.route("/history/delete/<int:pred_id>", methods=["POST"])
@login_required
def delete_prediction(pred_id: int):
    conn = get_db_connection()
    try:
        conn.execute("DELETE FROM predictions WHERE id = ?", (pred_id,))
        conn.commit()
    finally:
        conn.close()
    flash("Prediction record removed.", "info")
    return redirect(url_for("main.history"))


# ==============================================================================
# ALERTS & NOTIFICATIONS PAGE
# ==============================================================================

@main_bp.route("/alerts")
@login_required
def alerts():
    q_severity = request.args.get("severity", "").strip()
    q_status = request.args.get("status", "active").strip()

    sql = "SELECT * FROM alerts WHERE 1=1"
    params = []
    if q_severity in ("Info", "Warning", "High", "Critical"):
        sql += " AND severity = ?"
        params.append(q_severity)
    if q_status == "active":
        sql += " AND is_resolved = 0"
    elif q_status == "resolved":
        sql += " AND is_resolved = 1"

    sql += " ORDER BY is_resolved ASC, is_read ASC, created_at DESC, id DESC LIMIT 150"

    conn = get_db_connection()
    try:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()

    return render_template(
        "alerts.html",
        active_page="alerts",
        alerts=rows,
        filters={"severity": q_severity, "status": q_status},
    )


@main_bp.route("/alerts/<int:alert_id>/read", methods=["POST"])
@login_required
def mark_alert_read(alert_id: int):
    conn = get_db_connection()
    try:
        conn.execute("UPDATE alerts SET is_read = 1 WHERE id = ?", (alert_id,))
        conn.commit()
    finally:
        conn.close()
    return redirect(url_for("main.alerts"))


@main_bp.route("/alerts/<int:alert_id>/resolve", methods=["POST"])
@login_required
def resolve_alert(alert_id: int):
    conn = get_db_connection()
    try:
        conn.execute("UPDATE alerts SET is_resolved = 1, is_read = 1 WHERE id = ?", (alert_id,))
        conn.commit()
    finally:
        conn.close()
    flash("Alert marked as resolved.", "success")
    return redirect(url_for("main.alerts"))


@main_bp.route("/alerts/read-all", methods=["POST"])
@login_required
def mark_all_alerts_read():
    conn = get_db_connection()
    try:
        conn.execute("UPDATE alerts SET is_read = 1 WHERE is_resolved = 0")
        conn.commit()
    finally:
        conn.close()
    flash("All active alerts marked as read.", "info")
    return redirect(url_for("main.alerts"))


@main_bp.route("/alerts/create", methods=["POST"])
@login_required
def create_manual_alert():
    location_name = request.form.get("location_name", Config.DEFAULT_LOCATION_NAME).strip()
    severity = request.form.get("severity", "Warning")
    alert_type = request.form.get("alert_type", "System")
    title = request.form.get("title", "").strip()
    message = request.form.get("message", "").strip()

    if not title or not message:
        flash("Title and message are required to publish an advisory.", "warning")
        return redirect(url_for("main.alerts"))

    conn = get_db_connection()
    try:
        conn.execute(
            """
            INSERT INTO alerts (location_name, alert_type, severity, title, message)
            VALUES (?, ?, ?, ?, ?)
            """,
            (location_name, alert_type, severity, title, message),
        )
        conn.commit()
    finally:
        conn.close()
    flash("Manual advisory published.", "success")
    return redirect(url_for("main.alerts"))


# ==============================================================================
# ABOUT PROJECT PAGE
# ==============================================================================

@main_bp.route("/about")
@login_required
def about():
    return render_template(
        "about.html",
        active_page="about",
        ts_metrics=load_thunderstorm_metrics(),
        lt_metrics=load_lightning_metrics(),
        table_counts=get_table_counts(),
        github_url=f"https://github.com/{Config.GITHUB_USER}/{Config.GITHUB_REPO}",
    )


# ==============================================================================
# JSON API ENDPOINTS (for Leaflet Map & Interactive Charts)
# ==============================================================================

@main_bp.route("/api/weather")
@login_required
def api_weather():
    try:
        lat = float(request.args.get("lat", Config.DEFAULT_LATITUDE))
        lon = float(request.args.get("lon", Config.DEFAULT_LONGITUDE))
    except ValueError:
        return jsonify({"error": "Invalid latitude or longitude."}), 400

    name = request.args.get("name", f"Point ({lat:.2f}, {lon:.2f})").strip()
    snapshot = collect_full_snapshot(lat, lon, name, save_db=False)
    combined = _combine_observation_for_ml(snapshot)
    ts_pred = predict_thunderstorm(combined)
    lt_pred = predict_lightning(combined)

    return jsonify({
        "location": {"name": name, "lat": lat, "lon": lon},
        "weather": snapshot["weather"],
        "radar": snapshot["radar"],
        "satellite": snapshot["satellite"],
        "lightning": snapshot["lightning"],
        "hourly": snapshot["hourly"],
        "thunderstorm": ts_pred,
        "lightning_prediction": lt_pred,
    })


@main_bp.route("/api/stations")
@login_required
def api_stations():
    """Return weather snapshots + ML risk for preset monitoring stations on the map."""
    results = []
    for loc in PRESET_LOCATIONS[:6]:
        snap = collect_full_snapshot(loc["lat"], loc["lon"], loc["name"], save_db=False)
        comb = _combine_observation_for_ml(snap)
        ts = predict_thunderstorm(comb)
        lt = predict_lightning(comb)
        results.append({
            "name": loc["name"],
            "lat": loc["lat"],
            "lon": loc["lon"],
            "weather": snap["weather"],
            "radar": snap["radar"],
            "satellite": snap["satellite"],
            "lightning": snap["lightning"],
            "thunderstorm": ts,
            "lightning_prediction": lt,
        })
    return jsonify({"stations": results})


@main_bp.route("/api/metrics")
@login_required
def api_metrics():
    return jsonify({
        "thunderstorm": load_thunderstorm_metrics(),
        "lightning": load_lightning_metrics(),
    })

