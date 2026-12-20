"""
backend/auth.py
Authentication helpers and route protection for Flask.

Features:
- Secure password hashing via Werkzeug (never plain text).
- Login using either Username OR Email.
- Remember Me session persistence.
- @login_required decorator to protect dashboard & prediction pages.
- Functional Forgot Password / Contact Admin request logger (saved into SQLite alerts).
"""

from functools import wraps
from typing import Optional

from flask import flash, redirect, request, session, url_for, jsonify
from werkzeug.security import check_password_hash, generate_password_hash

from backend.database import get_db_connection


def login_required(view_func):
    """Decorator that redirects unauthenticated users to the Login page."""
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if "user_id" not in session:
            # Return JSON 401 for API endpoints, redirect for HTML pages
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required. Please sign in."}), 401
            flash("Please log in to access the weather monitoring system.", "warning")
            return redirect(url_for("main.login", next=request.path))
        return view_func(*args, **kwargs)
    return wrapped_view


def get_current_user() -> Optional[dict]:
    """Return the currently logged-in user row as a dict, or None."""
    user_id = session.get("user_id")
    if not user_id:
        return None
    conn = get_db_connection()
    try:
        row = conn.execute(
            "SELECT id, full_name, username, email, role, created_at, last_login FROM users WHERE id = ? AND is_active = 1",
            (user_id,),
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def authenticate_user(identifier: str, password: str) -> Optional[dict]:
    """
    Validate user credentials by username or email.
    Returns user dict on success, or None if invalid.
    """
    clean_id = (identifier or "").strip()
    if not clean_id or not password:
        return None

    conn = get_db_connection()
    try:
        row = conn.execute(
            """
            SELECT id, full_name, username, email, password_hash, role, is_active
            FROM users
            WHERE (username = ? OR email = ?)
            """,
            (clean_id, clean_id),
        ).fetchone()

        if not row or not row["is_active"]:
            return None

        if not check_password_hash(row["password_hash"], password):
            return None

        # Record login timestamp
        conn.execute("UPDATE users SET last_login = datetime('now') WHERE id = ?", (row["id"],))
        conn.commit()

        return {
            "id": row["id"],
            "full_name": row["full_name"],
            "username": row["username"],
            "email": row["email"],
            "role": row["role"],
        }
    finally:
        conn.close()


def create_user_account(full_name: str, username: str, email: str, password: str, role: str = "user") -> tuple[bool, str]:
    """Safely create a new user with hashed password."""
    clean_name = (full_name or "").strip()
    clean_user = (username or "").strip()
    clean_email = (email or "").strip().lower()

    if len(clean_name) < 2:
        return False, "Full name must be at least 2 characters."
    if len(clean_user) < 3:
        return False, "Username must be at least 3 characters."
    if "@" not in clean_email or "." not in clean_email:
        return False, "Please enter a valid email address."
    if len(password or "") < 8:
        return False, "Password must be at least 8 characters."

    conn = get_db_connection()
    try:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (clean_user, clean_email),
        ).fetchone()
        if existing:
            return False, "A user with that username or email already exists."

        pw_hash = generate_password_hash(password)
        conn.execute(
            """
            INSERT INTO users (full_name, username, email, password_hash, role, is_active)
            VALUES (?, ?, ?, ?, ?, 1)
            """,
            (clean_name, clean_user, clean_email, pw_hash, role),
        )
        conn.commit()
        return True, "Account created successfully. You can now sign in."
    finally:
        conn.close()


def log_support_request(request_type: str, identifier: str, message: str) -> None:
    """
    Store Forgot Password or Contact Admin requests in the SQLite alerts table
    so the administrator can review them inside Alerts & Notifications.
    """
    title = (
        f"Password Reset Request ({identifier})"
        if request_type == "forgot"
        else f"Admin Contact Request ({identifier})"
    )
    body = (message or "").strip() or (
        f"User '{identifier}' requested assistance from the login screen."
    )
    conn = get_db_connection()
    try:
        conn.execute(
            """
            INSERT INTO alerts (location_name, alert_type, severity, title, message, is_read, is_resolved)
            VALUES ('System Portal', 'System', 'Info', ?, ?, 0, 0)
            """,
            (title, body),
        )
        conn.commit()
    finally:
        conn.close()


def any_user_exists() -> bool:
    """Return True if at least one user account exists in SQLite."""
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
        return (row["cnt"] > 0) if row else False
    finally:
        conn.close()

