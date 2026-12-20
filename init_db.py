"""
init_db.py
Safe database initialization and initial admin account setup script.

Usage:
  1. Interactive setup (recommended — asks you for admin password securely):
       python init_db.py

  2. Environment-variable setup (reads ADMIN_* values from .env):
       python init_db.py --from-env

  3. Optional non-interactive flag for automated local testing:
       python init_db.py --schema-only

Notice:
- No production passwords are hardcoded in this file.
- Passwords are always hashed using Werkzeug's scrypt/pbkdf2 hashing before storing.
"""

import argparse
import getpass
import os
import sys

from werkzeug.security import generate_password_hash
from config import Config
from backend.database import get_db_connection, init_schema, get_table_counts


def upsert_admin_account(full_name: str, username: str, email: str, password: str) -> str:
    """Create the initial admin account (or report if it already exists)."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters long.")

    conn = get_db_connection()
    try:
        existing = conn.execute(
            "SELECT id, username, email FROM users WHERE username = ? OR email = ?",
            (username, email),
        ).fetchone()

        if existing:
            return f"Account already exists (username='{existing['username']}', email='{existing['email']}'). No changes made."

        password_hash = generate_password_hash(password)
        conn.execute(
            """
            INSERT INTO users (full_name, username, email, password_hash, role, is_active)
            VALUES (?, ?, ?, ?, 'admin', 1)
            """,
            (full_name.strip(), username.strip(), email.strip().lower(), password_hash),
        )
        conn.commit()
        return f"Admin account created successfully for username='{username}'."
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description="Initialize SQLite database and optional admin account.")
    parser.add_argument("--schema-only", action="store_true", help="Create database tables only.")
    parser.add_argument("--from-env", action="store_true", help="Read ADMIN_* credentials from .env/environment.")
    parser.add_argument("--seed-sample-observations", action="store_true", help="Populate clearly labelled sample radar/satellite/lightning records if empty.")
    args = parser.parse_args()

    print(f"[1/2] Initializing SQLite schema at: {Config.DATABASE_PATH}")
    init_schema()
    print("      Database tables ready.")

    if args.seed_sample_observations:
        from backend.data_collection import seed_sample_observations_if_empty
        inserted = seed_sample_observations_if_empty()
        print(f"      Sample observations seeded: {inserted}")

    if args.schema_only:
        print("      Table counts:", get_table_counts())
        return

    print("[2/2] Setting up initial admin account...")
    if args.from_env:
        full_name = os.environ.get("ADMIN_NAME", "Project Administrator")
        username = os.environ.get("ADMIN_USERNAME", "admin")
        email = os.environ.get("ADMIN_EMAIL", "admin@nowcast.local")
        password = os.environ.get("ADMIN_PASSWORD", "")
        if not password:
            print("ERROR: ADMIN_PASSWORD is empty in your environment/.env file.")
            print("Set ADMIN_PASSWORD in .env or run 'python init_db.py' interactively.")
            sys.exit(1)
    else:
        default_name = os.environ.get("ADMIN_NAME", "Project Administrator")
        default_user = os.environ.get("ADMIN_USERNAME", "admin")
        default_email = os.environ.get("ADMIN_EMAIL", "admin@nowcast.local")

        full_name = input(f"  Full Name [{default_name}]: ").strip() or default_name
        username = input(f"  Username  [{default_user}]: ").strip() or default_user
        email = input(f"  Email     [{default_email}]: ").strip() or default_email
        password = getpass.getpass("  Password (min 8 chars, hidden): ")
        confirm = getpass.getpass("  Confirm Password: ")
        if password != confirm:
            print("ERROR: Passwords do not match.")
            sys.exit(1)

    try:
        msg = upsert_admin_account(full_name, username, email, password)
        print(f"      {msg}")
        print("      Current table counts:", get_table_counts())
    except ValueError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()

