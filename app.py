"""
app.py
Main entry point for the Thunderstorm and Lightning Nowcasting System.

How to run locally:
  1. Activate virtual environment:  .venv\\Scripts\\activate
  2. Initialize database & admin:   python init_db.py
  3. Train AI/ML models:            python -m ml_models.thunderstorm_model
                                    python -m ml_models.lightning_model
  4. Start Flask web server:        python app.py
  5. Open browser at:               http://127.0.0.1:5000
"""

from flask import Flask
from config import Config
from backend.database import init_schema
from backend.routes import main_bp


def create_app() -> Flask:
    """Application factory creating and configuring the Flask app."""
    app = Flask(
        __name__,
        template_folder=str(Config.TEMPLATE_DIR),
        static_folder=str(Config.STATIC_DIR),
    )
    app.config.from_object(Config)

    # Ensure SQLite tables exist on startup (safe & idempotent)
    init_schema()

    # Register all page & API routes
    app.register_blueprint(main_bp)

    return app


app = create_app()

if __name__ == "__main__":
    print("=" * 68)
    print(f"  {Config.PROJECT_NAME}")
    print("  Open in your browser: http://127.0.0.1:5000")
    print("=" * 68)
    app.run(host="127.0.0.1", port=5000, debug=Config.DEBUG)

