"""Flask application entry point and factory for AI Resume Analyzer."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge

from config import Config
from database.db import init_db
from routes import main_bp


def create_app(test_config: dict | None = None) -> Flask:
    """Create and configure the Flask application instance."""
    app = Flask(__name__)
    app.config.from_object(Config)

    if test_config:
        app.config.update(test_config)

    Path(app.config["UPLOAD_FOLDER"]).mkdir(parents=True, exist_ok=True)
    init_db(app.config["DATABASE_PATH"])

    app.register_blueprint(main_bp)

    @app.template_filter("format_datetime")
    def format_datetime(iso_value: str) -> str:
        if not iso_value:
            return ""
        try:
            dt = datetime.fromisoformat(iso_value.replace("Z", "+00:00"))
            return dt.strftime("%b %d, %Y · %I:%M %p")
        except ValueError:
            return iso_value

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_err):
        msg = f"Uploaded file exceeds maximum allowed size of {Config.MAX_UPLOAD_SIZE_MB} MB."
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": msg}), 413
        return render_template("404.html", message=msg), 413

    @app.errorhandler(404)
    def handle_not_found(_err):
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "error": "Resource not found."}), 404
        return render_template("404.html", message="The requested page could not be found."), 404

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=Config.DEBUG)
