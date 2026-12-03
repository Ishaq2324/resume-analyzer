"""Application configuration and environment management."""

from __future__ import annotations

import os
import secrets
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"

# Load environment variables from .env if present
load_dotenv(dotenv_path=ENV_PATH)


class Config:
    """Central configuration for the AI Resume Analyzer application."""

    BASE_DIR: Path = BASE_DIR
    ENV_PATH: Path = ENV_PATH

    SECRET_KEY: str = os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32)
    DEBUG: bool = os.getenv("FLASK_DEBUG", "0").strip() in {"1", "true", "True"}

    UPLOAD_FOLDER: Path = BASE_DIR / "uploads"
    ALLOWED_EXTENSIONS: frozenset[str] = frozenset({"pdf", "docx"})

    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "5"))
    MAX_CONTENT_LENGTH: int = MAX_UPLOAD_SIZE_MB * 1024 * 1024

    # Database configuration
    _db_env = os.getenv("DATABASE_PATH", "database/resume_analyzer.db")
    DATABASE_PATH: Path = (
        Path(_db_env) if Path(_db_env).is_absolute() else BASE_DIR / _db_env
    )

    # NLP & AI configuration
    SPACY_MODEL: str = os.getenv("SPACY_MODEL", "en_core_web_sm")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    # Text limits to protect against oversized payloads and prompt bloat
    MAX_RESUME_CHARS: int = 40000
    MAX_JOB_DESC_CHARS: int = 25000

    @classmethod
    def get_openai_api_key(cls) -> str:
        """Return the current OpenAI API key from environment or class config."""
        return (os.getenv("OPENAI_API_KEY") or cls.OPENAI_API_KEY or "").strip()

    @classmethod
    def get_openai_model(cls) -> str:
        """Return the configured OpenAI model name."""
        return (os.getenv("OPENAI_MODEL") or cls.OPENAI_MODEL or "gpt-4o-mini").strip()

    @classmethod
    def mask_api_key(cls, key: str | None = None) -> str:
        """Return a safely masked representation of an API key for UI display."""
        raw = (key if key is not None else cls.get_openai_api_key()).strip()
        if not raw:
            return "Not configured"
        if len(raw) <= 10:
            return "*" * len(raw)
        return f"{raw[:5]}...{raw[-4:]}"
