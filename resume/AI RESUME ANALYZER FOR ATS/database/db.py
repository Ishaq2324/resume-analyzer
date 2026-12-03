"""SQLite database operations for analyses and reusable resume records."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Generator

from config import Config


def get_db_path(db_path: Path | str | None = None) -> Path:
    """Resolve and ensure parent directory exists for the SQLite database."""
    target = Path(db_path) if db_path else Config.DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection with row factory and foreign keys enabled."""
    conn = sqlite3.connect(str(get_db_path(db_path)))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str | None = None) -> None:
    """Initialize SQLite tables and indexes if they do not exist."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS resumes (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                content_hash TEXT NOT NULL UNIQUE,
                extracted_text TEXT NOT NULL,
                parsed_data_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                resume_id TEXT,
                resume_filename TEXT NOT NULL,
                extracted_resume_text TEXT NOT NULL,
                resume_data_json TEXT NOT NULL,
                job_title TEXT NOT NULL DEFAULT '',
                job_description TEXT NOT NULL,
                job_data_json TEXT NOT NULL,
                ats_score REAL NOT NULL,
                score_breakdown_json TEXT NOT NULL,
                matched_skills_json TEXT NOT NULL,
                missing_skills_json TEXT NOT NULL,
                ai_feedback_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (resume_id) REFERENCES resumes(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_analyses_created_at
                ON analyses(created_at DESC);

            CREATE INDEX IF NOT EXISTS idx_analyses_resume_id
                ON analyses(resume_id);
            """
        )


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def save_or_get_resume(
    filename: str,
    extracted_text: str,
    parsed_data: dict[str, Any],
    db_path: Path | str | None = None,
) -> str:
    """Persist a parsed resume or return existing ID if content matches."""
    content_hash = hashlib.sha256(extracted_text.encode("utf-8")).hexdigest()
    parsed_json = json.dumps(parsed_data, ensure_ascii=False)

    with get_connection(db_path) as conn:
        existing = conn.execute(
            "SELECT id FROM resumes WHERE content_hash = ?",
            (content_hash,),
        ).fetchone()
        if existing:
            conn.execute(
                "UPDATE resumes SET filename = ?, parsed_data_json = ? WHERE id = ?",
                (filename, parsed_json, existing["id"]),
            )
            return str(existing["id"])

        resume_id = uuid.uuid4().hex[:12]
        conn.execute(
            """
            INSERT INTO resumes (id, filename, content_hash, extracted_text, parsed_data_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (resume_id, filename, content_hash, extracted_text, parsed_json, _utc_now_iso()),
        )
        return resume_id


def get_resume_by_id(
    resume_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a stored resume record by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM resumes WHERE id = ?",
            (resume_id,),
        ).fetchone()
    if not row:
        return None
    return {
        "id": row["id"],
        "filename": row["filename"],
        "extracted_text": row["extracted_text"],
        "parsed_data": json.loads(row["parsed_data_json"]),
        "created_at": row["created_at"],
    }


def list_saved_resumes(
    limit: int = 20,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return recently uploaded resumes for quick reuse against new job descriptions."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, created_at,
                   LENGTH(extracted_text) AS char_count
            FROM resumes
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def save_analysis(
    *,
    resume_id: str | None,
    resume_filename: str,
    extracted_resume_text: str,
    resume_data: dict[str, Any],
    job_title: str,
    job_description: str,
    job_data: dict[str, Any],
    ats_score: float,
    score_breakdown: dict[str, Any],
    matched_skills: list[str],
    missing_skills: dict[str, Any],
    ai_feedback: dict[str, Any],
    db_path: Path | str | None = None,
) -> str:
    """Save a complete ATS analysis record and return its unique analysis_id."""
    analysis_id = uuid.uuid4().hex[:12]
    created_at = _utc_now_iso()

    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO analyses (
                id, resume_id, resume_filename, extracted_resume_text,
                resume_data_json, job_title, job_description, job_data_json,
                ats_score, score_breakdown_json, matched_skills_json,
                missing_skills_json, ai_feedback_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_id,
                resume_id,
                resume_filename,
                extracted_resume_text,
                json.dumps(resume_data, ensure_ascii=False),
                job_title,
                job_description,
                json.dumps(job_data, ensure_ascii=False),
                round(float(ats_score), 2),
                json.dumps(score_breakdown, ensure_ascii=False),
                json.dumps(matched_skills, ensure_ascii=False),
                json.dumps(missing_skills, ensure_ascii=False),
                json.dumps(ai_feedback, ensure_ascii=False),
                created_at,
            ),
        )
    return analysis_id


def _deserialize_analysis(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a database row into a structured analysis dictionary."""
    missing_skills = json.loads(row["missing_skills_json"])
    matched_skills = json.loads(row["matched_skills_json"])
    return {
        "id": row["id"],
        "resume_id": row["resume_id"],
        "resume_filename": row["resume_filename"],
        "extracted_resume_text": row["extracted_resume_text"],
        "resume_data": json.loads(row["resume_data_json"]),
        "job_title": row["job_title"],
        "job_description": row["job_description"],
        "job_data": json.loads(row["job_data_json"]),
        "ats_score": row["ats_score"],
        "score_breakdown": json.loads(row["score_breakdown_json"]),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "ai_feedback": json.loads(row["ai_feedback_json"]),
        "created_at": row["created_at"],
    }


def get_analysis(
    analysis_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Retrieve a single analysis record by ID."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM analyses WHERE id = ?",
            (analysis_id,),
        ).fetchone()
    if not row:
        return None
    return _deserialize_analysis(row)


def list_analyses(
    limit: int = 50,
    offset: int = 0,
    search: str = "",
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List analysis summaries ordered from newest to oldest."""
    with get_connection(db_path) as conn:
        if search.strip():
            like = f"%{search.strip()}%"
            rows = conn.execute(
                """
                SELECT * FROM analyses
                WHERE resume_filename LIKE ?
                   OR job_title LIKE ?
                   OR job_description LIKE ?
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (like, like, like, limit, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM analyses
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
    return [_deserialize_analysis(r) for r in rows]


def delete_analysis(
    analysis_id: str,
    db_path: Path | str | None = None,
) -> bool:
    """Delete an analysis record by ID. Returns True if a row was deleted."""
    with get_connection(db_path) as conn:
        cur = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        return cur.rowcount > 0


def get_dashboard_stats(db_path: Path | str | None = None) -> dict[str, Any]:
    """Compute aggregate statistics for the dashboard."""
    with get_connection(db_path) as conn:
        agg = conn.execute(
            """
            SELECT
                COUNT(*) AS total_analyses,
                COALESCE(AVG(ats_score), 0) AS avg_score,
                COALESCE(MAX(ats_score), 0) AS best_score,
                COUNT(DISTINCT resume_id) AS unique_resumes
            FROM analyses
            """
        ).fetchone()
    return {
        "total_analyses": int(agg["total_analyses"]),
        "avg_score": round(float(agg["avg_score"]), 1),
        "best_score": round(float(agg["best_score"]), 1),
        "unique_resumes": int(agg["unique_resumes"]),
    }
