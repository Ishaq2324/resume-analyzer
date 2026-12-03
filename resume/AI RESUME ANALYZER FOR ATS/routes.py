"""Flask page and JSON API routes for AI Resume Analyzer."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    current_app,
    jsonify,
    redirect,
    render_template,
    request,
    url_for,
)

from config import Config
from database.db import (
    delete_analysis,
    get_analysis,
    get_dashboard_stats,
    get_resume_by_id,
    list_analyses,
    list_saved_resumes,
    save_analysis,
    save_or_get_resume,
)
from services.ai_feedback import generate_ai_feedback, test_openai_connection
from services.ats_scorer import calculate_ats_score
from services.job_analyzer import analyze_job_description
from services.resume_parser import (
    ResumeParsingError,
    ScannedPDFError,
    extract_and_parse_resume,
    parse_resume_text,
)
from services.skill_matcher import match_skills

main_bp = Blueprint("main", __name__)

ALLOWED_MODELS = [
    "gpt-4o-mini",
    "gpt-4o",
    "gpt-4.1-mini",
    "gpt-4.1",
    "gpt-4-turbo",
]


def _run_full_pipeline(
    resume_data: dict[str, Any],
    job_description: str,
    job_title: str = "",
) -> dict[str, Any]:
    """Execute job NLP parsing, skill matching, ATS scoring, AI feedback, and DB persistence."""
    job_data = analyze_job_description(job_description, provided_title=job_title)
    skill_match = match_skills(resume_data, job_data)
    ats_result = calculate_ats_score(resume_data, job_data, skill_match)
    ai_feedback = generate_ai_feedback(resume_data, job_data, skill_match, ats_result)

    db_path = current_app.config.get("DATABASE_PATH")
    resume_id = save_or_get_resume(
        filename=resume_data["filename"],
        extracted_text=resume_data["text"],
        parsed_data=resume_data,
        db_path=db_path,
    )

    missing_payload = {
        "required": skill_match["missing_required_skills"],
        "preferred": skill_match["missing_preferred_skills"],
        "partial": skill_match["partially_matched_skills"],
        "matched_required": skill_match["matched_required_skills"],
        "matched_preferred": skill_match["matched_preferred_skills"],
        "matched_keywords": skill_match["matched_keywords"],
        "missing_keywords": skill_match["missing_keywords"],
    }

    analysis_id = save_analysis(
        resume_id=resume_id,
        resume_filename=resume_data["filename"],
        extracted_resume_text=resume_data["text"],
        resume_data=resume_data,
        job_title=job_data["job_title"],
        job_description=job_data["text"],
        job_data=job_data,
        ats_score=ats_result["total_score"],
        score_breakdown=ats_result,
        matched_skills=skill_match["matched_skills"],
        missing_skills=missing_payload,
        ai_feedback=ai_feedback,
        db_path=db_path,
    )

    return {
        "analysis_id": analysis_id,
        "resume_id": resume_id,
        "resume_filename": resume_data["filename"],
        "job_title": job_data["job_title"],
        "ats_score": ats_result["total_score"],
        "score_breakdown": ats_result,
        "skill_match": skill_match,
        "ai_feedback": ai_feedback,
    }


def _update_env_file(updates: dict[str, str]) -> None:
    """Safely update keys in .env without leaking or breaking existing entries."""
    env_path: Path = current_app.config.get("ENV_PATH", Config.ENV_PATH)
    existing_lines: list[str] = []
    if env_path.exists():
        existing_lines = env_path.read_text(encoding="utf-8").splitlines()

    sanitized_updates = {
        k: re.sub(r"[\r\n]", "", v).strip() for k, v in updates.items()
    }
    seen: set[str] = set()
    new_lines: list[str] = []

    for line in existing_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in line:
            new_lines.append(line)
            continue
        key = line.split("=", 1)[0].strip()
        if key in sanitized_updates:
            new_lines.append(f"{key}={sanitized_updates[key]}")
            seen.add(key)
        else:
            new_lines.append(line)

    for key, val in sanitized_updates.items():
        if key not in seen:
            new_lines.append(f"{key}={val}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


@main_bp.route("/")
def index():
    """Landing page introducing the platform with CTA to analyze a resume."""
    db_path = current_app.config.get("DATABASE_PATH")
    stats = get_dashboard_stats(db_path=db_path)
    recent = list_analyses(limit=3, db_path=db_path)
    return render_template("index.html", stats=stats, recent_analyses=recent)


@main_bp.route("/dashboard")
def dashboard():
    """Comparison dashboard showing KPIs, charts, and multi-JD resume comparisons."""
    db_path = current_app.config.get("DATABASE_PATH")
    stats = get_dashboard_stats(db_path=db_path)
    analyses = list_analyses(limit=20, db_path=db_path)
    saved_resumes = list_saved_resumes(limit=10, db_path=db_path)
    return render_template(
        "dashboard.html",
        stats=stats,
        analyses=analyses,
        saved_resumes=saved_resumes,
    )


@main_bp.route("/analyze", methods=["GET", "POST"])
def analyze():
    """Resume upload & job description analysis page and form handler."""
    db_path = current_app.config.get("DATABASE_PATH")
    saved_resumes = list_saved_resumes(limit=15, db_path=db_path)
    preselected_resume_id = request.args.get("resume_id", "").strip()
    preselected_resume = (
        get_resume_by_id(preselected_resume_id, db_path=db_path)
        if preselected_resume_id
        else None
    )

    if request.method == "GET":
        return render_template(
            "analyze.html",
            saved_resumes=saved_resumes,
            preselected_resume=preselected_resume,
            api_configured=bool(Config.get_openai_api_key()),
            max_upload_mb=Config.MAX_UPLOAD_SIZE_MB,
        )

    # POST form submission fallback (non-JS or standard form post)
    job_description = request.form.get("job_description", "").strip()
    job_title = request.form.get("job_title", "").strip()
    reuse_resume_id = request.form.get("reuse_resume_id", "").strip()
    uploaded_file = request.files.get("resume")

    try:
        if uploaded_file and uploaded_file.filename:
            resume_data = extract_and_parse_resume(uploaded_file)
        elif reuse_resume_id:
            existing = get_resume_by_id(reuse_resume_id, db_path=db_path)
            if not existing:
                raise ResumeParsingError("Selected saved resume was not found.")
            resume_data = parse_resume_text(
                existing["extracted_text"], filename=existing["filename"]
            )
        else:
            raise ResumeParsingError("Please upload a PDF/DOCX resume or choose a saved resume.")

        result = _run_full_pipeline(resume_data, job_description, job_title=job_title)
        return redirect(url_for("main.results", analysis_id=result["analysis_id"]))
    except (ScannedPDFError, ResumeParsingError, ValueError) as exc:
        return render_template(
            "analyze.html",
            saved_resumes=saved_resumes,
            preselected_resume=preselected_resume,
            api_configured=bool(Config.get_openai_api_key()),
            max_upload_mb=Config.MAX_UPLOAD_SIZE_MB,
            error=str(exc),
            job_description=job_description,
            job_title=job_title,
        ), 400


@main_bp.route("/results/<analysis_id>")
def results(analysis_id: str):
    """Display ATS score, skill breakdown, extracted text, and AI feedback for an analysis."""
    db_path = current_app.config.get("DATABASE_PATH")
    record = get_analysis(analysis_id, db_path=db_path)
    if not record:
        return render_template("404.html", message="Analysis record not found."), 404

    # Fetch other analyses for the same resume to enable multi-JD comparison
    peer_analyses = []
    if record.get("resume_id"):
        all_recent = list_analyses(limit=50, db_path=db_path)
        peer_analyses = [
            a for a in all_recent if a.get("resume_id") == record["resume_id"]
        ]

    return render_template(
        "results.html",
        analysis=record,
        peer_analyses=peer_analyses,
    )


@main_bp.route("/history")
def history():
    """Display previous resume analyses stored in SQLite."""
    db_path = current_app.config.get("DATABASE_PATH")
    search = request.args.get("q", "").strip()
    analyses = list_analyses(limit=100, search=search, db_path=db_path)
    stats = get_dashboard_stats(db_path=db_path)
    return render_template(
        "history.html",
        analyses=analyses,
        search=search,
        stats=stats,
    )


@main_bp.route("/settings", methods=["GET", "POST"])
def settings():
    """Manage OpenAI API key and model configuration without exposing raw keys."""
    message = ""
    message_type = "info"

    if request.method == "POST":
        action = request.form.get("action", "save")
        model = request.form.get("openai_model", "").strip() or Config.get_openai_model()
        custom_model = request.form.get("custom_model", "").strip()
        if model == "custom" and custom_model:
            model = custom_model

        new_key = request.form.get("openai_api_key", "").strip()
        clear_key = request.form.get("clear_api_key") == "1"

        if action == "test":
            key_to_test = new_key or Config.get_openai_api_key()
            ok, msg = test_openai_connection(key_to_test, model)
            message = msg
            message_type = "success" if ok else "danger"
        else:
            env_updates: dict[str, str] = {"OPENAI_MODEL": model}
            os.environ["OPENAI_MODEL"] = model
            Config.OPENAI_MODEL = model

            if clear_key:
                env_updates["OPENAI_API_KEY"] = ""
                os.environ["OPENAI_API_KEY"] = ""
                Config.OPENAI_API_KEY = ""
            elif new_key:
                env_updates["OPENAI_API_KEY"] = new_key
                os.environ["OPENAI_API_KEY"] = new_key
                Config.OPENAI_API_KEY = new_key

            _update_env_file(env_updates)
            message = "Configuration saved successfully."
            message_type = "success"

    current_key = Config.get_openai_api_key()
    current_model = Config.get_openai_model()
    return render_template(
        "settings.html",
        api_configured=bool(current_key),
        masked_key=Config.mask_api_key(current_key),
        current_model=current_model,
        allowed_models=ALLOWED_MODELS,
        message=message,
        message_type=message_type,
    )


# ---------------------------------------------------------------------------
# JSON API Endpoints
# ---------------------------------------------------------------------------


@main_bp.route("/api/parse-preview", methods=["POST"])
def api_parse_preview():
    """Extract and preview resume text and parsed sections immediately on upload."""
    uploaded_file = request.files.get("resume")
    try:
        parsed = extract_and_parse_resume(uploaded_file)
        return jsonify(
            {
                "ok": True,
                "filename": parsed["filename"],
                "text": parsed["text"],
                "skills": parsed["skills"],
                "sections_detected": parsed["sections_detected"],
                "degrees": parsed["degrees"],
                "years_of_experience": parsed["years_of_experience"],
                "metrics": parsed["metrics"],
            }
        )
    except ScannedPDFError as exc:
        return jsonify({"ok": False, "error": str(exc), "error_code": "SCANNED_PDF"}), 422
    except ResumeParsingError as exc:
        return jsonify({"ok": False, "error": str(exc), "error_code": "INVALID_RESUME"}), 400


@main_bp.route("/api/resume/<resume_id>", methods=["GET"])
def api_get_saved_resume(resume_id: str):
    """Return a previously uploaded resume's parsed preview for multi-JD reuse."""
    db_path = current_app.config.get("DATABASE_PATH")
    record = get_resume_by_id(resume_id, db_path=db_path)
    if not record:
        return jsonify({"ok": False, "error": "Saved resume not found."}), 404
    parsed = record["parsed_data"]
    return jsonify(
        {
            "ok": True,
            "resume_id": record["id"],
            "filename": record["filename"],
            "text": record["extracted_text"],
            "skills": parsed.get("skills", []),
            "sections_detected": parsed.get("sections_detected", []),
            "years_of_experience": parsed.get("years_of_experience", 0),
            "metrics": parsed.get("metrics", {}),
        }
    )


@main_bp.route("/api/analyze", methods=["POST"])
def api_analyze():
    """Process resume upload (or saved resume_id) and job description, returning analysis JSON."""
    db_path = current_app.config.get("DATABASE_PATH")

    if request.content_type and "application/json" in request.content_type:
        payload = request.get_json(silent=True) or {}
        job_description = str(payload.get("job_description", "")).strip()
        job_title = str(payload.get("job_title", "")).strip()
        reuse_resume_id = str(payload.get("resume_id", "")).strip()
        raw_resume_text = str(payload.get("resume_text", "")).strip()
        uploaded_file = None
    else:
        job_description = request.form.get("job_description", "").strip()
        job_title = request.form.get("job_title", "").strip()
        reuse_resume_id = request.form.get("reuse_resume_id", "").strip()
        raw_resume_text = ""
        uploaded_file = request.files.get("resume")

    try:
        if uploaded_file and uploaded_file.filename:
            resume_data = extract_and_parse_resume(uploaded_file)
        elif reuse_resume_id:
            existing = get_resume_by_id(reuse_resume_id, db_path=db_path)
            if not existing:
                return jsonify({"ok": False, "error": "Selected saved resume was not found."}), 404
            resume_data = parse_resume_text(
                existing["extracted_text"], filename=existing["filename"]
            )
        elif raw_resume_text:
            resume_data = parse_resume_text(raw_resume_text, filename="pasted_resume.txt")
        else:
            return (
                jsonify(
                    {
                        "ok": False,
                        "error": "Please upload a PDF or DOCX resume file (or select a saved resume).",
                    }
                ),
                400,
            )

        result = _run_full_pipeline(resume_data, job_description, job_title=job_title)
        return jsonify(
            {
                "ok": True,
                "redirect_url": url_for("main.results", analysis_id=result["analysis_id"]),
                **result,
            }
        )
    except ScannedPDFError as exc:
        return jsonify({"ok": False, "error": str(exc), "error_code": "SCANNED_PDF"}), 422
    except (ResumeParsingError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": "An unexpected error occurred while analyzing the resume.",
                }
            ),
            500,
        )


@main_bp.route("/api/history", methods=["GET"])
def api_history():
    """Return stored analysis history as JSON."""
    db_path = current_app.config.get("DATABASE_PATH")
    search = request.args.get("q", "").strip()
    limit = min(int(request.args.get("limit", 50)), 200)
    records = list_analyses(limit=limit, search=search, db_path=db_path)
    items = [
        {
            "id": r["id"],
            "resume_id": r["resume_id"],
            "resume_filename": r["resume_filename"],
            "job_title": r["job_title"],
            "ats_score": r["ats_score"],
            "matched_skills_count": len(r["matched_skills"]),
            "missing_required_count": len(r["missing_skills"].get("required", [])),
            "created_at": r["created_at"],
            "results_url": url_for("main.results", analysis_id=r["id"]),
        }
        for r in records
    ]
    return jsonify({"ok": True, "count": len(items), "analyses": items})


@main_bp.route("/api/history/<analysis_id>", methods=["DELETE"])
def api_delete_history(analysis_id: str):
    """Delete a stored analysis by ID."""
    db_path = current_app.config.get("DATABASE_PATH")
    deleted = delete_analysis(analysis_id, db_path=db_path)
    if not deleted:
        return jsonify({"ok": False, "error": "Analysis not found."}), 404
    return jsonify({"ok": True})


@main_bp.route("/api/results/<analysis_id>", methods=["GET"])
def api_results(analysis_id: str):
    """Return full JSON details for a stored analysis."""
    db_path = current_app.config.get("DATABASE_PATH")
    record = get_analysis(analysis_id, db_path=db_path)
    if not record:
        return jsonify({"ok": False, "error": "Analysis not found."}), 404
    return jsonify({"ok": True, "analysis": record})


@main_bp.route("/api/settings/test", methods=["POST"])
def api_test_settings():
    """Verify an OpenAI API key and model server-side."""
    payload = request.get_json(silent=True) or {}
    raw_key = str(payload.get("openai_api_key", "")).strip()
    model = str(payload.get("openai_model", "")).strip() or Config.get_openai_model()
    key_to_test = raw_key or Config.get_openai_api_key()
    ok, msg = test_openai_connection(key_to_test, model)
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)
