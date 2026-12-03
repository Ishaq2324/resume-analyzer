"""Transparent, deterministic ATS compatibility scoring engine."""

from __future__ import annotations

import re
from typing import Any

from services.nlp_utils import get_nlp

WEIGHTS: dict[str, float] = {
    "required_skills": 40.0,
    "relevant_experience": 25.0,
    "keyword_matching": 20.0,
    "education_qualifications": 10.0,
    "structure_readability": 5.0,
}

DEGREE_RANK: dict[str, int] = {
    "Associate / Diploma": 1,
    "Bachelor's Degree": 2,
    "Master's Degree": 3,
    "PhD / Doctorate": 4,
}


def _score_required_skills(
    job_data: dict[str, Any],
    skill_match: dict[str, Any],
) -> tuple[float, str]:
    """Compute Required Skill Coverage (0-100% of 40 points)."""
    required_skills = job_data.get("required_skills", [])
    preferred_skills = job_data.get("preferred_skills", [])
    matched_req = skill_match.get("matched_required_skills", [])
    matched_pref = skill_match.get("matched_preferred_skills", [])
    partial_req = [
        p for p in skill_match.get("partially_matched_skills", []) if p.get("tier") == "required"
    ]

    if required_skills:
        credit = len(matched_req) + 0.5 * len(partial_req)
        base_ratio = min(1.0, credit / len(required_skills))
        # Small bonus from preferred matches only when required coverage isn't already 100%
        pref_bonus = 0.0
        if preferred_skills and base_ratio < 1.0:
            pref_bonus = min(0.08, 0.08 * (len(matched_pref) / len(preferred_skills)))
        pct = min(100.0, (base_ratio + pref_bonus) * 100.0)
        detail = (
            f"Matched {len(matched_req)} of {len(required_skills)} required skills"
            + (f" (+{len(partial_req)} partial match)" if partial_req else "")
            + "."
        )
        return round(pct, 1), detail

    if preferred_skills:
        pct = min(100.0, (len(matched_pref) / len(preferred_skills)) * 100.0)
        detail = f"Matched {len(matched_pref)} of {len(preferred_skills)} listed job skills."
        return round(pct, 1), detail

    return 50.0, "No specific technical skills were explicitly isolated in the job description."


def _score_relevant_experience(
    resume_data: dict[str, Any],
    job_data: dict[str, Any],
) -> tuple[float, str]:
    """Compute Relevant Experience score (0-100% of 25 points)."""
    resume_years = float(resume_data.get("years_of_experience", 0.0))
    req_years = float(job_data.get("relevant_experience", {}).get("min_years", 0.0))

    if req_years > 0:
        years_ratio = min(1.0, resume_years / req_years)
    else:
        # When JD does not specify years, reward clear experience history
        has_exp_section = bool(resume_data.get("experience"))
        years_ratio = 0.85 if resume_years >= 1 or has_exp_section else 0.45

    # Responsibility & domain alignment between JD responsibilities and resume experience/projects
    resp_text = " ".join(job_data.get("responsibilities", [])) or job_data.get("text", "")
    exp_text = " ".join(
        resume_data.get("experience", []) + resume_data.get("projects", [])
    ) or resume_data.get("text", "")

    nlp = get_nlp()
    resp_tokens = {
        (t.lemma_ or t.text).lower()
        for t in nlp(resp_text[:15000])
        if not t.is_stop and not t.is_punct and len(t.text) > 2
    }
    exp_tokens = {
        (t.lemma_ or t.text).lower()
        for t in nlp(exp_text[:25000])
        if not t.is_stop and not t.is_punct and len(t.text) > 2
    }

    overlap_ratio = (len(resp_tokens & exp_tokens) / len(resp_tokens)) if resp_tokens else 0.5
    # Normalize overlap so realistic 45%+ domain token overlap scores strongly
    alignment_score = min(1.0, overlap_ratio / 0.45)

    pct = (0.60 * years_ratio + 0.40 * alignment_score) * 100.0
    if req_years > 0:
        detail = (
            f"Estimated {resume_years:.1f} yrs experience vs. {req_years:.1f}+ yrs required; "
            f"{round(overlap_ratio * 100)}% responsibility alignment."
        )
    else:
        detail = (
            f"Estimated {resume_years:.1f} yrs experience; "
            f"{round(overlap_ratio * 100)}% responsibility alignment."
        )
    return round(min(100.0, pct), 1), detail


def _score_keywords(
    resume_data: dict[str, Any],
    job_data: dict[str, Any],
    skill_match: dict[str, Any],
) -> tuple[float, str]:
    """Compute Job Description Keyword Matching (0-100% of 20 points)."""
    important_keywords = job_data.get("important_keywords", [])
    matched_keywords = skill_match.get("matched_keywords", [])

    if important_keywords:
        kw_ratio = len(matched_keywords) / len(important_keywords)
        pct = min(100.0, kw_ratio * 100.0)
        detail = f"Matched {len(matched_keywords)} of {len(important_keywords)} key domain terms."
        return round(pct, 1), detail

    # Fallback lexical overlap if JD had minimal non-skill keywords
    resume_words = set(re.findall(r"\b[a-z]{4,}\b", (resume_data.get("text") or "").lower()))
    jd_words = set(re.findall(r"\b[a-z]{4,}\b", (job_data.get("text") or "").lower()))
    if not jd_words:
        return 50.0, "Insufficient keywords in job description."
    pct = min(100.0, (len(resume_words & jd_words) / len(jd_words)) * 120.0)
    return round(pct, 1), "Computed from overall terminology overlap."


def _score_education(
    resume_data: dict[str, Any],
    job_data: dict[str, Any],
) -> tuple[float, str]:
    """Compute Education & Qualifications score (0-100% of 10 points)."""
    resume_degrees = resume_data.get("degrees", [])
    required_degrees = job_data.get("required_degrees", [])
    has_education_section = bool(resume_data.get("education"))
    has_certs = bool(resume_data.get("certifications"))

    resume_max = max((DEGREE_RANK.get(d, 0) for d in resume_degrees), default=0)
    # Job usually lists minimum acceptable degree (e.g. Bachelor's or Master's)
    req_min = min((DEGREE_RANK.get(d, 0) for d in required_degrees), default=0)

    if req_min > 0:
        if resume_max >= req_min:
            pct = 100.0 if (has_education_section or resume_max > req_min) else 90.0
            detail = f"Meets degree requirement ({', '.join(resume_degrees)})."
        elif resume_max > 0:
            pct = 65.0
            detail = (
                f"Resume lists {', '.join(resume_degrees)}; job mentions {', '.join(required_degrees)}."
            )
        else:
            pct = 35.0 if has_education_section or has_certs else 15.0
            detail = f"Job mentions {', '.join(required_degrees)}, not explicitly matched in resume."
    else:
        if resume_max > 0 and has_education_section:
            pct = 100.0
            detail = f"Education credentials clearly listed ({', '.join(resume_degrees)})."
        elif has_education_section or has_certs:
            pct = 80.0
            detail = "Education or certification credentials detected."
        else:
            pct = 40.0
            detail = "No dedicated education or certification section detected."

    return round(pct, 1), detail


def _score_structure(resume_data: dict[str, Any]) -> tuple[float, str]:
    """Compute Resume Structure & Readability score (0-100% of 5 points)."""
    metrics = resume_data.get("metrics", {})
    sections = set(resume_data.get("sections_detected", []))
    word_count = int(metrics.get("word_count", 0))
    bullet_count = int(metrics.get("bullet_count", 0))
    quantified = int(metrics.get("quantified_bullets", 0))
    action_verbs = int(metrics.get("action_verb_bullets", 0))

    points = 0.0
    notes: list[str] = []

    # Core sections (up to 40%)
    core_present = len(sections & {"summary", "skills", "experience", "education"})
    points += (core_present / 4.0) * 40.0
    if core_present < 4:
        missing_sec = sorted({"summary", "skills", "experience", "education"} - sections)
        notes.append(f"consider adding {', '.join(missing_sec)}")

    # Word count sweet spot: 250-1200 words (20%)
    if 250 <= word_count <= 1200:
        points += 20.0
    elif 120 <= word_count < 250 or 1200 < word_count <= 1800:
        points += 12.0
    else:
        points += 5.0
        notes.append("adjust resume length (aim for 350–900 words)")

    # Bullet usage (20%)
    if bullet_count >= 6:
        points += 20.0
    elif bullet_count >= 2:
        points += 12.0
    else:
        points += 4.0
        notes.append("use concise bullet points")

    # Quantified impact & action verbs (20%)
    impact_pts = min(10.0, quantified * 2.5) + min(10.0, action_verbs * 2.0)
    points += impact_pts
    if quantified == 0:
        notes.append("add measurable metrics")

    detail = (
        f"{len(sections)} core sections, {word_count} words, "
        f"{bullet_count} bullets ({quantified} quantified)."
    )
    if notes:
        detail += " Tip: " + "; ".join(notes) + "."
    return round(min(100.0, points), 1), detail


def calculate_ats_score(
    resume_data: dict[str, Any],
    job_data: dict[str, Any],
    skill_match: dict[str, Any],
) -> dict[str, Any]:
    """
    Calculate transparent ATS score (0-100) using weighted criteria:
    - Required skill coverage: 40%
    - Relevant experience: 25%
    - Job description keyword matching: 20%
    - Education and qualifications: 10%
    - Resume structure and readability: 5%
    """
    req_pct, req_detail = _score_required_skills(job_data, skill_match)
    exp_pct, exp_detail = _score_relevant_experience(resume_data, job_data)
    kw_pct, kw_detail = _score_keywords(resume_data, job_data, skill_match)
    edu_pct, edu_detail = _score_education(resume_data, job_data)
    str_pct, str_detail = _score_structure(resume_data)

    categories = [
        {
            "key": "required_skills",
            "label": "Required Skill Coverage",
            "weight": WEIGHTS["required_skills"],
            "percentage": req_pct,
            "weighted_score": round((req_pct / 100.0) * WEIGHTS["required_skills"], 2),
            "detail": req_detail,
        },
        {
            "key": "relevant_experience",
            "label": "Relevant Experience",
            "weight": WEIGHTS["relevant_experience"],
            "percentage": exp_pct,
            "weighted_score": round((exp_pct / 100.0) * WEIGHTS["relevant_experience"], 2),
            "detail": exp_detail,
        },
        {
            "key": "keyword_matching",
            "label": "Job Keyword Matching",
            "weight": WEIGHTS["keyword_matching"],
            "percentage": kw_pct,
            "weighted_score": round((kw_pct / 100.0) * WEIGHTS["keyword_matching"], 2),
            "detail": kw_detail,
        },
        {
            "key": "education_qualifications",
            "label": "Education & Qualifications",
            "weight": WEIGHTS["education_qualifications"],
            "percentage": edu_pct,
            "weighted_score": round((edu_pct / 100.0) * WEIGHTS["education_qualifications"], 2),
            "detail": edu_detail,
        },
        {
            "key": "structure_readability",
            "label": "Resume Structure & Readability",
            "weight": WEIGHTS["structure_readability"],
            "percentage": str_pct,
            "weighted_score": round((str_pct / 100.0) * WEIGHTS["structure_readability"], 2),
            "detail": str_detail,
        },
    ]

    total_score = round(sum(c["weighted_score"] for c in categories), 1)
    total_score = max(0.0, min(100.0, total_score))

    if total_score >= 80:
        rating_label = "Strong Match"
        rating_color = "success"
    elif total_score >= 60:
        rating_label = "Moderate Match"
        rating_color = "primary"
    elif total_score >= 40:
        rating_label = "Needs Tailoring"
        rating_color = "warning"
    else:
        rating_label = "Low Match"
        rating_color = "danger"

    return {
        "total_score": total_score,
        "rating_label": rating_label,
        "rating_color": rating_color,
        "categories": categories,
    }
