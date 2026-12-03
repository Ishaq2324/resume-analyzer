"""Compare parsed resume skills and keywords against job description requirements."""

from __future__ import annotations

from typing import Any

from services.nlp_utils import SKILL_RELATIONS, canonicalize_skill


def match_skills(
    resume_data: dict[str, Any],
    job_data: dict[str, Any],
) -> dict[str, Any]:
    """
    Classify job skills and keywords against the resume.

    Distinguishes:
    - matched_skills: exact canonical skill matches
    - partially_matched_skills: adjacent/related skills present in the resume
    - missing_required_skills: required job skills absent from the resume
    - missing_preferred_skills: preferred job skills absent from the resume
    - matched_keywords / missing_keywords: spaCy-extracted domain keywords
    """
    resume_skills = {canonicalize_skill(s) for s in resume_data.get("skills", [])}
    resume_text_lower = (resume_data.get("text") or "").lower()

    required_skills = [canonicalize_skill(s) for s in job_data.get("required_skills", [])]
    preferred_skills = [canonicalize_skill(s) for s in job_data.get("preferred_skills", [])]

    matched_required: list[str] = []
    matched_preferred: list[str] = []
    partially_matched: list[dict[str, str]] = []
    missing_required: list[str] = []
    missing_preferred: list[str] = []

    def _find_related(target_skill: str) -> str | None:
        related_candidates = SKILL_RELATIONS.get(target_skill, set())
        for candidate in sorted(related_candidates):
            if candidate in resume_skills:
                return candidate
        # Substring fallback for multi-word skills
        tokens = [t.lower() for t in target_skill.split() if len(t) > 2]
        if len(tokens) >= 2:
            for r_skill in sorted(resume_skills):
                if any(tok in r_skill.lower() for tok in tokens):
                    return r_skill
        return None

    for skill in required_skills:
        if skill in resume_skills:
            matched_required.append(skill)
        else:
            related = _find_related(skill)
            if related:
                partially_matched.append(
                    {
                        "required_skill": skill,
                        "matched_via": related,
                        "tier": "required",
                        "reason": f"Resume includes related skill '{related}', which partially overlaps with '{skill}'.",
                    }
                )
            else:
                missing_required.append(skill)

    for skill in preferred_skills:
        if skill in resume_skills:
            matched_preferred.append(skill)
        else:
            related = _find_related(skill)
            if related:
                partially_matched.append(
                    {
                        "required_skill": skill,
                        "matched_via": related,
                        "tier": "preferred",
                        "reason": f"Resume includes related skill '{related}' (preferred: '{skill}').",
                    }
                )
            else:
                missing_preferred.append(skill)

    # Deduplicate matched skills preserving order
    all_matched_skills = list(dict.fromkeys(matched_required + matched_preferred))

    # Keyword matching
    keywords = job_data.get("important_keywords", [])
    matched_keywords: list[str] = []
    missing_keywords: list[str] = []
    for kw in keywords:
        if kw.lower() in resume_text_lower:
            matched_keywords.append(kw)
        else:
            missing_keywords.append(kw)

    return {
        "matched_skills": all_matched_skills,
        "matched_required_skills": matched_required,
        "matched_preferred_skills": matched_preferred,
        "partially_matched_skills": partially_matched,
        "missing_required_skills": missing_required,
        "missing_preferred_skills": missing_preferred,
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
    }
