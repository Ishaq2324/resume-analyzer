"""Job description NLP parser using spaCy to extract skills, qualifications, and keywords."""

from __future__ import annotations

import re
from typing import Any

from config import Config
from services.nlp_utils import (
    extract_keywords_spacy,
    extract_skills_from_text,
    get_nlp,
    sanitize_untrusted_text,
)

PREFERRED_SECTION_MARKERS = re.compile(
    r"(?:preferred|nice\s+to\s+have|bonus|desired|plus|optional)\s*(?:skills|qualifications|experience)?\s*:?",
    re.IGNORECASE,
)
REQUIRED_SECTION_MARKERS = re.compile(
    r"(?:required|requirements|minimum\s+qualifications|must\s+have|basic\s+qualifications|what\s+you\s+bring)\s*:?",
    re.IGNORECASE,
)
RESPONSIBILITY_SECTION_MARKERS = re.compile(
    r"(?:responsibilities|what\s+you(?:'ll|\s+will)\s+do|key\s+duties|role\s+overview|duties)\s*:?",
    re.IGNORECASE,
)

DEGREE_REQUIREMENT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PhD / Doctorate", re.compile(r"\b(ph\.?d|doctorate)\b", re.IGNORECASE)),
    ("Master's Degree", re.compile(r"\b(master'?s|m\.?sc|m\.?s\.?|mba|m\.?tech)\b", re.IGNORECASE)),
    ("Bachelor's Degree", re.compile(r"\b(bachelor'?s|b\.?sc|b\.?s\.?|b\.?tech|b\.?e\.?|b\.?a\.?|undergraduate\s+degree)\b", re.IGNORECASE)),
    ("Associate / Diploma", re.compile(r"\b(associate'?s|diploma)\b", re.IGNORECASE)),
]


def _split_job_sections(text: str) -> dict[str, list[str]]:
    """Segment job description lines into required, preferred, responsibilities, and general."""
    sections: dict[str, list[str]] = {
        "general": [],
        "required": [],
        "preferred": [],
        "responsibilities": [],
    }
    current = "general"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if len(line.split()) <= 7:
            if PREFERRED_SECTION_MARKERS.search(line):
                current = "preferred"
                continue
            if REQUIRED_SECTION_MARKERS.search(line):
                current = "required"
                continue
            if RESPONSIBILITY_SECTION_MARKERS.search(line):
                current = "responsibilities"
                continue
        sections[current].append(line)
    return sections


def _infer_job_title(text: str, provided_title: str = "") -> str:
    """Use provided job title or infer a clean title from the opening lines."""
    if provided_title and provided_title.strip():
        return sanitize_untrusted_text(provided_title, max_chars=120)
    for line in text.splitlines()[:5]:
        cleaned = re.sub(r"^(?:job\s*title|position|role)\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
        if 2 <= len(cleaned.split()) <= 10 and len(cleaned) <= 90:
            if not cleaned.endswith("."):
                return cleaned
    return "Target Role"


def _extract_required_years(text: str) -> float:
    """Extract minimum required years of experience mentioned in a job description."""
    matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:to\s+\d+\s*)?(?:years?|yrs?)\s+(?:of\s+)?(?:experience|relevant|professional|industry|software)?",
        text,
        flags=re.IGNORECASE,
    )
    if not matches:
        return 0.0
    # Typically the primary requirement is the largest reasonable minimum <= 20
    candidates = [float(m) for m in matches if 0 < float(m) <= 20]
    return min(candidates) if len(candidates) == 1 else (max(candidates) if candidates else 0.0)


def _extract_qualifications(text: str) -> list[str]:
    """Identify degree and qualification lines."""
    qualifications: list[str] = []
    for label, pattern in DEGREE_REQUIREMENT_PATTERNS:
        if pattern.search(text):
            qualifications.append(label)

    for line in text.splitlines():
        stripped = re.sub(r"^[\-\*•\d\.]+\s*", "", line.strip())
        if len(stripped.split()) >= 4 and re.search(
            r"\b(degree|bachelor|master|phd|certification|certified|years?\s+of\s+experience|computer\s+science|engineering)\b",
            stripped,
            re.IGNORECASE,
        ):
            if stripped not in qualifications:
                qualifications.append(stripped)
    return qualifications[:10]


def _extract_responsibilities(text: str, resp_lines: list[str]) -> list[str]:
    """Extract bulleted or action-led responsibility statements."""
    source_lines = resp_lines if resp_lines else text.splitlines()
    nlp = get_nlp()
    responsibilities: list[str] = []

    for raw in source_lines:
        cleaned = re.sub(r"^[\-\*•\d\.]+\s*", "", raw.strip())
        if len(cleaned.split()) < 5:
            continue
        if resp_lines:
            responsibilities.append(cleaned)
        else:
            doc = nlp(cleaned[:300])
            first_token = next((t for t in doc if not t.is_space and not t.is_punct), None)
            if first_token and first_token.pos_ == "VERB":
                responsibilities.append(cleaned)

    return responsibilities[:12]


def analyze_job_description(raw_text: str, provided_title: str = "") -> dict[str, Any]:
    """Analyze a job description into structured requirements, skills, and keywords."""
    clean_text = sanitize_untrusted_text(raw_text, max_chars=Config.MAX_JOB_DESC_CHARS)
    if not clean_text or len(clean_text.split()) < 10:
        raise ValueError("Please provide a more detailed job description (at least 10 words).")

    job_title = _infer_job_title(clean_text, provided_title=provided_title)
    sections = _split_job_sections(clean_text)

    all_skills = extract_skills_from_text(clean_text)
    preferred_text = "\n".join(sections["preferred"])
    required_text = "\n".join(sections["required"] + sections["general"] + sections["responsibilities"])

    # Also detect inline preferred sentences like "Nice to have: Docker, Kubernetes"
    inline_preferred_lines: list[str] = []
    for line in clean_text.splitlines():
        if re.search(r"\b(preferred|nice\s+to\s+have|bonus|plus|desirable)\b", line, re.IGNORECASE):
            inline_preferred_lines.append(line)

    preferred_skills_set = set(extract_skills_from_text(preferred_text + "\n" + "\n".join(inline_preferred_lines)))
    required_skills_set = set(extract_skills_from_text(required_text))

    # Any skill explicitly in required stays required; skills only in preferred stay preferred
    preferred_only = sorted(preferred_skills_set - required_skills_set)
    required_skills = sorted(required_skills_set)

    # Fallback if section splitting placed everything in preferred or neither
    if not required_skills and all_skills:
        required_skills = sorted(set(all_skills) - set(preferred_only))

    min_years = _extract_required_years(clean_text)
    qualifications = _extract_qualifications(clean_text)
    degree_levels = [label for label, pat in DEGREE_REQUIREMENT_PATTERNS if pat.search(clean_text)]
    responsibilities = _extract_responsibilities(clean_text, sections["responsibilities"])

    important_keywords = extract_keywords_spacy(
        clean_text,
        top_n=25,
        exclude=[s.lower() for s in all_skills],
    )

    seniority = "Mid-Level"
    lower = clean_text.lower()
    if any(k in lower for k in ("senior", "staff", "principal", "lead", "architect")) or min_years >= 5:
        seniority = "Senior"
    elif any(k in lower for k in ("junior", "entry-level", "entry level", "intern", "graduate")) or (0 < min_years <= 2):
        seniority = "Entry / Junior"

    return {
        "job_title": job_title,
        "text": clean_text,
        "required_skills": required_skills,
        "preferred_skills": preferred_only,
        "all_skills": all_skills,
        "required_qualifications": qualifications,
        "required_degrees": degree_levels,
        "relevant_experience": {
            "min_years": min_years,
            "seniority": seniority,
        },
        "important_keywords": important_keywords,
        "responsibilities": responsibilities,
    }
