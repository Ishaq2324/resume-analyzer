"""Resume file validation, PDF/DOCX extraction, and structured section parsing."""

from __future__ import annotations

import os
import re
import uuid
import zipfile
from pathlib import Path
from typing import Any

import docx
import pdfplumber
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from config import Config
from services.nlp_utils import extract_skills_from_text, sanitize_untrusted_text


class ResumeParsingError(Exception):
    """Base exception for invalid or unreadable resume uploads."""


class ScannedPDFError(ResumeParsingError):
    """Raised when an uploaded PDF contains no extractable text layer (OCR needed)."""


SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": (
        "summary",
        "professional summary",
        "profile",
        "objective",
        "career objective",
        "about me",
    ),
    "skills": (
        "skills",
        "technical skills",
        "core competencies",
        "technologies",
        "tech stack",
        "skills & tools",
        "programming languages",
    ),
    "experience": (
        "experience",
        "work experience",
        "professional experience",
        "employment history",
        "career history",
        "internships",
    ),
    "projects": (
        "projects",
        "key projects",
        "academic projects",
        "personal projects",
        "selected projects",
    ),
    "education": (
        "education",
        "academic background",
        "educational qualifications",
        "academic qualifications",
    ),
    "certifications": (
        "certifications",
        "certificates",
        "licenses",
        "licenses & certifications",
        "courses & certifications",
    ),
}

ACTION_VERBS: frozenset[str] = frozenset(
    {
        "accelerated", "architected", "automated", "built", "collaborated",
        "created", "delivered", "deployed", "designed", "developed",
        "engineered", "enhanced", "established", "executed", "implemented",
        "improved", "increased", "integrated", "launched", "led",
        "managed", "migrated", "optimized", "orchestrated", "reduced",
        "refactored", "researched", "resolved", "scaled", "spearheaded",
        "streamlined", "tested", "trained", "transformed",
    }
)

DEGREE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PhD / Doctorate", re.compile(r"\b(ph\.?d|doctorate|doctor of philosophy)\b", re.IGNORECASE)),
    ("Master's Degree", re.compile(r"\b(master'?s|m\.?sc|m\.?s\.?|m\.?tech|m\.?e\.?|mba|mca)\b", re.IGNORECASE)),
    ("Bachelor's Degree", re.compile(r"\b(bachelor'?s|b\.?sc|b\.?s\.?|b\.?tech|b\.?e\.?|b\.?a\.?|bca)\b", re.IGNORECASE)),
    ("Associate / Diploma", re.compile(r"\b(associate'?s|diploma)\b", re.IGNORECASE)),
]


def _allowed_extension(filename: str) -> str:
    if "." not in filename:
        raise ResumeParsingError("File must have a .pdf or .docx extension.")
    ext = filename.rsplit(".", 1)[1].lower()
    if ext not in Config.ALLOWED_EXTENSIONS:
        raise ResumeParsingError("Unsupported file type. Please upload a PDF or DOCX file.")
    return ext


def _validate_magic_bytes(file_path: Path, ext: str) -> None:
    """Verify actual file signature matches the declared extension."""
    with open(file_path, "rb") as fh:
        header = fh.read(8)

    if ext == "pdf":
        if not header.startswith(b"%PDF-"):
            raise ResumeParsingError(
                "Invalid PDF file signature. Please upload a valid PDF document."
            )
    elif ext == "docx":
        if not header.startswith(b"PK\x03\x04"):
            raise ResumeParsingError(
                "Invalid DOCX file signature. Please upload a valid Word (.docx) document."
            )
        if not zipfile.is_zipfile(file_path):
            raise ResumeParsingError("Corrupted DOCX archive.")
        with zipfile.ZipFile(file_path, "r") as zf:
            if "word/document.xml" not in zf.namelist():
                raise ResumeParsingError(
                    "Uploaded archive is not a valid DOCX document."
                )


def _extract_pdf_text(file_path: Path) -> str:
    """Extract text from a text-based PDF using pdfplumber; detect scanned PDFs."""
    pages_text: list[str] = []
    page_count = 0
    has_images = False

    try:
        with pdfplumber.open(str(file_path)) as pdf:
            page_count = len(pdf.pages)
            if page_count == 0:
                raise ResumeParsingError("The uploaded PDF contains no pages.")
            for page in pdf.pages:
                if page.images:
                    has_images = True
                text = page.extract_text(x_tolerance=2, y_tolerance=2) or ""
                if text.strip():
                    pages_text.append(text.strip())
    except ResumeParsingError:
        raise
    except Exception as exc:
        raise ResumeParsingError(f"Could not read PDF file: {exc}") from exc

    combined = "\n\n".join(pages_text).strip()
    alnum_count = sum(1 for ch in combined if ch.isalnum())

    if alnum_count < 50:
        if has_images or page_count > 0:
            raise ScannedPDFError(
                "This PDF appears to be a scanned or image-only document with no selectable "
                "text layer. OCR (Optical Character Recognition) is required before ATS "
                "analysis. Please export a text-based PDF or upload a DOCX file."
            )
        raise ResumeParsingError("No readable text could be extracted from the PDF.")

    return combined


def _extract_docx_text(file_path: Path) -> str:
    """Extract text from paragraphs and tables in a DOCX file using python-docx."""
    try:
        document = docx.Document(str(file_path))
    except Exception as exc:
        raise ResumeParsingError(f"Could not read DOCX file: {exc}") from exc

    blocks: list[str] = []
    seen: set[str] = set()

    for para in document.paragraphs:
        line = para.text.strip()
        if line and line not in seen:
            blocks.append(line)
            seen.add(line)

    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                row_text = " | ".join(dict.fromkeys(cells))
                if row_text not in seen:
                    blocks.append(row_text)
                    seen.add(row_text)

    combined = "\n".join(blocks).strip()
    if sum(1 for ch in combined if ch.isalnum()) < 30:
        raise ResumeParsingError(
            "The uploaded DOCX file appears empty or contains no readable text."
        )
    return combined


def _detect_heading(line: str) -> str | None:
    """Match a line against known resume section headers."""
    cleaned = re.sub(r"[:\|\-_=•\*]+", " ", line).strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if not cleaned or len(cleaned.split()) > 5:
        return None
    for section, aliases in SECTION_ALIASES.items():
        if cleaned in aliases:
            return section
    return None


def _split_sections(text: str) -> dict[str, list[str]]:
    """Split resume text into logical sections based on detected headings."""
    sections: dict[str, list[str]] = {
        "header": [],
        "summary": [],
        "skills": [],
        "experience": [],
        "projects": [],
        "education": [],
        "certifications": [],
    }
    current = "header"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = _detect_heading(line)
        if heading:
            current = heading
            continue
        sections[current].append(line)
    return sections


def _extract_bullet_points(text: str) -> list[str]:
    """Extract resume bullet points or achievement statements."""
    bullets: list[str] = []
    bullet_prefix = re.compile(r"^\s*(?:[•\-\*\u2022\u25cf\u25aa]|(?:\d+\.))\s+")
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if bullet_prefix.match(stripped):
            clean_bullet = bullet_prefix.sub("", stripped).strip()
            if len(clean_bullet.split()) >= 4:
                bullets.append(clean_bullet)
    return bullets[:40]


def _estimate_years_of_experience(text: str, experience_lines: list[str]) -> float:
    """Estimate total years of experience from explicit mentions and date ranges."""
    # 1. Explicit mentions like "4+ years of experience"
    explicit_matches = re.findall(
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience|exp)",
        text,
        flags=re.IGNORECASE,
    )
    max_explicit = max((float(m) for m in explicit_matches), default=0.0)

    # 2. Date ranges inside experience section (e.g., 2020 - 2024 or 2021 - Present)
    exp_text = "\n".join(experience_lines) if experience_lines else text
    current_year = 2026
    ranges = re.findall(
        r"\b(20\d{2}|19\d{2})\s*(?:[-–—]|to)\s*(20\d{2}|present|current|now)\b",
        exp_text,
        flags=re.IGNORECASE,
    )
    total_range_years = 0.0
    for start_str, end_str in ranges:
        start_y = int(start_str)
        end_y = current_year if end_str.lower() in {"present", "current", "now"} else int(end_str)
        if 1980 <= start_y <= end_y <= current_year + 1:
            total_range_years += max(0.5, float(end_y - start_y))

    estimated = max(max_explicit, min(total_range_years, 35.0))
    return round(estimated, 1)


def _extract_degrees(text: str) -> list[str]:
    found: list[str] = []
    for label, pattern in DEGREE_PATTERNS:
        if pattern.search(text):
            found.append(label)
    return found


def parse_resume_text(raw_text: str, filename: str = "resume.txt") -> dict[str, Any]:
    """Parse sanitized resume text into structured sections, skills, and metrics."""
    clean_text = sanitize_untrusted_text(raw_text, max_chars=Config.MAX_RESUME_CHARS)
    sections = _split_sections(clean_text)
    skills = extract_skills_from_text(clean_text)
    bullets = _extract_bullet_points(clean_text)
    degrees = _extract_degrees("\n".join(sections["education"]) or clean_text)
    years_exp = _estimate_years_of_experience(clean_text, sections["experience"])

    words = re.findall(r"\b\w+\b", clean_text)
    word_count = len(words)

    quantified_bullets = sum(
        1 for b in bullets if re.search(r"\b\d+(?:\.\d+)?%|\$\d+|\b\d+[kKmMbB]?\+?\b", b)
    )
    action_verb_bullets = sum(
        1 for b in bullets if b.split()[0].lower().strip(",.") in ACTION_VERBS
    )

    present_sections = [
        name
        for name in ("summary", "skills", "experience", "projects", "education", "certifications")
        if sections[name]
    ]

    return {
        "filename": filename,
        "text": clean_text,
        "skills": skills,
        "summary": " ".join(sections["summary"])[:1200],
        "education": sections["education"][:20],
        "degrees": degrees,
        "experience": sections["experience"][:40],
        "projects": sections["projects"][:25],
        "certifications": sections["certifications"][:15],
        "bullet_points": bullets,
        "years_of_experience": years_exp,
        "sections_detected": present_sections,
        "metrics": {
            "word_count": word_count,
            "bullet_count": len(bullets),
            "quantified_bullets": quantified_bullets,
            "action_verb_bullets": action_verb_bullets,
            "section_count": len(present_sections),
        },
    }


def extract_and_parse_resume(file_storage: FileStorage) -> dict[str, Any]:
    """Validate an uploaded FileStorage, extract text securely, and clean up temp files."""
    if not file_storage or not file_storage.filename:
        raise ResumeParsingError("Please select a resume file to upload.")

    original_name = secure_filename(file_storage.filename) or "resume"
    ext = _allowed_extension(original_name)

    Config.UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
    temp_name = f"{uuid.uuid4().hex}_{original_name}"
    temp_path = Config.UPLOAD_FOLDER / temp_name

    try:
        file_storage.save(str(temp_path))

        file_size = temp_path.stat().st_size
        if file_size == 0:
            raise ResumeParsingError("The uploaded file is empty (0 bytes).")
        if file_size > Config.MAX_CONTENT_LENGTH:
            raise ResumeParsingError(
                f"File exceeds the maximum allowed size of {Config.MAX_UPLOAD_SIZE_MB} MB."
            )

        _validate_magic_bytes(temp_path, ext)

        if ext == "pdf":
            raw_text = _extract_pdf_text(temp_path)
        else:
            raw_text = _extract_docx_text(temp_path)

        return parse_resume_text(raw_text, filename=original_name)
    finally:
        # Always remove uploaded temporary file after extraction
        if temp_path.exists():
            try:
                os.remove(temp_path)
            except OSError:
                pass
