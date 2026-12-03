"""Shared spaCy NLP utilities, skill taxonomy, and text sanitization helpers."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterable

import spacy
from spacy.language import Language
from spacy.matcher import PhraseMatcher

from config import Config

# Canonical skill -> list of recognized lowercase aliases / variations
SKILL_TAXONOMY: dict[str, list[str]] = {
    # Programming Languages
    "Python": ["python", "python3", "py"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Java": ["java", "jdk", "j2ee"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp", "c sharp"],
    "C": ["c language", "ansi c"],
    "Go": ["golang", "go language"],
    "Rust": ["rust", "rustlang"],
    "Ruby": ["ruby"],
    "PHP": ["php"],
    "Swift": ["swift"],
    "Kotlin": ["kotlin"],
    "Scala": ["scala"],
    "R": ["r programming", "r language", "rstudio"],
    "SQL": ["sql", "t-sql", "pl/sql", "plsql"],
    "Bash": ["bash", "shell scripting", "shell script", "zsh"],
    "PowerShell": ["powershell"],
    # Web & Frontend
    "HTML5": ["html", "html5"],
    "CSS3": ["css", "css3", "scss", "sass"],
    "Bootstrap": ["bootstrap", "bootstrap 5", "bootstrap5"],
    "Tailwind CSS": ["tailwind", "tailwind css", "tailwindcss"],
    "React": ["react", "reactjs", "react.js"],
    "Next.js": ["next.js", "nextjs"],
    "Angular": ["angular", "angularjs"],
    "Vue.js": ["vue", "vuejs", "vue.js"],
    "Svelte": ["svelte", "sveltekit"],
    "jQuery": ["jquery"],
    "Redux": ["redux"],
    "Webpack": ["webpack"],
    "Vite": ["vite"],
    # Backend & APIs
    "Flask": ["flask"],
    "Django": ["django", "django rest framework", "drf"],
    "FastAPI": ["fastapi"],
    "Node.js": ["node.js", "nodejs", "node"],
    "Express.js": ["express", "express.js", "expressjs"],
    "Spring Boot": ["spring boot", "spring", "spring mvc"],
    "ASP.NET": ["asp.net", ".net", "dotnet", ".net core"],
    "Ruby on Rails": ["rails", "ruby on rails"],
    "GraphQL": ["graphql"],
    "REST APIs": ["rest", "rest api", "rest apis", "restful", "restful apis"],
    "gRPC": ["grpc"],
    "Microservices": ["microservices", "microservice architecture"],
    # Databases & Caching
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql"],
    "SQLite": ["sqlite", "sqlite3"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "Elasticsearch": ["elasticsearch", "elastic search"],
    "Oracle": ["oracle db", "oracle database"],
    "SQL Server": ["sql server", "mssql", "microsoft sql server"],
    "DynamoDB": ["dynamodb"],
    "BigQuery": ["bigquery", "google bigquery"],
    "Snowflake": ["snowflake"],
    # Data Science, AI & NLP
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "dl", "neural networks"],
    "Natural Language Processing": ["nlp", "natural language processing"],
    "spaCy": ["spacy"],
    "NLTK": ["nltk"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "TensorFlow": ["tensorflow", "tf"],
    "PyTorch": ["pytorch"],
    "Keras": ["keras"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "SciPy": ["scipy"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "OpenAI API": ["openai", "openai api", "gpt-4", "gpt-3.5", "chatgpt api"],
    "LangChain": ["langchain"],
    "Hugging Face": ["hugging face", "huggingface", "transformers"],
    "LLMs": ["llm", "llms", "large language models", "generative ai", "genai"],
    "RAG": ["rag", "retrieval augmented generation"],
    "Computer Vision": ["computer vision", "opencv", "cv"],
    "Apache Spark": ["spark", "pyspark", "apache spark"],
    "Airflow": ["airflow", "apache airflow"],
    "Kafka": ["kafka", "apache kafka"],
    "ETL": ["etl", "elt", "data pipelines", "data pipeline"],
    "Tableau": ["tableau"],
    "Power BI": ["power bi", "powerbi"],
    # Cloud, DevOps & Infrastructure
    "AWS": ["aws", "amazon web services", "ec2", "s3", "aws lambda"],
    "Google Cloud": ["gcp", "google cloud", "google cloud platform"],
    "Azure": ["azure", "microsoft azure"],
    "Docker": ["docker", "dockerfile", "docker compose"],
    "Kubernetes": ["kubernetes", "k8s"],
    "Terraform": ["terraform"],
    "CI/CD": ["ci/cd", "cicd", "continuous integration", "continuous deployment"],
    "GitHub Actions": ["github actions"],
    "Jenkins": ["jenkins"],
    "Git": ["git", "github", "gitlab", "bitbucket"],
    "Linux": ["linux", "ubuntu", "unix"],
    "Nginx": ["nginx"],
    # Testing & Quality
    "Pytest": ["pytest"],
    "Unittest": ["unittest"],
    "Jest": ["jest"],
    "Cypress": ["cypress"],
    "Selenium": ["selenium"],
    "Playwright": ["playwright"],
    "TDD": ["tdd", "test-driven development", "unit testing"],
    # Security & Auth
    "OAuth 2.0": ["oauth", "oauth2", "oauth 2.0"],
    "JWT": ["jwt", "json web tokens"],
    "RBAC": ["rbac", "role-based access control"],
    # Methodologies & Soft / Domain Skills
    "Agile": ["agile", "scrum", "kanban"],
    "JIRA": ["jira"],
    "System Design": ["system design", "distributed systems", "scalability"],
    "Project Management": ["project management"],
    "Communication": ["communication", "stakeholder management", "cross-functional"],
    "Leadership": ["leadership", "mentoring", "team lead"],
    "Problem Solving": ["problem solving", "analytical thinking", "debugging"],
    "pdfplumber": ["pdfplumber"],
    "python-docx": ["python-docx"],
}

# Related skill clusters for partial/adjacent matching
SKILL_RELATIONS: dict[str, set[str]] = {
    "PostgreSQL": {"SQL", "MySQL", "SQLite", "SQL Server", "Oracle"},
    "MySQL": {"SQL", "PostgreSQL", "SQLite", "SQL Server"},
    "SQLite": {"SQL", "PostgreSQL", "MySQL"},
    "SQL Server": {"SQL", "PostgreSQL", "MySQL", "Oracle"},
    "SQL": {"PostgreSQL", "MySQL", "SQLite", "SQL Server", "BigQuery", "Snowflake"},
    "React": {"JavaScript", "TypeScript", "Next.js", "Vue.js", "Angular"},
    "Next.js": {"React", "JavaScript", "TypeScript"},
    "Vue.js": {"JavaScript", "TypeScript", "React", "Angular"},
    "Angular": {"TypeScript", "JavaScript", "React", "Vue.js"},
    "TypeScript": {"JavaScript"},
    "JavaScript": {"TypeScript"},
    "Flask": {"Python", "Django", "FastAPI", "REST APIs"},
    "Django": {"Python", "Flask", "FastAPI", "REST APIs"},
    "FastAPI": {"Python", "Flask", "Django", "REST APIs"},
    "Node.js": {"JavaScript", "TypeScript", "Express.js"},
    "Express.js": {"Node.js", "JavaScript", "REST APIs"},
    "AWS": {"Google Cloud", "Azure"},
    "Google Cloud": {"AWS", "Azure", "BigQuery"},
    "Azure": {"AWS", "Google Cloud"},
    "Docker": {"CI/CD", "Linux"},
    "Kubernetes": {"Terraform"},
    "GitHub Actions": {"CI/CD", "Jenkins", "Git"},
    "Jenkins": {"CI/CD", "GitHub Actions"},
    "PyTorch": {"TensorFlow", "Keras", "Deep Learning", "Machine Learning"},
    "TensorFlow": {"PyTorch", "Keras", "Deep Learning", "Machine Learning"},
    "spaCy": {"Natural Language Processing", "NLTK", "Python"},
    "NLTK": {"Natural Language Processing", "spaCy", "Python"},
    "OpenAI API": {"LLMs", "RAG", "LangChain", "Natural Language Processing"},
    "LangChain": {"LLMs", "RAG", "OpenAI API"},
    "LLMs": {"OpenAI API", "Natural Language Processing", "Deep Learning", "RAG"},
    "Scikit-learn": {"Machine Learning", "Pandas", "NumPy", "Python"},
    "Tailwind CSS": {"CSS3", "Bootstrap"},
    "Bootstrap": {"CSS3", "HTML5", "Tailwind CSS"},
    "Pytest": {"Unittest", "TDD", "Python"},
    "Unittest": {"Pytest", "TDD", "Python"},
}

# Build reverse lookup: lowercase alias -> canonical skill name
ALIAS_TO_CANONICAL: dict[str, str] = {}
for canonical, aliases in SKILL_TAXONOMY.items():
    ALIAS_TO_CANONICAL[canonical.lower()] = canonical
    for alias in aliases:
        ALIAS_TO_CANONICAL[alias.lower()] = canonical

# Common prompt-injection patterns found in untrusted documents
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions?", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions?", re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\s+", re.IGNORECASE),
    re.compile(r"system\s*prompt\s*:", re.IGNORECASE),
    re.compile(r"<\s*/?\s*(system|assistant|instruction|prompt)\s*>", re.IGNORECASE),
    re.compile(r"give\s+(this|the)\s+(resume|candidate)\s+(a\s+)?100(\s*%|\s*score)?", re.IGNORECASE),
]


@lru_cache(maxsize=1)
def get_nlp() -> Language:
    """Load and cache the spaCy pipeline, falling back to blank English if needed."""
    model_name = Config.SPACY_MODEL
    try:
        return spacy.load(model_name)
    except OSError:
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp


@lru_cache(maxsize=1)
def get_skill_matcher() -> PhraseMatcher:
    """Build a cached case-insensitive spaCy PhraseMatcher for the skill taxonomy."""
    nlp = get_nlp()
    matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
    for canonical, aliases in SKILL_TAXONOMY.items():
        terms = list({canonical, *aliases})
        patterns = [nlp.make_doc(term) for term in terms]
        matcher.add(canonical, patterns)
    return matcher


def extract_skills_from_text(text: str) -> list[str]:
    """Extract canonical skills from text using spaCy PhraseMatcher + regex safeguards."""
    if not text or not text.strip():
        return []

    nlp = get_nlp()
    matcher = get_skill_matcher()
    doc = nlp(text[:100000])
    found: set[str] = set()

    for match_id, _start, _end in matcher(doc):
        canonical = nlp.vocab.strings[match_id]
        found.add(canonical)

    # Extra regex matching for punctuated tech tokens like C++, C#, CI/CD, .NET, Node.js
    lower_text = text.lower()
    special_patterns = {
        "C++": r"(?<![a-z0-9])c\+\+(?![a-z0-9])",
        "C#": r"(?<![a-z0-9])c#(?![a-z0-9])",
        "CI/CD": r"(?<![a-z0-9])ci\s*/\s*cd(?![a-z0-9])",
        "ASP.NET": r"(?<![a-z0-9])\.net(?:\s+core)?(?![a-z0-9])",
        "Node.js": r"(?<![a-z0-9])node\.?js(?![a-z0-9])",
        "Next.js": r"(?<![a-z0-9])next\.?js(?![a-z0-9])",
        "Vue.js": r"(?<![a-z0-9])vue\.?js(?![a-z0-9])",
        "Express.js": r"(?<![a-z0-9])express\.?js(?![a-z0-9])",
        "OAuth 2.0": r"(?<![a-z0-9])oauth\s*2(?:\.0)?(?![a-z0-9])",
        "REST APIs": r"(?<![a-z0-9])restful?(?:\s+apis?)?(?![a-z0-9])",
    }
    for canonical, pattern in special_patterns.items():
        if re.search(pattern, lower_text):
            found.add(canonical)

    # Disambiguate single-letter 'C' and 'R' so normal prose doesn't false-positive
    if "C" in found and not re.search(r"(?<![a-z0-9])c\s*(?:,|/|language|programming)(?![a-z0-9])", lower_text):
        found.discard("C")
    if "R" in found and not re.search(r"(?<![a-z0-9])r\s*(?:,|/|programming|language|studio)(?![a-z0-9])", lower_text):
        found.discard("R")

    return sorted(found)


def canonicalize_skill(term: str) -> str:
    """Map a skill string to its canonical taxonomy name if known, else title-clean it."""
    cleaned = term.strip()
    key = cleaned.lower()
    if key in ALIAS_TO_CANONICAL:
        return ALIAS_TO_CANONICAL[key]
    return cleaned


def extract_keywords_spacy(text: str, top_n: int = 25, exclude: Iterable[str] = ()) -> list[str]:
    """Extract weighted domain keywords and noun phrases using spaCy linguistic features."""
    if not text or not text.strip():
        return []

    nlp = get_nlp()
    doc = nlp(text[:60000])
    excluded = {e.lower() for e in exclude}

    generic_stopwords = {
        "experience", "work", "working", "team", "ability", "strong", "skills",
        "skill", "years", "year", "role", "position", "company", "candidate",
        "responsibilities", "requirements", "qualifications", "preferred", "required",
        "must", "good", "excellent", "knowledge", "understanding", "using", "use",
        "build", "building", "develop", "developing", "support", "including", "related",
        "field", "degree", "bachelor", "master", "plus", "bonus", "opportunity",
        "environment", "solutions", "system", "systems", "project", "projects",
        "business", "technology", "technologies", "tools", "tool", "software",
    }

    freq: dict[str, int] = {}

    # 1. Token-level nouns & proper nouns (works even with blank tokenizer fallback)
    for token in doc:
        if token.is_stop or token.is_punct or token.is_space or token.like_num:
            continue
        lemma = (token.lemma_ or token.text).strip().lower()
        if len(lemma) < 3 or lemma in generic_stopwords or lemma in excluded:
            continue
        if token.pos_ in {"NOUN", "PROPN", ""}:
            if re.match(r"^[a-z][a-z0-9\+\#\.\-/]{2,}$", lemma):
                freq[lemma] = freq.get(lemma, 0) + (2 if token.pos_ == "PROPN" else 1)

    # 2. Noun chunks when parser is loaded
    if doc.has_annotation("DEP"):
        for chunk in doc.noun_chunks:
            phrase = " ".join(
                t.text.lower() for t in chunk if not t.is_stop and not t.is_punct
            ).strip()
            words = phrase.split()
            if 2 <= len(words) <= 3 and len(phrase) >= 5:
                if not all(w in generic_stopwords for w in words) and phrase not in excluded:
                    freq[phrase] = freq.get(phrase, 0) + 2

    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return [term for term, _count in ranked[:top_n]]


def sanitize_untrusted_text(text: str, max_chars: int = 40000) -> str:
    """Normalize whitespace, strip control characters, and neutralize injection directives."""
    if not text:
        return ""
    # Remove null bytes and non-printable control chars (keep newline and tab)
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Normalize line endings and collapse excessive blank lines
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()[:max_chars]


def redact_prompt_injections(text: str) -> tuple[str, bool]:
    """Flag and neutralize obvious prompt-injection directives before sending to an LLM."""
    flagged = False
    sanitized = text
    for pattern in INJECTION_PATTERNS:
        if pattern.search(sanitized):
            flagged = True
            sanitized = pattern.sub("[REDACTED_DIRECTIVE]", sanitized)
    return sanitized, flagged
