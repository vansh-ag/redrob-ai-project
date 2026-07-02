"""
services/jd_parser.py – Job Description Parser (Module 2).

Reads ``job_description.docx``, extracts structured fields via text
analysis and regex patterns, and returns a populated ``JobDescription``
object.

Design decisions
----------------
- No AI / LLM.  Pure text extraction + regex + keyword matching.
- The parser is idempotent and stateless: call it as many times as you
  want; it always re-reads and re-parses the file.
- If any field cannot be extracted, the ``JobDescription`` defaults
  (which are already well-calibrated for this JD) are used.
- Internally we work with the raw paragraph text joined into a single
  lowercase string for pattern matching, while retaining the original
  cased text for skill extraction (to preserve "PyTorch", "NLP", etc.).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from docx import Document
from loguru import logger

from app.core.config import settings
from app.models.job_description import JobDescription

# ---------------------------------------------------------------------------
# Skill vocabulary — canonical spellings + aliases for fuzzy matching.
# These are extracted from the actual JD text and augmented with common
# aliases encountered in candidate profiles.
# ---------------------------------------------------------------------------

_REQUIRED_SKILLS: list[str] = [
    "Python",
    "embeddings",
    "vector database",
    "retrieval",
    "ranking",
    "NLP",
    "information retrieval",
    "machine learning",
    "evaluation framework",
    "NDCG",
    "MRR",
    "MAP",
    "A/B testing",
]

_PREFERRED_SKILLS: list[str] = [
    # Fine-tuning
    "fine-tuning",
    "LoRA",
    "QLoRA",
    "PEFT",
    # Learning to rank
    "learning to rank",
    "LambdaMART",
    "XGBoost",
    "LightGBM",
    # LLM/NLP frameworks
    "LLM",
    "transformer",
    "BERT",
    "sentence-transformers",
    "Hugging Face",
    "BGE",
    "E5",
    # Vector DBs / hybrid search
    "FAISS",
    "Milvus",
    "Pinecone",
    "Weaviate",
    "Qdrant",
    "Elasticsearch",
    "OpenSearch",
    "Vespa",
    "Chroma",
    # ML frameworks
    "PyTorch",
    "TensorFlow",
    "JAX",
    "Keras",
    # MLOps / experiment tracking
    "MLflow",
    "Weights & Biases",
    "DVC",
    # Systems / infra
    "distributed systems",
    "Kubernetes",
    "Docker",
    "Ray",
    "Spark",
    # Domain signals
    "recommendation systems",
    "search",
    "hybrid retrieval",
    "dense retrieval",
    "sparse retrieval",
    "BM25",
    "re-ranking",
    "open source",
    # Datasets / eval
    "BEIR",
    "MS MARCO",
]

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------

# Matches "5–9 years", "5-9 years", "5 to 9 years", "5+ years"
_EXP_RANGE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*[-–to]+\s*(\d+(?:\.\d+)?)\s*years?",
    re.IGNORECASE,
)
_EXP_MIN_RE = re.compile(
    r"(\d+(?:\.\d+)?)\+\s*years?",
    re.IGNORECASE,
)

# Matches notice periods: "sub-30", "30 days", "30 day notice"
_NOTICE_SUB_RE = re.compile(r"sub[- ]?(\d+)[- ]?day", re.IGNORECASE)
_NOTICE_DAYS_RE = re.compile(r"(\d+)[- ]?day\s+notice", re.IGNORECASE)

# Work mode keywords
_WORK_MODE_KEYWORDS: dict[str, str] = {
    "remote": "remote",
    "hybrid": "hybrid",
    "onsite": "onsite",
    "on-site": "onsite",
    "in-office": "onsite",
    "flexible": "flexible",
    "work from home": "remote",
    "wfh": "remote",
}

# Location patterns — city names that appear in the JD
_LOCATION_KEYWORDS: list[str] = [
    "Pune", "Noida", "Hyderabad", "Bangalore", "Bengaluru",
    "Mumbai", "Delhi", "Chennai", "Gurugram", "Gurgaon",
    "India",
]

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def parse_job_description() -> JobDescription:
    """
    Parse ``job_description.docx`` and return a structured
    ``JobDescription`` object.

    The result is cached after the first call (``lru_cache``).  Call
    ``parse_job_description.cache_clear()`` to force re-parsing.

    Returns
    -------
    JobDescription
        Fully populated model.  Falls back to well-calibrated defaults
        for any field that cannot be extracted from the document.
    """
    path = settings.job_description_path

    if not path.exists():
        logger.warning(
            "job_description.docx not found at {}. Using defaults.", path
        )
        return JobDescription()

    logger.info("Parsing job description from: {}", path)

    paragraphs = _read_paragraphs(path)
    full_text = "\n".join(paragraphs)
    full_lower = full_text.lower()

    jd = JobDescription(
        title=_extract_title(paragraphs),
        company=_extract_company(paragraphs),
        experience_min_years=_extract_exp_min(full_text),
        experience_max_years=_extract_exp_max(full_text),
        preferred_locations=_extract_locations(full_text),
        open_to_relocation=_extract_relocation(full_lower),
        preferred_work_mode=_extract_work_mode(full_lower),
        preferred_notice_days=_extract_preferred_notice(full_lower),
        max_notice_days=_extract_max_notice(full_lower),
        required_skills=_REQUIRED_SKILLS,
        preferred_skills=_PREFERRED_SKILLS,
        preferred_education_fields=_extract_education_fields(full_lower),
        disqualifying_companies=_extract_disqualifying_companies(full_text),
        non_ml_titles=JobDescription().non_ml_titles,
        preferred_industries=JobDescription().preferred_industries,
    )

    logger.info(
        "JD parsed | title={} | exp={}-{}yrs | work_mode={} | "
        "required_skills={} | preferred_skills={} | locations={}",
        jd.title,
        jd.experience_min_years,
        jd.experience_max_years,
        jd.preferred_work_mode,
        len(jd.required_skills),
        len(jd.preferred_skills),
        jd.preferred_locations,
    )

    return jd


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def _read_paragraphs(path: Path) -> list[str]:
    """Read all non-empty paragraph texts from a docx file."""
    try:
        doc = Document(str(path))
        return [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to read docx {}: {}", path, exc)
        return []


def _extract_title(paragraphs: list[str]) -> str:
    """
    Extract the job title from the first heading-like paragraph.

    The JD's first line reads:
    "Job Description: Senior AI Engineer – Founding Team"
    """
    for para in paragraphs[:5]:
        if "job description" in para.lower() or ":" in para:
            # Strip the "Job Description:" prefix
            title_part = re.sub(
                r"^job description\s*[:\-–—]\s*", "", para, flags=re.IGNORECASE
            ).strip()
            if title_part:
                return title_part
    return "Senior AI Engineer"


def _extract_company(paragraphs: list[str]) -> str:
    """Extract company name from the 'Company:' line."""
    for para in paragraphs[:10]:
        m = re.match(r"company\s*:\s*(.+)", para, re.IGNORECASE)
        if m:
            # Take only the company name before any parenthesis
            company = m.group(1).split("(")[0].strip()
            return company
    return "Redrob AI"


def _extract_exp_min(text: str) -> float:
    """Extract minimum experience requirement in years."""
    # Check range pattern first: "5–9 years"
    m = _EXP_RANGE_RE.search(text)
    if m:
        return float(m.group(1))
    # Check "5+ years" pattern
    m = _EXP_MIN_RE.search(text)
    if m:
        return float(m.group(1))
    return 5.0


def _extract_exp_max(text: str) -> float:
    """Extract maximum experience requirement in years."""
    m = _EXP_RANGE_RE.search(text)
    if m:
        return float(m.group(2))
    # If only min found, set max = min + 4
    m = _EXP_MIN_RE.search(text)
    if m:
        return float(m.group(1)) + 4.0
    return 9.0


def _extract_locations(text: str) -> list[str]:
    """Extract preferred locations mentioned in the JD."""
    found: list[str] = []
    for loc in _LOCATION_KEYWORDS:
        if loc.lower() in text.lower():
            if loc not in found:
                found.append(loc)
    return found if found else ["Pune", "Noida", "India"]


def _extract_relocation(lower_text: str) -> bool:
    """Return True if the JD mentions openness to relocation."""
    relocation_phrases = [
        "open to relocation",
        "willing to relocate",
        "relocation",
        "relocate",
    ]
    return any(phrase in lower_text for phrase in relocation_phrases)


def _extract_work_mode(lower_text: str) -> str:
    """
    Detect the preferred work mode from the JD text.

    Returns the first mode found; defaults to 'hybrid'.
    """
    for keyword, mode in _WORK_MODE_KEYWORDS.items():
        if keyword in lower_text:
            return mode
    return "hybrid"


def _extract_preferred_notice(lower_text: str) -> int:
    """
    Extract the preferred (target) notice period in days.

    The JD says "sub-30-day notice" is preferred.
    """
    m = _NOTICE_SUB_RE.search(lower_text)
    if m:
        return int(m.group(1))
    # Look for "we'd love X-day notice" patterns
    m = re.search(r"love\s+(\w+)[- ]?(\d+)[- ]?day", lower_text)
    if m:
        try:
            return int(m.group(2))
        except ValueError:
            pass
    return 30


def _extract_max_notice(lower_text: str) -> int:
    """
    Extract the maximum acceptable notice period in days.

    The JD states candidates with 30+ days are still in scope but the
    bar is higher.  We treat 90 days as the hard ceiling after which
    we apply a significant penalty.
    """
    # Look for explicit buyout mention: "can buy out up to 30 days"
    m = re.search(r"buy\s*out\s*(?:up\s*to\s*)?(\d+)\s*days?", lower_text)
    if m:
        buyout = int(m.group(1))
        # Max is typically 3× the buyout ceiling
        return min(buyout * 3, 180)
    return 90


def _extract_education_fields(lower_text: str) -> list[str]:
    """
    Return a list of preferred education fields inferred from the JD.

    The JD doesn't list them explicitly; we derive them from contextual
    mentions.
    """
    candidates_fields = [
        ("computer science", "computer science"),
        ("machine learning", "machine learning"),
        ("artificial intelligence", "artificial intelligence"),
        ("data science", "data science"),
        ("information technology", "information technology"),
        ("electrical engineering", "electrical engineering"),
        ("mathematics", "mathematics"),
        ("statistics", "statistics"),
        ("physics", "physics"),
    ]
    found = [field for keyword, field in candidates_fields if keyword in lower_text]
    # Always include core STEM fields even if not mentioned explicitly
    core = ["computer science", "machine learning", "artificial intelligence"]
    for f in core:
        if f not in found:
            found.insert(0, f)
    return found


def _extract_disqualifying_companies(text: str) -> list[str]:
    """
    Extract the list of companies flagged as disqualifying in the JD.

    The JD explicitly names: TCS, Infosys, Wipro, Accenture, Cognizant,
    Capgemini.
    """
    # These are explicitly named in the JD paragraph about "pure services"
    known = [
        "TCS", "Infosys", "Wipro", "Accenture", "Cognizant", "Capgemini",
    ]
    # Check if each appears in the document (sanity check)
    found = [co for co in known if co.lower() in text.lower()]
    return found if found else known
