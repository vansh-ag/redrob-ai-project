"""
core/config.py – Application settings loaded from environment or defaults.

Uses Pydantic BaseSettings to allow environment-variable overrides while
keeping sensible defaults for local / hackathon usage.
"""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings


# ---------------------------------------------------------------------------
# Resolve the project root directory (two levels above this file)
# Project layout:  <root>/app/core/config.py
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Central configuration for the Redrob AI ranking backend."""

    # ------------------------------------------------------------------
    # Application meta
    # ------------------------------------------------------------------
    app_name: str = "Redrob AI – Candidate Ranking API"
    app_version: str = "1.0.0"
    debug: bool = False

    # ------------------------------------------------------------------
    # Data paths
    # ------------------------------------------------------------------
    data_dir: Path = Field(default=_PROJECT_ROOT / "data")

    # Primary dataset – switch to candidates.jsonl after full validation
    candidates_file: str = "sample_candidates.json"
    job_description_file: str = "job_description.docx"
    redrob_signals_file: str = "redrob_signals_doc.docx"

    # Output directory for generated CSVs
    output_dir: Path = Field(default=_PROJECT_ROOT / "output")

    # ------------------------------------------------------------------
    # Ranking parameters
    # ------------------------------------------------------------------
    top_k: int = 100  # Number of candidates to return

    # Scoring weights (must sum to 1.0)
    weight_skill: float = 0.40
    weight_experience: float = 0.25
    weight_behaviour: float = 0.15
    weight_hiring_constraint: float = 0.10
    weight_education: float = 0.05
    weight_trust: float = 0.05

    # ------------------------------------------------------------------
    # RapidFuzz / skill matching
    # ------------------------------------------------------------------
    skill_match_threshold: int = 80  # Minimum fuzzy match score (0-100)

    # ------------------------------------------------------------------
    # Server
    # ------------------------------------------------------------------
    host: str = "0.0.0.0"
    port: int = 8000

    model_config = {"env_prefix": "REDROB_", "case_sensitive": False}

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------
    @property
    def candidates_path(self) -> Path:
        """Absolute path to the candidates data file."""
        return self.data_dir / self.candidates_file

    @property
    def job_description_path(self) -> Path:
        """Absolute path to the job description docx."""
        return self.data_dir / self.job_description_file

    @property
    def redrob_signals_path(self) -> Path:
        """Absolute path to the redrob signals reference docx."""
        return self.data_dir / self.redrob_signals_file


# ---------------------------------------------------------------------------
# Module-level singleton – import this everywhere
# ---------------------------------------------------------------------------
settings = Settings()
