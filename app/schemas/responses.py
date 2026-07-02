"""
schemas/responses.py – FastAPI response schemas.

These Pydantic models define the JSON shapes returned by the API layer.
They are deliberately separate from the internal models in ``app/models/``
so that we can evolve the internal representation without breaking the API
contract, and vice-versa.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Response body for GET /."""

    status: str = "ok"
    app_name: str
    version: str
    candidates_loaded: int
    message: str = "Redrob AI Candidate Ranking API is running."


# ---------------------------------------------------------------------------
# Candidate detail
# ---------------------------------------------------------------------------


class CandidateDetailResponse(BaseModel):
    """Response body for GET /candidate/{candidate_id}."""

    candidate_id: str
    name: str
    headline: str
    current_title: str
    current_company: str
    years_of_experience: float
    location: str
    country: str
    skills: list[str]
    education: list[dict[str, Any]]
    redrob_signals: dict[str, Any]


# ---------------------------------------------------------------------------
# Ranking / scoring detail
# ---------------------------------------------------------------------------


class ScoreBreakdownResponse(BaseModel):
    """Granular per-component scores for a ranked candidate."""

    skill_score: float
    experience_score: float
    education_score: float
    behaviour_score: float
    hiring_constraint_score: float
    trust_score: float
    final_score: float
    consistency_penalty: float
    honeypot_flag: bool


class RankedCandidateResponse(BaseModel):
    """A single ranked candidate entry returned by POST /rank."""

    candidate_id: str
    rank: int
    score: float
    reasoning: str
    candidate_name: str
    current_title: str
    years_of_experience: float
    location: str
    country: str
    score_breakdown: ScoreBreakdownResponse


# ---------------------------------------------------------------------------
# Rank endpoint
# ---------------------------------------------------------------------------


class RankRequest(BaseModel):
    """Optional request body for POST /rank.

    If ``top_k`` is omitted the server uses the configured default (100).
    """

    top_k: int = Field(default=100, ge=1, le=100)
    use_full_dataset: bool = Field(
        default=False,
        description="If true, switch from sample_candidates.json to candidates.jsonl.",
    )


class RankResponse(BaseModel):
    """Response body for POST /rank."""

    total_candidates_evaluated: int
    top_k: int
    candidates: list[RankedCandidateResponse]
    csv_path: str | None = None  # Path to the generated CSV, if written
