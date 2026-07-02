"""
models/ranking_result.py – Models for ranking output and explanation.

These are the data containers produced by the ranking + explanation pipeline
and consumed by the FastAPI response serializer and CSV generator.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ScoreBreakdown(BaseModel):
    """
    Granular component scores that feed into the final weighted score.

    All values are normalised to [0, 1] before weighting.
    """

    skill_score: float = Field(ge=0.0, le=1.0)
    experience_score: float = Field(ge=0.0, le=1.0)
    education_score: float = Field(ge=0.0, le=1.0)
    behaviour_score: float = Field(ge=0.0, le=1.0)
    hiring_constraint_score: float = Field(ge=0.0, le=1.0)
    trust_score: float = Field(ge=0.0, le=1.0)
    final_score: float = Field(ge=0.0, le=1.0)

    # Penalty flags (documented in breakdown for transparency)
    consistency_penalty: float = Field(default=0.0, ge=0.0, le=1.0)
    honeypot_flag: bool = False


class RankingResult(BaseModel):
    """
    A single ranked candidate entry as returned by the ranking engine.

    Holds a reference to the candidate_id, numeric scores, explanation
    text, and rank position.
    """

    candidate_id: str
    rank: int = Field(ge=1)
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str
    score_breakdown: ScoreBreakdown

    # Snapshot of key profile fields for quick response rendering
    # (avoids having to join back to the full candidate list)
    candidate_name: str
    current_title: str
    years_of_experience: float
    location: str
    country: str
