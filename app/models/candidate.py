"""
models/candidate.py – Internal Pydantic models mirroring the candidate schema.

These models represent the *parsed* in-memory representation of a candidate.
They are intentionally strict so that bad data is caught at load time, not
silently propagated through the pipeline.
"""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class SalaryRange(BaseModel):
    """Expected salary range in INR Lakhs Per Annum."""

    min: float = Field(ge=0)
    max: float = Field(ge=0)


class Skill(BaseModel):
    """A single skill entry from the candidate profile."""

    name: str
    proficiency: str  # beginner | intermediate | advanced | expert
    endorsements: int = Field(ge=0)
    duration_months: int = Field(default=0, ge=0)


class CareerEntry(BaseModel):
    """A single position in the candidate's career history."""

    company: str
    title: str
    start_date: str  # ISO date string – kept as str to avoid parser overhead
    end_date: Optional[str] = None  # null means current role
    duration_months: int = Field(ge=0)
    is_current: bool
    industry: str
    company_size: str
    description: str


class EducationEntry(BaseModel):
    """A single education record."""

    institution: str
    degree: str
    field_of_study: str
    start_year: int
    end_year: int
    grade: Optional[str] = None
    tier: str = "unknown"  # tier_1 … tier_4 | unknown


class Certification(BaseModel):
    """A professional certification."""

    name: str
    issuer: str
    year: int


class Language(BaseModel):
    """A language spoken by the candidate."""

    language: str
    proficiency: str  # basic | conversational | professional | native


class RedrobSignals(BaseModel):
    """Platform-derived behavioural signals from the Redrob ecosystem."""

    profile_completeness_score: float = Field(ge=0, le=100)
    signup_date: str
    last_active_date: str
    open_to_work_flag: bool
    profile_views_received_30d: int = Field(ge=0)
    applications_submitted_30d: int = Field(ge=0)
    recruiter_response_rate: float = Field(ge=0, le=1)
    avg_response_time_hours: float = Field(ge=0)
    skill_assessment_scores: dict[str, float] = Field(default_factory=dict)
    connection_count: int = Field(ge=0)
    endorsements_received: int = Field(ge=0)
    notice_period_days: int = Field(ge=0, le=180)
    expected_salary_range_inr_lpa: SalaryRange
    preferred_work_mode: str  # remote | hybrid | onsite | flexible
    willing_to_relocate: bool
    github_activity_score: float  # 0-100 or -1 (no GitHub linked)
    search_appearance_30d: int = Field(ge=0)
    saved_by_recruiters_30d: int = Field(ge=0)
    interview_completion_rate: float = Field(ge=0, le=1)
    offer_acceptance_rate: float  # 0-1 or -1 (no offer history)
    verified_email: bool
    verified_phone: bool
    linkedin_connected: bool


class Profile(BaseModel):
    """Top-level profile block for a candidate."""

    anonymized_name: str
    headline: str
    summary: str
    location: str
    country: str
    years_of_experience: float = Field(ge=0)
    current_title: str
    current_company: str
    current_company_size: str
    current_industry: str


# ---------------------------------------------------------------------------
# Root model
# ---------------------------------------------------------------------------


class Candidate(BaseModel):
    """
    Complete candidate record as loaded from the dataset.

    This is the canonical internal representation used throughout the pipeline.
    """

    candidate_id: str  # e.g. CAND_0000001
    profile: Profile
    career_history: list[CareerEntry]
    education: list[EducationEntry] = Field(default_factory=list)
    skills: list[Skill] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
    redrob_signals: RedrobSignals

    # ------------------------------------------------------------------
    # Convenience helpers (computed, not stored)
    # ------------------------------------------------------------------

    def skill_names(self) -> list[str]:
        """Return a lowercased list of all skill names for quick matching."""
        return [s.name.lower() for s in self.skills]

    def total_experience_years(self) -> float:
        """Return years_of_experience from the profile block."""
        return self.profile.years_of_experience

    def current_role(self) -> str:
        """Return the current job title."""
        return self.profile.current_title

    def highest_education_tier(self) -> str:
        """
        Return the best (lowest number = highest prestige) education tier.
        Falls back to 'unknown' if no education records exist.
        """
        tier_order = ["tier_1", "tier_2", "tier_3", "tier_4", "unknown"]
        tiers = [e.tier for e in self.education]
        for tier in tier_order:
            if tier in tiers:
                return tier
        return "unknown"
