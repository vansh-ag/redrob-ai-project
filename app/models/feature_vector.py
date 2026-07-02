"""
models/feature_vector.py – Numeric feature representation of a candidate.

Produced by services/feature_extractor.py. Every field is a normalised
float [0,1] or a raw numeric/categorical value that the scoring engine
consumes.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class FeatureVector(BaseModel):
    """
    Structured numeric/categorical features extracted from a Candidate.

    Naming convention:
    - ``*_score`` fields are already normalised to [0, 1].
    - ``*_raw`` fields retain original units (years, days, %).
    - ``*_flag`` fields are boolean represented as 0.0 / 1.0.
    """

    candidate_id: str

    # ------------------------------------------------------------------
    # Experience features
    # ------------------------------------------------------------------
    total_experience_years: float = Field(ge=0)
    experience_in_range_flag: float = Field(ge=0, le=1)  # 1 if 5-9 yrs
    product_company_experience_years: float = Field(ge=0)
    services_only_flag: float = Field(ge=0, le=1)  # 1 = only services cos

    # ------------------------------------------------------------------
    # Skill features
    # ------------------------------------------------------------------
    required_skill_match_count: int = Field(ge=0)   # exact/fuzzy matches
    required_skill_match_ratio: float = Field(ge=0, le=1)
    preferred_skill_match_count: int = Field(ge=0)
    preferred_skill_match_ratio: float = Field(ge=0, le=1)
    avg_skill_proficiency: float = Field(ge=0, le=1)  # normalised
    avg_skill_endorsements: float = Field(ge=0)
    skill_assessment_avg: float = Field(ge=0, le=1)  # 0-1, -1 treated as 0

    # ------------------------------------------------------------------
    # Education features
    # ------------------------------------------------------------------
    education_tier_score: float = Field(ge=0, le=1)  # tier_1=1.0 … unknown=0.1
    relevant_field_flag: float = Field(ge=0, le=1)   # 1 = CS/ML/related

    # ------------------------------------------------------------------
    # Behavioural / Redrob signal features
    # ------------------------------------------------------------------
    profile_completeness: float = Field(ge=0, le=1)  # normalised 0-1
    open_to_work: float = Field(ge=0, le=1)           # boolean flag
    recruiter_response_rate: float = Field(ge=0, le=1)
    interview_completion_rate: float = Field(ge=0, le=1)
    offer_acceptance_rate: float = Field(ge=0, le=1)  # -1 mapped to 0.5 (neutral)
    github_activity_score: float = Field(ge=0, le=1)  # -1 mapped to 0
    search_appearance_30d_norm: float = Field(ge=0, le=1)
    saved_by_recruiters_30d_norm: float = Field(ge=0, le=1)
    days_since_last_active: float = Field(ge=0)        # raw days
    activity_recency_score: float = Field(ge=0, le=1)  # normalised recency

    # ------------------------------------------------------------------
    # Hiring constraint features
    # ------------------------------------------------------------------
    notice_period_days: int = Field(ge=0)
    notice_period_score: float = Field(ge=0, le=1)  # 1 = sub-30, penalty for 90+
    location_match_score: float = Field(ge=0, le=1)
    work_mode_match_score: float = Field(ge=0, le=1)
    willing_to_relocate: float = Field(ge=0, le=1)

    # ------------------------------------------------------------------
    # Trust / verification features
    # ------------------------------------------------------------------
    verified_email: float = Field(ge=0, le=1)
    verified_phone: float = Field(ge=0, le=1)
    linkedin_connected: float = Field(ge=0, le=1)

    # ------------------------------------------------------------------
    # Consistency / anomaly penalty features
    # ------------------------------------------------------------------
    consistency_penalty: float = Field(default=0.0, ge=0, le=1)
    # Raised when: career history implies impossible timelines,
    # or current role is fundamentally unrelated to JD.
    role_relevance_penalty: float = Field(default=0.0, ge=0, le=1)
    honeypot_flag: bool = False
