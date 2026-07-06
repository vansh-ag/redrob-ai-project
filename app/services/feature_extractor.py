"""
services/feature_extractor.py – Candidate Feature Extraction (Module 3).

Transforms a ``Candidate`` + ``JobDescription`` into a flat ``FeatureVector``
of normalised numeric values ready for the scoring engine.

Design
------
- Pure functions: no global state, fully deterministic.
- RapidFuzz used for all skill matching (handles typos, spacing, casing).
- Consistency / honeypot detection is rule-based (no ML required).
- All normalised values are clamped to [0, 1] before being stored.
- Batch helper ``extract_all()`` processes all candidates in one pass.

Normalisation caps (domain-calibrated)
---------------------------------------
- search_appearance_30d  : cap 500  → 1.0
- saved_by_recruiters_30d: cap 30   → 1.0
- avg_skill_endorsements : cap 100  → 1.0
- activity recency decay : 180 days → 0.0  (linear)
"""

from __future__ import annotations

import time
from datetime import date, datetime
from typing import Optional

from loguru import logger
from rapidfuzz import fuzz, process

from app.models.candidate import Candidate, CareerEntry, EducationEntry, Skill
from app.models.feature_vector import FeatureVector
from app.models.job_description import JobDescription

# ---------------------------------------------------------------------------
# Constants & calibration
# ---------------------------------------------------------------------------

_PROFICIENCY_MAP: dict[str, float] = {
    "beginner": 0.25,
    "intermediate": 0.55,
    "advanced": 0.80,
    "expert": 1.00,
}

_TIER_MAP: dict[str, float] = {
    "tier_1": 1.00,
    "tier_2": 0.75,
    "tier_3": 0.50,
    "tier_4": 0.25,
    "unknown": 0.10,
}

# Fuzzy match threshold (0-100).  Values below this are considered no-match.
_FUZZY_THRESHOLD = 80

# Normalisation caps
_CAP_SEARCH_APPEARANCE = 500
_CAP_SAVED_BY_RECRUITERS = 30
_CAP_ENDORSEMENTS = 100

# Recency: profile is considered "stale" after this many days inactive.
_RECENCY_DECAY_DAYS = 180

# Reference date for recency computation (today)
_TODAY: date = datetime.utcnow().date()

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def extract_features(candidate: Candidate, jd: JobDescription) -> FeatureVector:
    """
    Extract and return a ``FeatureVector`` for a single candidate.

    Parameters
    ----------
    candidate:
        Fully validated ``Candidate`` object.
    jd:
        Parsed ``JobDescription`` (from ``jd_parser.parse_job_description()``).

    Returns
    -------
    FeatureVector
        All fields normalised and ready for the scoring engine.
    """
    sig = candidate.redrob_signals

    # --- Experience -------------------------------------------------------
    total_exp_yrs = candidate.profile.years_of_experience
    exp_in_range = _experience_in_range(total_exp_yrs, jd)
    product_exp_yrs, services_only = _company_experience(
        candidate.career_history, jd.disqualifying_companies
    )

    # --- Skills -----------------------------------------------------------
    req_match_count, req_match_ratio = _match_skills(
        candidate.skills, jd.required_skills
    )
    pref_match_count, pref_match_ratio = _match_skills(
        candidate.skills, jd.preferred_skills
    )
    avg_proficiency = _avg_proficiency(candidate.skills)
    avg_endorsements = _normalise(
        _safe_mean([s.endorsements for s in candidate.skills]),
        cap=_CAP_ENDORSEMENTS,
    )
    skill_assess_avg = _skill_assessment_avg(sig.skill_assessment_scores)

    # --- Education --------------------------------------------------------
    edu_tier = _best_education_tier(candidate.education)
    relevant_field = _relevant_edu_field(
        candidate.education, jd.preferred_education_fields
    )

    # --- Behavioural signals ----------------------------------------------
    profile_completeness = _normalise(sig.profile_completeness_score, cap=100.0)
    open_to_work = 1.0 if sig.open_to_work_flag else 0.0
    offer_accept = _map_offer_acceptance(sig.offer_acceptance_rate)
    github = _map_github(sig.github_activity_score)
    search_norm = _normalise(sig.search_appearance_30d, cap=_CAP_SEARCH_APPEARANCE)
    saved_norm = _normalise(sig.saved_by_recruiters_30d, cap=_CAP_SAVED_BY_RECRUITERS)
    days_inactive = _days_since_active(sig.last_active_date)
    recency = _recency_score(days_inactive)

    # --- Hiring constraints -----------------------------------------------
    notice_days = sig.notice_period_days
    notice_score = _notice_period_score(notice_days, jd)
    location_score = _location_match(
        candidate.profile.location,
        candidate.profile.country,
        sig.willing_to_relocate,
        jd,
    )
    work_mode_score = _work_mode_match(sig.preferred_work_mode, jd.preferred_work_mode)
    relocate = 1.0 if sig.willing_to_relocate else 0.0

    # --- Trust / verification ---------------------------------------------
    verified_email = 1.0 if sig.verified_email else 0.0
    verified_phone = 1.0 if sig.verified_phone else 0.0
    linkedin = 1.0 if sig.linkedin_connected else 0.0

    # --- Consistency & honeypot detection ---------------------------------
    consistency_pen, role_pen, honeypot = _consistency_checks(candidate, jd)

    return FeatureVector(
        candidate_id=candidate.candidate_id,
        # Experience
        total_experience_years=total_exp_yrs,
        experience_in_range_flag=exp_in_range,
        product_company_experience_years=product_exp_yrs,
        services_only_flag=services_only,
        # Skills
        required_skill_match_count=req_match_count,
        required_skill_match_ratio=req_match_ratio,
        preferred_skill_match_count=pref_match_count,
        preferred_skill_match_ratio=pref_match_ratio,
        avg_skill_proficiency=avg_proficiency,
        avg_skill_endorsements=avg_endorsements,
        skill_assessment_avg=skill_assess_avg,
        # Education
        education_tier_score=edu_tier,
        relevant_field_flag=relevant_field,
        # Behaviour
        profile_completeness=profile_completeness,
        open_to_work=open_to_work,
        recruiter_response_rate=sig.recruiter_response_rate,
        interview_completion_rate=sig.interview_completion_rate,
        offer_acceptance_rate=offer_accept,
        github_activity_score=github,
        search_appearance_30d_norm=search_norm,
        saved_by_recruiters_30d_norm=saved_norm,
        days_since_last_active=days_inactive,
        activity_recency_score=recency,
        # Hiring constraints
        notice_period_days=notice_days,
        notice_period_score=notice_score,
        location_match_score=location_score,
        work_mode_match_score=work_mode_score,
        willing_to_relocate=relocate,
        # Trust
        verified_email=verified_email,
        verified_phone=verified_phone,
        linkedin_connected=linkedin,
        # Consistency
        consistency_penalty=consistency_pen,
        role_relevance_penalty=role_pen,
        honeypot_flag=honeypot,
    )


def extract_all(
    candidates: list[Candidate],
    jd: JobDescription,
) -> list[FeatureVector]:
    """
    Batch-extract features for every candidate in ``candidates``.

    Parameters
    ----------
    candidates:
        Full candidate list from ``candidate_loader.get_candidates()``.
    jd:
        Parsed ``JobDescription``.

    Returns
    -------
    list[FeatureVector]
        One ``FeatureVector`` per candidate, in the same order as input.
    """
    start = time.perf_counter()
    vectors: list[FeatureVector] = []

    for candidate in candidates:
        try:
            fv = extract_features(candidate, jd)
            vectors.append(fv)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Feature extraction failed for {} – skipping | error={}",
                candidate.candidate_id,
                exc,
            )

    elapsed = time.perf_counter() - start
    logger.info(
        "Feature extraction complete | candidates={} | elapsed={:.3f}s",
        len(vectors),
        elapsed,
    )
    return vectors


# ---------------------------------------------------------------------------
# Experience helpers
# ---------------------------------------------------------------------------


def _experience_in_range(years: float, jd: JobDescription) -> float:
    """
    Return 1.0 if experience is within the JD's preferred range,
    0.5 if slightly outside (±2 years), 0.0 if well outside.
    """
    lo, hi = jd.experience_min_years, jd.experience_max_years
    if lo <= years <= hi:
        return 1.0
    # Slight under / over – still useful candidates
    if (lo - 2) <= years < lo or hi < years <= (hi + 3):
        return 0.5
    return 0.0


def _company_experience(
    career: list[CareerEntry],
    disqualifying_companies: list[str],
) -> tuple[float, float]:
    """
    Compute product-company experience years and services-only flag.

    Returns
    -------
    tuple[float, float]
        (product_exp_years, services_only_flag)
    """
    dq_lower = {c.lower() for c in disqualifying_companies}
    product_months = 0
    services_months = 0

    for entry in career:
        company_lower = entry.company.lower()
        months = entry.duration_months
        is_services = any(dq in company_lower for dq in dq_lower)
        if is_services:
            services_months += months
        else:
            product_months += months

    total = product_months + services_months
    services_only = 1.0 if (total > 0 and product_months == 0) else 0.0
    product_years = round(product_months / 12, 2)
    return product_years, services_only


# ---------------------------------------------------------------------------
# Skill matching helpers
# ---------------------------------------------------------------------------


def _match_skills(
    candidate_skills: list[Skill],
    jd_skills: list[str],
) -> tuple[int, float]:
    """
    Fuzzy-match candidate skills against a JD skill list using RapidFuzz.

    Each JD skill is considered matched if at least one candidate skill
    achieves a ``token_set_ratio`` score >= ``_FUZZY_THRESHOLD``.

    Returns
    -------
    tuple[int, float]
        (match_count, match_ratio)
    """
    if not jd_skills or not candidate_skills:
        return 0, 0.0

    # Build a set of candidate skill names (lowercased) for matching
    cand_skill_names = [s.name.lower() for s in candidate_skills]

    matched = 0
    for jd_skill in jd_skills:
        jd_lower = jd_skill.lower()
        # Use process.extractOne for efficiency
        result = process.extractOne(
            jd_lower,
            cand_skill_names,
            scorer=fuzz.token_set_ratio,
            score_cutoff=_FUZZY_THRESHOLD,
        )
        if result is not None:
            matched += 1

    ratio = matched / len(jd_skills) if jd_skills else 0.0
    return matched, round(ratio, 4)


def _avg_proficiency(skills: list[Skill]) -> float:
    """Return the mean normalised proficiency across all skills."""
    if not skills:
        return 0.0
    scores = [_PROFICIENCY_MAP.get(s.proficiency.lower(), 0.25) for s in skills]
    return round(_safe_mean(scores), 4)


def _skill_assessment_avg(scores: dict[str, float]) -> float:
    """
    Compute the mean of skill_assessment_scores, normalised to [0, 1].

    Returns 0.0 if no assessments have been completed.
    """
    if not scores:
        return 0.0
    vals = list(scores.values())
    return round(_safe_mean(vals) / 100.0, 4)


# ---------------------------------------------------------------------------
# Education helpers
# ---------------------------------------------------------------------------


def _best_education_tier(education: list[EducationEntry]) -> float:
    """
    Return the highest-prestige tier score among all education records.
    """
    if not education:
        return _TIER_MAP["unknown"]
    best = max(_TIER_MAP.get(e.tier, 0.10) for e in education)
    return best


def _relevant_edu_field(
    education: list[EducationEntry],
    preferred_fields: list[str],
) -> float:
    """
    Return 1.0 if any education entry's field_of_study fuzzy-matches a
    preferred education field.
    """
    if not education or not preferred_fields:
        return 0.0

    preferred_lower = [f.lower() for f in preferred_fields]
    for entry in education:
        field_lower = entry.field_of_study.lower()
        result = process.extractOne(
            field_lower,
            preferred_lower,
            scorer=fuzz.token_set_ratio,
            score_cutoff=_FUZZY_THRESHOLD,
        )
        if result is not None:
            return 1.0
    return 0.0


# ---------------------------------------------------------------------------
# Behavioural signal helpers
# ---------------------------------------------------------------------------


def _map_offer_acceptance(rate: float) -> float:
    """Map offer_acceptance_rate: -1 (no history) → 0.5 (neutral)."""
    if rate < 0:
        return 0.5
    return _clamp(rate, 0.0, 1.0)


def _map_github(score: float) -> float:
    """Map github_activity_score: -1 (no GitHub) → 0.0."""
    if score < 0:
        return 0.0
    return _normalise(score, cap=100.0)


def _days_since_active(last_active_date: str) -> float:
    """
    Compute the number of days since the candidate was last active.

    Returns 999.0 if the date cannot be parsed.
    """
    try:
        last_date = date.fromisoformat(last_active_date)
        delta = (_TODAY - last_date).days
        return max(float(delta), 0.0)
    except (ValueError, TypeError):
        return 999.0


def _recency_score(days_inactive: float) -> float:
    """
    Convert raw days-inactive into a [0, 1] recency score.

    0 days  → 1.0 (active today)
    180 days → 0.0 (considered stale)
    Linear decay in between.
    """
    if days_inactive <= 0:
        return 1.0
    if days_inactive >= _RECENCY_DECAY_DAYS:
        return 0.0
    return round(1.0 - (days_inactive / _RECENCY_DECAY_DAYS), 4)


# ---------------------------------------------------------------------------
# Hiring constraint helpers
# ---------------------------------------------------------------------------


def _notice_period_score(days: int, jd: JobDescription) -> float:
    """
    Score the candidate's notice period against JD preferences.

    Scoring logic:
    - days <= preferred_notice_days (30)  → 1.0
    - preferred < days <= 60             → 0.7 (buyout feasible)
    - 60 < days <= max_notice_days (90)  → 0.4
    - days > max_notice_days             → 0.1 (significant barrier)
    """
    preferred = jd.preferred_notice_days
    max_n = jd.max_notice_days

    if days <= preferred:
        return 1.0
    if days <= 60:
        return 0.7
    if days <= max_n:
        return 0.4
    return 0.1


def _location_match(
    location: str,
    country: str,
    willing_to_relocate: bool,
    jd: JobDescription,
) -> float:
    """
    Score location match against JD preferred locations.

    - Exact / fuzzy city match → 1.0
    - Country match (India) with relocation willingness → 0.8
    - Country match without relocation → 0.5
    - International with relocation → 0.3
    - International without relocation → 0.0
    """
    loc_lower = location.lower()
    preferred_lower = [l.lower() for l in jd.preferred_locations]

    # Direct fuzzy match on city name
    result = process.extractOne(
        loc_lower,
        preferred_lower,
        scorer=fuzz.token_set_ratio,
        score_cutoff=85,
    )
    if result is not None:
        return 1.0

    # Country-level match
    if country.lower() in ("india", "in"):
        return 0.8 if willing_to_relocate else 0.5

    # International
    return 0.3 if willing_to_relocate else 0.1


def _work_mode_match(candidate_mode: str, jd_mode: str) -> float:
    """
    Score work-mode compatibility.

    - Exact match → 1.0
    - Candidate "flexible" or JD "flexible" → 0.9 (compatible)
    - One side hybrid, other remote/onsite → 0.6
    - Complete mismatch → 0.3
    """
    cand = candidate_mode.lower()
    jd = jd_mode.lower()

    if cand == jd:
        return 1.0
    if "flexible" in (cand, jd):
        return 0.9
    if jd == "hybrid" and cand in ("remote", "onsite"):
        return 0.6
    if cand == "hybrid" and jd in ("remote", "onsite"):
        return 0.7
    return 0.3


# ---------------------------------------------------------------------------
# Consistency / honeypot detection
# ---------------------------------------------------------------------------


def _consistency_checks(
    candidate: Candidate,
    jd: JobDescription,
) -> tuple[float, float, bool]:
    """
    Detect profile inconsistencies and honeypot patterns.

    Returns
    -------
    tuple[float, float, bool]
        (consistency_penalty, role_relevance_penalty, honeypot_flag)

    Checks performed
    ----------------
    1. Experience inflation: profile.years_of_experience >> career history total.
    2. Impossible experience: career history >> profile.years_of_experience.
    3. Senior title with very low experience.
    4. Expert skills with 0 duration_months across many skills (honeypot signal).
    5. Current role is a non-ML title → role relevance penalty.
    """
    consistency_penalty = 0.0
    role_penalty = 0.0
    honeypot = False

    # --- Check 1: Experience inflation -----------------------------------
    career_total_months = sum(e.duration_months for e in candidate.career_history)
    career_total_years = career_total_months / 12.0
    profile_years = candidate.profile.years_of_experience

    # Profile claims significantly more experience than career history supports
    if profile_years > 0 and career_total_years > 0:
        ratio = profile_years / max(career_total_years, 0.1)
        if ratio > 1.5:
            # Career significantly understates profile claims – mild penalty
            consistency_penalty = min(consistency_penalty + 0.15, 1.0)
        if ratio > 2.5:
            # Severe inconsistency – strong honeypot signal
            consistency_penalty = min(consistency_penalty + 0.25, 1.0)
            honeypot = True

    # --- Check 2: Career history exceeds plausible working life ----------
    if career_total_years > 45:
        consistency_penalty = min(consistency_penalty + 0.30, 1.0)
        honeypot = True

    # --- Check 3: Senior title + very low experience --------------------
    title_lower = candidate.profile.current_title.lower()
    senior_keywords = ["senior", "staff", "principal", "lead", "head", "director", "vp"]
    is_senior_title = any(kw in title_lower for kw in senior_keywords)
    if is_senior_title and profile_years < 3:
        consistency_penalty = min(consistency_penalty + 0.20, 1.0)

    # --- Check 4: Honeypot skill pattern ---------------------------------
    # Many expert skills, all with 0 duration → fake profile
    expert_skills = [s for s in candidate.skills if s.proficiency == "expert"]
    zero_duration_experts = [s for s in expert_skills if s.duration_months == 0]
    if len(expert_skills) >= 5 and len(zero_duration_experts) == len(expert_skills):
        consistency_penalty = min(consistency_penalty + 0.35, 1.0)
        honeypot = True

    # --- Check 5: Role relevance penalty ---------------------------------
    non_ml_lower = [t.lower() for t in jd.non_ml_titles]
    current_title_lower = candidate.profile.current_title.lower()

    # Check if current title fuzzy-matches any non-ML title
    role_match = process.extractOne(
        current_title_lower,
        non_ml_lower,
        scorer=fuzz.token_set_ratio,
        score_cutoff=75,
    )
    if role_match is not None:
        # Also check if they have at least some ML-relevant skills
        ml_keywords = [
            "machine learning", "ml", "ai", "nlp", "deep learning",
            "data science", "python", "pytorch", "tensorflow", "llm",
        ]
        cand_skill_names = [s.name.lower() for s in candidate.skills]
        has_ml_skill = any(
            any(ml in skill for ml in ml_keywords)
            for skill in cand_skill_names
        )
        # Also check career history descriptions for ML keywords
        career_text = " ".join(e.description.lower() for e in candidate.career_history)
        has_ml_in_career = any(ml in career_text for ml in ml_keywords)

        if not has_ml_skill and not has_ml_in_career:
            role_penalty = 0.40  # Strong penalty – non-ML role, no ML evidence
        else:
            role_penalty = 0.15  # Mild penalty – non-ML title but has ML exposure

    return (
        round(consistency_penalty, 4),
        round(role_penalty, 4),
        honeypot,
    )


# ---------------------------------------------------------------------------
# Public skill-name helper (used by explanation engine)
# ---------------------------------------------------------------------------


def get_matched_skill_names(
    candidate_skills: list[Skill],
    jd_skills: list[str],
    max_results: int = 5,
) -> list[str]:
    """
    Return the canonical JD skill names that fuzzy-matched the candidate.

    Parameters
    ----------
    candidate_skills:
        The candidate's full skill list.
    jd_skills:
        The JD's required or preferred skill list.
    max_results:
        Maximum number of matched names to return.

    Returns
    -------
    list[str]
        JD-side canonical skill names that were matched (original casing).
    """
    if not jd_skills or not candidate_skills:
        return []

    cand_skill_names = [s.name.lower() for s in candidate_skills]
    matched_names: list[str] = []

    for jd_skill in jd_skills:
        if len(matched_names) >= max_results:
            break
        jd_lower = jd_skill.lower()
        result = process.extractOne(
            jd_lower,
            cand_skill_names,
            scorer=fuzz.token_set_ratio,
            score_cutoff=_FUZZY_THRESHOLD,
        )
        if result is not None:
            matched_names.append(jd_skill)  # Return canonical JD spelling

    return matched_names


# ---------------------------------------------------------------------------
# Generic math helpers
# ---------------------------------------------------------------------------


def _normalise(value: float, cap: float) -> float:
    """Normalise a value to [0, 1] by capping at `cap`."""
    if cap <= 0:
        return 0.0
    return round(min(value / cap, 1.0), 4)


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a value to [lo, hi]."""
    return max(lo, min(hi, value))


def _safe_mean(values: list[float]) -> float:
    """Return the arithmetic mean, or 0.0 for an empty list."""
    if not values:
        return 0.0
    return sum(values) / len(values)
