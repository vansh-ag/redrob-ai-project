"""
services/scoring_engine.py – Multi-Dimensional Candidate Scoring (Module 4).

Takes a ``FeatureVector`` (produced by the feature extractor) and returns a
``ScoreBreakdown`` with six independent component scores and a final weighted
score.

Scoring dimensions & weights (from settings)
--------------------------------------------
  Skill              40%  – required/preferred skill match + platform assessments
  Experience         25%  – years-in-range, product vs. services ratio
  Behaviour          15%  – engagement, recency, recruiter responsiveness
  Hiring Constraint  10%  – notice period, location, work-mode compatibility
  Education           5%  – institution prestige tier + field relevance
  Trust               5%  – verified email/phone/LinkedIn

Penalty model
-------------
Penalties are applied multiplicatively AFTER the weighted sum, so they
reduce but never amplify the score.

  combined_penalty = clamp(consistency_penalty + role_relevance_penalty, 0, 0.80)
  final_score = weighted_sum × (1 − combined_penalty)

Honeypot override: collapses final score to ≤ 0.05, effectively removing
the candidate from any top-100 result.
"""

from __future__ import annotations

import time

from loguru import logger

from app.core.config import settings
from app.models.feature_vector import FeatureVector
from app.models.job_description import JobDescription
from app.models.ranking_result import ScoreBreakdown

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def score_candidate(
    fv: FeatureVector,
    jd: JobDescription,
) -> ScoreBreakdown:
    """
    Compute a ``ScoreBreakdown`` for a single candidate feature vector.

    Parameters
    ----------
    fv:
        Feature vector produced by ``feature_extractor.extract_features()``.
    jd:
        Parsed job description (used for experience-range calibration).

    Returns
    -------
    ScoreBreakdown
        All component scores in [0, 1] plus the weighted final score.
    """
    skill_s = _score_skill(fv)
    experience_s = _score_experience(fv, jd)
    education_s = _score_education(fv)
    behaviour_s = _score_behaviour(fv)
    constraint_s = _score_hiring_constraint(fv)
    trust_s = _score_trust(fv)

    final = _compute_final(
        skill=skill_s,
        experience=experience_s,
        education=education_s,
        behaviour=behaviour_s,
        hiring_constraint=constraint_s,
        trust=trust_s,
        consistency_penalty=fv.consistency_penalty,
        role_relevance_penalty=fv.role_relevance_penalty,
        honeypot_flag=fv.honeypot_flag,
    )

    return ScoreBreakdown(
        skill_score=round(skill_s, 4),
        experience_score=round(experience_s, 4),
        education_score=round(education_s, 4),
        behaviour_score=round(behaviour_s, 4),
        hiring_constraint_score=round(constraint_s, 4),
        trust_score=round(trust_s, 4),
        final_score=round(final, 4),
        consistency_penalty=round(fv.consistency_penalty, 4),
        honeypot_flag=fv.honeypot_flag,
    )


def score_all(
    feature_vectors: list[FeatureVector],
    jd: JobDescription,
) -> list[ScoreBreakdown]:
    """
    Batch-score all candidates in one pass.

    Parameters
    ----------
    feature_vectors:
        Output of ``feature_extractor.extract_all()``.
    jd:
        Parsed job description.

    Returns
    -------
    list[ScoreBreakdown]
        One breakdown per vector, in the same order as input.
    """
    start = time.perf_counter()
    breakdowns: list[ScoreBreakdown] = []

    for fv in feature_vectors:
        try:
            bd = score_candidate(fv, jd)
            breakdowns.append(bd)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Scoring failed for {} – using zero scores | error={}",
                fv.candidate_id,
                exc,
            )
            breakdowns.append(_zero_breakdown())

    elapsed = time.perf_counter() - start
    logger.info(
        "Scoring complete | candidates={} | elapsed={:.3f}s",
        len(breakdowns),
        elapsed,
    )
    return breakdowns


# ---------------------------------------------------------------------------
# Component scorers
# ---------------------------------------------------------------------------


def _score_skill(fv: FeatureVector) -> float:
    """
    Skill Score – 40% of final.

    Formula
    -------
    ::

        skill = 0.55 × required_match_ratio
              + 0.25 × preferred_match_ratio
              + 0.15 × avg_skill_proficiency
              + 0.05 × skill_assessment_avg

    Required skills carry the majority weight because they represent the
    JD's non-negotiable baseline.  Preferred skills provide differentiation
    among otherwise similar candidates.  Proficiency and platform assessment
    scores act as confidence multipliers.
    """
    score = (
        0.55 * fv.required_skill_match_ratio
        + 0.25 * fv.preferred_skill_match_ratio
        + 0.15 * fv.avg_skill_proficiency
        + 0.05 * fv.skill_assessment_avg
    )
    return _clamp(score)


def _score_experience(fv: FeatureVector, jd: JobDescription) -> float:
    """
    Experience Score – 25% of final.

    Formula
    -------
    ::

        base  = 0.70 (in-range) | 0.40 (near-range) | proximity_partial
        bonus = product_ratio × 0.20        (max +0.20)
        pen   = services_only_flag × 0.25   (max −0.25)
        score = clamp(base + bonus − pen, 0, 1)

    "In-range" means years_of_experience is within [exp_min, exp_max].
    "Near-range" (±2 years) still scores meaningfully.
    Product-company bonus rewards candidates from non-services backgrounds.
    Services-only penalty implements the JD's explicit disqualifier for
    candidates whose entire career is at TCS/Infosys/Wipro/etc.
    """
    yrs = fv.total_experience_years

    # Base score from experience-in-range flag
    if fv.experience_in_range_flag == 1.0:
        base = 0.70
    elif fv.experience_in_range_flag == 0.5:
        base = 0.45
    else:
        # Partial credit proportional to proximity to range boundaries
        lo, hi = jd.experience_min_years, jd.experience_max_years
        if yrs < lo:
            # Under-experienced: scale by how close they are to min
            base = max(0.05, 0.25 * (yrs / max(lo, 1.0)))
        else:
            # Over-experienced: mild credit (could still be a great hire)
            base = 0.25

    # Product-company bonus (max 0.20)
    if yrs > 0:
        product_ratio = min(fv.product_company_experience_years / yrs, 1.0)
    else:
        product_ratio = 0.0
    bonus = product_ratio * 0.20

    # Services-only penalty
    penalty = fv.services_only_flag * 0.25

    return _clamp(base + bonus - penalty)


def _score_education(fv: FeatureVector) -> float:
    """
    Education Score – 5% of final.

    Formula
    -------
    ::

        edu = 0.60 × education_tier_score
            + 0.40 × relevant_field_flag

    Institution prestige matters less than field relevance for this
    particular JD (Senior AI Engineer at a startup).
    """
    score = 0.60 * fv.education_tier_score + 0.40 * fv.relevant_field_flag
    return _clamp(score)


def _score_behaviour(fv: FeatureVector) -> float:
    """
    Behaviour Score – 15% of final.

    Formula
    -------
    ::

        behaviour =
            0.25 × recruiter_response_rate   (responsiveness signal)
          + 0.20 × interview_completion_rate  (commitment signal)
          + 0.18 × activity_recency_score     (availability signal)
          + 0.12 × profile_completeness       (seriousness signal)
          + 0.10 × open_to_work               (intent signal)
          + 0.07 × offer_acceptance_rate      (historical reliability)
          + 0.04 × github_activity_score      (technical engagement)
          + 0.02 × saved_by_recruiters_30d    (social proof)
          + 0.02 × search_appearance_30d      (market demand)

    Weights reflect the JD's explicit instruction: "a perfect-on-paper
    candidate who hasn't logged in for 6 months and has a 5% recruiter
    response rate is, for hiring purposes, not actually available."

    Recruiter response rate and interview completion rate dominate because
    they are the strongest predictors of actual hirability.
    """
    score = (
        0.25 * fv.recruiter_response_rate
        + 0.20 * fv.interview_completion_rate
        + 0.18 * fv.activity_recency_score
        + 0.12 * fv.profile_completeness
        + 0.10 * fv.open_to_work
        + 0.07 * fv.offer_acceptance_rate
        + 0.04 * fv.github_activity_score
        + 0.02 * fv.saved_by_recruiters_30d_norm
        + 0.02 * fv.search_appearance_30d_norm
    )
    return _clamp(score)


def _score_hiring_constraint(fv: FeatureVector) -> float:
    """
    Hiring Constraint Score – 10% of final.

    Formula
    -------
    ::

        constraint =
            0.45 × notice_period_score   (speed-to-hire)
          + 0.40 × location_match_score  (physical availability)
          + 0.15 × work_mode_match_score (role compatibility)

    Notice period dominates because the JD explicitly says "sub-30 day
    is preferred; we can buy out up to 30 days."  Location match is
    nearly equally important for a hybrid Pune/Noida role.
    """
    score = (
        0.45 * fv.notice_period_score
        + 0.40 * fv.location_match_score
        + 0.15 * fv.work_mode_match_score
    )
    return _clamp(score)


def _score_trust(fv: FeatureVector) -> float:
    """
    Trust Score – 5% of final.

    Formula
    -------
    ::

        trust =
            0.40 × verified_email
          + 0.30 × verified_phone
          + 0.30 × linkedin_connected

    All three signals indicate the candidate is reachable and their
    profile has been validated to some degree on the platform.
    """
    score = (
        0.40 * fv.verified_email
        + 0.30 * fv.verified_phone
        + 0.30 * fv.linkedin_connected
    )
    return _clamp(score)


# ---------------------------------------------------------------------------
# Final score aggregation with penalty model
# ---------------------------------------------------------------------------


def _compute_final(
    skill: float,
    experience: float,
    education: float,
    behaviour: float,
    hiring_constraint: float,
    trust: float,
    consistency_penalty: float,
    role_relevance_penalty: float,
    honeypot_flag: bool,
) -> float:
    """
    Aggregate component scores into a single final score.

    Penalty model
    -------------
    Penalties are combined additively (capped at 80%) then applied
    multiplicatively so the weighted sum is never amplified — only reduced.

    ::

        combined_penalty  = clamp(consistency + role_penalty, 0, 0.80)
        final             = weighted_sum × (1 − combined_penalty)

    Honeypot override collapses the score to ≤ 0.05.

    Parameters
    ----------
    skill, experience, education, behaviour, hiring_constraint, trust:
        Component scores in [0, 1].
    consistency_penalty:
        From ``feature_extractor._consistency_checks()``.
    role_relevance_penalty:
        From ``feature_extractor._consistency_checks()``.
    honeypot_flag:
        If True, score collapses to near-zero.

    Returns
    -------
    float
        Final score in [0, 1].
    """
    w = settings

    weighted_sum = (
        w.weight_skill * skill
        + w.weight_experience * experience
        + w.weight_education * education
        + w.weight_behaviour * behaviour
        + w.weight_hiring_constraint * hiring_constraint
        + w.weight_trust * trust
    )

    # Combined penalty, capped at 80% reduction
    combined_penalty = _clamp(consistency_penalty + role_relevance_penalty, lo=0.0, hi=0.80)
    penalised = weighted_sum * (1.0 - combined_penalty)

    # Honeypot override — make this candidate invisible in top-100
    if honeypot_flag:
        penalised = min(penalised, 0.05)

    return _clamp(penalised)


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    """Clamp a float to [lo, hi]."""
    return max(lo, min(hi, value))


def _zero_breakdown() -> ScoreBreakdown:
    """Return a zero-valued ScoreBreakdown used as a safe fallback on error."""
    return ScoreBreakdown(
        skill_score=0.0,
        experience_score=0.0,
        education_score=0.0,
        behaviour_score=0.0,
        hiring_constraint_score=0.0,
        trust_score=0.0,
        final_score=0.0,
        consistency_penalty=0.0,
        honeypot_flag=False,
    )
