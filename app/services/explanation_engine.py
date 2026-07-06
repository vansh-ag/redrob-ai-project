"""
services/explanation_engine.py – Candidate Explanation Engine (Module 6).

Generates concise, factual, evidence-based explanations for every ranked
candidate.  The reasoning text is grounded entirely in candidate data and JD
requirements — no hallucination, no invented names or facts.

Design philosophy
-----------------
- Rule-based signal selection: identify the 2-3 strongest positive signals
  and 0-2 most important negative signals, then render them into natural
  language.
- Deterministic: given the same inputs, always produces the same output.
- No LLM / AI required — pure Python string construction.
- Each explanation is 2-4 sentences and ≤ 280 characters where possible.

Explanation structure
---------------------
Sentence 1: Role + experience context.
Sentence 2: Primary strengths (skills matched, availability, etc.).
Sentence 3 (optional): Concerns or caveats, if material.
"""

from __future__ import annotations

from app.models.candidate import Candidate
from app.models.feature_vector import FeatureVector
from app.models.job_description import JobDescription
from app.models.ranking_result import RankingResult, ScoreBreakdown
from app.services.feature_extractor import get_matched_skill_names

# ---------------------------------------------------------------------------
# Signal thresholds (calibrated to the JD & dataset)
# ---------------------------------------------------------------------------

_HIGH_RESPONSE_RATE = 0.70   # recruiter_response_rate ≥ this → "highly responsive"
_LOW_RESPONSE_RATE = 0.25    # recruiter_response_rate ≤ this → "low responsiveness"
_HIGH_GITHUB = 0.40          # github_activity_score ≥ this → mention GitHub
_HIGH_INTERVIEW_RATE = 0.75  # interview_completion_rate ≥ this → "completes interviews"
_STALE_DAYS = 90             # days_since_last_active ≥ this → "not recently active"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def explain_candidate(
    candidate: Candidate,
    fv: FeatureVector,
    bd: ScoreBreakdown,
    jd: JobDescription,
) -> str:
    """
    Generate a factual explanation string for a single ranked candidate.

    Parameters
    ----------
    candidate : Candidate
        Full candidate profile.
    fv : FeatureVector
        Feature vector produced by the feature extractor.
    bd : ScoreBreakdown
        Score breakdown produced by the scoring engine.
    jd : JobDescription
        Parsed job description (for required/preferred skill lists).

    Returns
    -------
    str
        A 2-4 sentence, data-grounded explanation string. Always non-empty.
    """
    parts: list[str] = []

    # --- Sentence 1: Context line -------------------------------------------
    parts.append(_context_sentence(candidate, fv, jd))

    # --- Sentence 2: Primary strengths --------------------------------------
    strengths = _collect_strengths(candidate, fv, bd, jd)
    if strengths:
        parts.append(_format_strengths(strengths))

    # --- Sentence 3: Concerns (only if material) ----------------------------
    concerns = _collect_concerns(candidate, fv, bd, jd)
    if concerns:
        parts.append(_format_concerns(concerns))

    return " ".join(parts)


def explain_all(
    results: list[RankingResult],
    candidates: list[Candidate],
    feature_vectors: list[FeatureVector],
    score_breakdowns: list[ScoreBreakdown],
    jd: JobDescription,
) -> list[RankingResult]:
    """
    Enrich a list of ``RankingResult`` objects with factual reasoning text.

    The function matches results to candidates by ``candidate_id`` using a
    lookup dictionary — so input order does not need to align.

    Parameters
    ----------
    results : list[RankingResult]
        Output of ``ranking_engine.rank()``.
    candidates : list[Candidate]
        Full candidate list.
    feature_vectors : list[FeatureVector]
        Feature vectors aligned with ``candidates``.
    score_breakdowns : list[ScoreBreakdown]
        Score breakdowns aligned with ``candidates``.
    jd : JobDescription
        Parsed job description.

    Returns
    -------
    list[RankingResult]
        Same list with the ``reasoning`` field updated for every entry.
    """
    # Build O(1) lookup dicts keyed by candidate_id
    fv_index: dict[str, FeatureVector] = {fv.candidate_id: fv for fv in feature_vectors}
    bd_index: dict[str, ScoreBreakdown] = {
        fv.candidate_id: bd for fv, bd in zip(feature_vectors, score_breakdowns)
    }
    cand_index: dict[str, Candidate] = {c.candidate_id: c for c in candidates}

    enriched: list[RankingResult] = []
    for result in results:
        cid = result.candidate_id
        candidate = cand_index.get(cid)
        fv = fv_index.get(cid)
        bd = bd_index.get(cid)

        if candidate is None or fv is None or bd is None:
            # Safety: keep placeholder if lookup fails
            enriched.append(result)
            continue

        reasoning = explain_candidate(candidate, fv, bd, jd)

        # Pydantic models are immutable by default — use model_copy
        enriched.append(result.model_copy(update={"reasoning": reasoning}))

    return enriched


# ---------------------------------------------------------------------------
# Sentence builders
# ---------------------------------------------------------------------------


def _context_sentence(
    candidate: Candidate,
    fv: FeatureVector,
    jd: JobDescription,
) -> str:
    """
    Build the opening context sentence describing the candidate's role and
    experience relative to the JD's requirements.

    Examples
    --------
    "Recommendation Systems Engineer with 6.0 years of relevant experience,
    within the preferred 5–9 year range."

    "Customer Support specialist with 1.1 years of experience, significantly
    below the required 5-year minimum."
    """
    title = candidate.profile.current_title
    yrs = candidate.profile.years_of_experience
    lo, hi = jd.experience_min_years, jd.experience_max_years

    if fv.experience_in_range_flag == 1.0:
        range_note = f"within the preferred {int(lo)}-{int(hi)} year range"
    elif fv.experience_in_range_flag == 0.5:
        if yrs < lo:
            range_note = f"slightly below the {int(lo)}-year preferred minimum"
        else:
            range_note = f"slightly above the {int(hi)}-year preferred maximum"
    else:
        if yrs < lo:
            range_note = f"below the required {int(lo)}-year minimum"
        else:
            range_note = f"above the preferred {int(hi)}-year ceiling"

    return f"{title} with {yrs:.1f} years of experience, {range_note}."


def _collect_strengths(
    candidate: Candidate,
    fv: FeatureVector,
    bd: ScoreBreakdown,
    jd: JobDescription,
) -> list[str]:
    """
    Identify and prioritise the candidate's strongest positive signals.

    Returns a list of short signal strings, ordered from most to least
    impactful.  Maximum 4 items to keep the explanation concise.
    """
    strengths: list[tuple[float, str]] = []  # (priority, text)

    # --- Skill match --------------------------------------------------------
    req_matched = get_matched_skill_names(candidate.skills, jd.required_skills, max_results=3)
    pref_matched = get_matched_skill_names(candidate.skills, jd.preferred_skills, max_results=3)

    if req_matched:
        skill_list = ", ".join(req_matched[:3])
        strengths.append((
            0.90,
            f"matched required skills: {skill_list}"
        ))
    elif pref_matched:
        skill_list = ", ".join(pref_matched[:3])
        strengths.append((
            0.60,
            f"matched preferred skills: {skill_list}"
        ))

    # --- Product company background ----------------------------------------
    if fv.product_company_experience_years >= 2.0 and fv.services_only_flag == 0.0:
        product_yrs = fv.product_company_experience_years
        strengths.append((
            0.75,
            f"{product_yrs:.0f} years at product/startup companies"
        ))

    # --- Notice period / availability --------------------------------------
    sig = candidate.redrob_signals
    if sig.notice_period_days <= 15:
        strengths.append((0.80, "immediately available (sub-15 day notice)"))
    elif sig.notice_period_days <= 30:
        strengths.append((0.70, f"available within {sig.notice_period_days} days"))

    # --- Recruiter engagement ----------------------------------------------
    rr = sig.recruiter_response_rate
    if rr >= _HIGH_RESPONSE_RATE:
        strengths.append((0.65, f"high recruiter responsiveness ({rr:.0%})"))

    # --- Interview completion rate -----------------------------------------
    icr = sig.interview_completion_rate
    if icr >= _HIGH_INTERVIEW_RATE:
        strengths.append((0.55, f"strong interview completion rate ({icr:.0%})"))

    # --- GitHub activity ---------------------------------------------------
    if fv.github_activity_score >= _HIGH_GITHUB:
        strengths.append((0.45, "active GitHub presence indicating technical engagement"))

    # --- Education prestige ------------------------------------------------
    if fv.education_tier_score >= 0.75:
        best_edu = _best_education_label(candidate)
        if best_edu:
            strengths.append((0.40, f"graduated from {best_edu}"))

    # --- Location match ----------------------------------------------------
    if fv.location_match_score >= 0.90:
        strengths.append((0.35, f"based in {candidate.profile.location} (preferred location)"))

    # --- Active job seeker -------------------------------------------------
    if sig.open_to_work_flag and fv.days_since_last_active <= 30:
        strengths.append((0.30, "actively seeking new roles"))

    # Sort by priority descending and return top 4
    strengths.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in strengths[:4]]


def _collect_concerns(
    candidate: Candidate,
    fv: FeatureVector,
    bd: ScoreBreakdown,
    jd: JobDescription,
) -> list[str]:
    """
    Identify the candidate's most material negative signals.

    Only surfaced when they are significant enough to influence the hiring
    decision.  Maximum 2 items.
    """
    concerns: list[tuple[float, str]] = []  # (severity, text)
    sig = candidate.redrob_signals

    # --- Honeypot / profile anomaly ----------------------------------------
    if bd.honeypot_flag:
        return ["profile anomalies detected — candidate excluded from consideration"]

    # --- Services-only background ------------------------------------------
    if fv.services_only_flag == 1.0:
        concerns.append((
            0.90,
            "entire career history is at services-company background "
            "(TCS/Infosys/Wipro-type) which the JD explicitly flags as a concern"
        ))

    # --- No required skill match -------------------------------------------
    if fv.required_skill_match_count == 0:
        concerns.append((0.85, "no direct match on required technical skills"))

    # --- Long notice period ------------------------------------------------
    if sig.notice_period_days > 90:
        concerns.append((
            0.70,
            f"notice period of {sig.notice_period_days} days significantly exceeds "
            f"the preferred {jd.preferred_notice_days}-day window"
        ))

    # --- Consistency issues ------------------------------------------------
    if fv.consistency_penalty >= 0.25:
        concerns.append((
            0.65,
            "experience timeline inconsistencies noted in career history"
        ))

    # --- Role mismatch -----------------------------------------------------
    if fv.role_relevance_penalty >= 0.35:
        concerns.append((
            0.60,
            f"current role ({candidate.profile.current_title}) is unrelated to "
            "the AI/ML requirements of this position"
        ))

    # --- Not actively looking ----------------------------------------------
    if not sig.open_to_work_flag:
        concerns.append((0.40, "not flagged as actively looking for new opportunities"))

    # --- Low recruiter responsiveness -------------------------------------
    if sig.recruiter_response_rate <= _LOW_RESPONSE_RATE:
        concerns.append((
            0.35,
            f"low historical recruiter response rate ({sig.recruiter_response_rate:.0%})"
        ))

    # --- Stale profile -----------------------------------------------------
    if fv.days_since_last_active >= _STALE_DAYS:
        concerns.append((
            0.30,
            f"profile not active in the last {int(fv.days_since_last_active)} days"
        ))

    # Sort by severity and return top 2
    concerns.sort(key=lambda x: x[0], reverse=True)
    return [text for _, text in concerns[:2]]


def _format_strengths(strengths: list[str]) -> str:
    """
    Render the strengths list into a readable sentence.

    Examples
    --------
    "Key strengths include matched required skills: Python, NLP; 7 years at
    product/startup companies; immediately available (sub-15 day notice)."
    """
    if not strengths:
        return ""
    if len(strengths) == 1:
        return f"Key strength: {strengths[0]}."
    body = "; ".join(strengths[:-1]) + f"; and {strengths[-1]}"
    return f"Key strengths include {body}."


def _format_concerns(concerns: list[str]) -> str:
    """
    Render the concerns list into a readable sentence.

    Examples
    --------
    "Notable concern: no direct match on required technical skills."
    """
    if not concerns:
        return ""
    if len(concerns) == 1:
        return f"Notable concern: {concerns[0]}."
    return f"Concerns: {concerns[0]}; additionally, {concerns[1]}."


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _best_education_label(candidate: Candidate) -> str:
    """Return a short institution label for the best-tier education entry."""
    from app.services.feature_extractor import _TIER_MAP

    best_tier_score = -1.0
    best_institution = ""
    for edu in candidate.education:
        score = _TIER_MAP.get(edu.tier, 0.0)
        if score > best_tier_score:
            best_tier_score = score
            best_institution = edu.institution

    return best_institution if best_tier_score >= 0.75 else ""
