"""
services/ranking_engine.py – Candidate Ranking Engine (Module 5).

Responsibilities
----------------
1. Accept scored candidates (Candidate + FeatureVector + ScoreBreakdown).
2. Sort by ``final_score`` descending.
3. Break ties deterministically by ``candidate_id`` ascending (per spec).
4. Assign integer ranks 1..top_k.
5. Return a list of ``RankingResult`` objects.

Also provides ``run_pipeline()`` — a single-call convenience function that
runs the entire M1–M5 pipeline (load → parse JD → extract → score → rank)
in one call.  The FastAPI route uses this in Module 8.

Tie-breaking rule (from submission_spec.docx §3)
-------------------------------------------------
"If two candidates have the same score, you must still assign unique ranks.
Break score ties deterministically using a secondary signal from your model,
or by candidate_id ascending."

We use candidate_id ascending as the deterministic tiebreak.
"""

from __future__ import annotations

import time
from typing import Optional

from loguru import logger

from app.core.config import settings
from app.models.candidate import Candidate
from app.models.feature_vector import FeatureVector
from app.models.ranking_result import RankingResult, ScoreBreakdown
from app.services.candidate_loader import get_candidates
from app.services.feature_extractor import extract_all
from app.services.jd_parser import parse_job_description
from app.services.scoring_engine import score_all

# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def rank(
    candidates: list[Candidate],
    feature_vectors: list[FeatureVector],
    score_breakdowns: list[ScoreBreakdown],
    top_k: int = 100,
) -> list[RankingResult]:
    """
    Sort candidates by score and return the top-K as ``RankingResult`` objects.

    Parameters
    ----------
    candidates:
        Full candidate list (from ``candidate_loader``).
    feature_vectors:
        Feature vectors aligned with ``candidates`` (same order, same count).
    score_breakdowns:
        Score breakdowns aligned with ``candidates``.
    top_k:
        Number of results to return (default 100, max 100 per submission spec).

    Returns
    -------
    list[RankingResult]
        Ranked results, rank 1 = best fit.  Each entry has a placeholder
        reasoning string that Module 6 (ExplanationEngine) will replace.
    """
    if not candidates:
        logger.warning("rank() called with empty candidate list – returning []")
        return []

    top_k = min(top_k, len(candidates))
    start = time.perf_counter()

    # ------------------------------------------------------------------
    # Sort: primary = final_score DESC, secondary = candidate_id ASC
    # This guarantees a deterministic ranking even for exact score ties.
    # ------------------------------------------------------------------
    triples = list(zip(candidates, feature_vectors, score_breakdowns))
    triples.sort(key=lambda t: (-t[2].final_score, t[0].candidate_id))

    # ------------------------------------------------------------------
    # Assign ranks and build RankingResult objects
    # ------------------------------------------------------------------
    results: list[RankingResult] = []
    for rank_pos, (candidate, fv, bd) in enumerate(triples[:top_k], start=1):
        result = RankingResult(
            candidate_id=candidate.candidate_id,
            rank=rank_pos,
            score=bd.final_score,
            # Explanation placeholder — replaced by explanation_engine later
            reasoning=_build_placeholder_reasoning(candidate, bd, fv),
            score_breakdown=bd,
            candidate_name=candidate.profile.anonymized_name,
            current_title=candidate.profile.current_title,
            years_of_experience=candidate.profile.years_of_experience,
            location=candidate.profile.location,
            country=candidate.profile.country,
        )
        results.append(result)

    elapsed = time.perf_counter() - start
    logger.info(
        "Ranking complete | total={} | top_k={} | best={} ({:.4f}) | elapsed={:.4f}s",
        len(candidates),
        top_k,
        results[0].candidate_id if results else "n/a",
        results[0].score if results else 0.0,
        elapsed,
    )

    return results


def run_pipeline(top_k: int = 100) -> list[RankingResult]:
    """
    Run the complete M1–M5 pipeline end-to-end and return ranked results.

    Execution order
    ---------------
    1. Load candidates from cache (``candidate_loader``).
    2. Parse job description (``jd_parser``, cached via ``lru_cache``).
    3. Extract features for every candidate (``feature_extractor``).
    4. Score each candidate (``scoring_engine``).
    5. Sort and return top-K (``ranking_engine.rank``).

    Note: Module 6 (ExplanationEngine) is called separately by the API
    route to fill in the ``reasoning`` field before returning to the client.

    Parameters
    ----------
    top_k:
        Number of ranked results to return (1–100).

    Returns
    -------
    list[RankingResult]
        Top-K ranked candidates with placeholder reasoning.
    """
    pipeline_start = time.perf_counter()

    # Step 1 – Load candidates
    candidates = get_candidates()
    logger.info("Pipeline step 1/4 | candidates loaded: {}", len(candidates))

    # Step 2 – Parse JD
    jd = parse_job_description()
    logger.info("Pipeline step 2/4 | JD parsed: {}", jd.title)

    # Step 3 – Feature extraction
    feature_vectors = extract_all(candidates, jd)
    logger.info("Pipeline step 3/4 | features extracted: {}", len(feature_vectors))

    # Step 4 – Scoring
    score_breakdowns = score_all(feature_vectors, jd)
    logger.info("Pipeline step 4/4 | candidates scored: {}", len(score_breakdowns))

    # Step 5 – Rank
    results = rank(candidates, feature_vectors, score_breakdowns, top_k=top_k)

    total_elapsed = time.perf_counter() - pipeline_start
    logger.info(
        "Pipeline complete | top_k={} | total_elapsed={:.3f}s",
        len(results),
        total_elapsed,
    )

    return results


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _build_placeholder_reasoning(
    candidate: Candidate,
    bd: ScoreBreakdown,
    fv: FeatureVector,
) -> str:
    """
    Build a brief factual summary string used as the reasoning placeholder.

    This is a deterministic, data-grounded string that describes the
    candidate's scores in plain language.  Module 6 will replace this with
    a richer, sentence-level explanation.

    The string is intentionally non-empty and factual so that if Module 6
    is skipped, the submission CSV still has meaningful reasoning content.
    """
    parts: list[str] = []

    # Experience context
    yrs = candidate.profile.years_of_experience
    parts.append(
        f"{candidate.profile.current_title} with {yrs:.1f} yrs experience"
    )

    # Skill match signal
    req_count = fv.required_skill_match_count
    if req_count > 0:
        parts.append(f"{req_count} required skill(s) matched")
    else:
        parts.append("limited required skill overlap")

    # Availability signals
    sig = candidate.redrob_signals
    if sig.notice_period_days <= 30:
        parts.append(f"notice period {sig.notice_period_days}d (preferred)")
    elif sig.notice_period_days > 90:
        parts.append(f"notice period {sig.notice_period_days}d (long)")

    if not sig.open_to_work_flag:
        parts.append("not actively looking")

    # Behavioural quality
    rr = sig.recruiter_response_rate
    if rr >= 0.7:
        parts.append(f"high recruiter responsiveness ({rr:.0%})")
    elif rr <= 0.2:
        parts.append(f"low recruiter responsiveness ({rr:.0%})")

    # Penalty / flag notes
    if bd.honeypot_flag:
        parts.append("profile anomalies detected")
    elif fv.consistency_penalty > 0.2:
        parts.append("consistency concerns noted")

    return "; ".join(parts) + "."


def get_score_stats(results: list[RankingResult]) -> dict[str, float]:
    """
    Compute basic statistics over the final scores of a ranked list.

    Useful for logging and health-check responses.

    Parameters
    ----------
    results:
        Output of ``rank()`` or ``run_pipeline()``.

    Returns
    -------
    dict with keys: count, min, max, mean, std
    """
    if not results:
        return {"count": 0, "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0}

    scores = [r.score for r in results]
    n = len(scores)
    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / n

    return {
        "count": n,
        "min": round(min(scores), 4),
        "max": round(max(scores), 4),
        "mean": round(mean, 4),
        "std": round(variance ** 0.5, 4),
    }
