"""
api/routes.py – FastAPI route definitions.

All routes are pure controllers: they delegate all business logic to the
service layer and return serialised Pydantic response models.

Routes
------
GET  /                        Health check
POST /rank                    Run the full ranking pipeline
GET  /candidate/{candidate_id} Return a single candidate's detail
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from loguru import logger

from app.core.config import settings
from app.models.candidate import Candidate
from app.schemas.responses import (
    CandidateDetailResponse,
    HealthResponse,
    RankRequest,
    RankResponse,
    RankedCandidateResponse,
    ScoreBreakdownResponse,
)
from app.services.candidate_loader import (
    get_candidate_by_id,
    get_candidate_count,
    get_candidates,
)
from app.services.jd_parser import parse_job_description

router = APIRouter()


# ---------------------------------------------------------------------------
# GET /
# ---------------------------------------------------------------------------


@router.get(
    "/",
    response_model=HealthResponse,
    summary="Health check",
    tags=["system"],
)
def health_check() -> HealthResponse:
    """
    Returns API status and basic runtime metrics.

    Use this endpoint to verify the service is up and the candidate
    dataset has been loaded successfully.
    """
    loaded = get_candidate_count()
    logger.debug("Health check | candidates_loaded={}", loaded)
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        candidates_loaded=loaded,
    )


# ---------------------------------------------------------------------------
# POST /rank
# ---------------------------------------------------------------------------


@router.post(
    "/rank",
    response_model=RankResponse,
    summary="Rank candidates against the job description",
    tags=["ranking"],
)
def rank_candidates(request: RankRequest = RankRequest()) -> RankResponse:
    """
    Run the full candidate-ranking pipeline:

    1. Load candidates (from cache if already loaded).
    2. Parse the job description.
    3. Extract features for every candidate.
    4. Score each candidate across 6 independent dimensions.
    5. Rank by weighted final score (descending).
    6. Generate factual explanations.
    7. Return top-K results.

    Modules 3–7 are stubs at this stage and will be replaced in subsequent
    modules. Until then the endpoint returns a placeholder response.
    """
    logger.info("POST /rank | top_k={}", request.top_k)

    # Ensure candidates are loaded
    candidates = get_candidates()
    jd = parse_job_description()

    logger.info(
        "Ranking pipeline starting | candidates={} | jd_title={}",
        len(candidates),
        jd.title,
    )

    # ------------------------------------------------------------------
    # TODO (Module 3-7): Replace stubs with real pipeline stages.
    # For now return a minimal placeholder so the endpoint is callable.
    # ------------------------------------------------------------------
    placeholder_results: list[RankedCandidateResponse] = []
    for rank_pos, candidate in enumerate(candidates[: request.top_k], start=1):
        placeholder_results.append(
            RankedCandidateResponse(
                candidate_id=candidate.candidate_id,
                rank=rank_pos,
                score=round(1.0 - (rank_pos - 1) * 0.009, 4),
                reasoning="Ranking pipeline not yet fully implemented (Module 1 stub).",
                candidate_name=candidate.profile.anonymized_name,
                current_title=candidate.profile.current_title,
                years_of_experience=candidate.profile.years_of_experience,
                location=candidate.profile.location,
                country=candidate.profile.country,
                score_breakdown=ScoreBreakdownResponse(
                    skill_score=0.0,
                    experience_score=0.0,
                    education_score=0.0,
                    behaviour_score=0.0,
                    hiring_constraint_score=0.0,
                    trust_score=0.0,
                    final_score=round(1.0 - (rank_pos - 1) * 0.009, 4),
                    consistency_penalty=0.0,
                    honeypot_flag=False,
                ),
            )
        )

    logger.info("Ranking pipeline complete | returned={}", len(placeholder_results))

    return RankResponse(
        total_candidates_evaluated=len(candidates),
        top_k=request.top_k,
        candidates=placeholder_results,
    )


# ---------------------------------------------------------------------------
# GET /candidate/{candidate_id}
# ---------------------------------------------------------------------------


@router.get(
    "/candidate/{candidate_id}",
    response_model=CandidateDetailResponse,
    summary="Get a candidate's full detail",
    tags=["candidates"],
)
def get_candidate(candidate_id: str) -> CandidateDetailResponse:
    """
    Return the full profile data for a single candidate by their ID.

    Returns 404 if the candidate_id is not found in the loaded dataset.
    """
    logger.debug("GET /candidate/{}", candidate_id)

    candidate: Candidate | None = get_candidate_by_id(candidate_id)

    if candidate is None:
        logger.warning("Candidate not found: {}", candidate_id)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Candidate '{candidate_id}' not found in loaded dataset.",
        )

    return CandidateDetailResponse(
        candidate_id=candidate.candidate_id,
        name=candidate.profile.anonymized_name,
        headline=candidate.profile.headline,
        current_title=candidate.profile.current_title,
        current_company=candidate.profile.current_company,
        years_of_experience=candidate.profile.years_of_experience,
        location=candidate.profile.location,
        country=candidate.profile.country,
        skills=[s.name for s in candidate.skills],
        education=[
            {
                "institution": e.institution,
                "degree": e.degree,
                "field_of_study": e.field_of_study,
                "tier": e.tier,
            }
            for e in candidate.education
        ],
        redrob_signals=candidate.redrob_signals.model_dump(),
    )
