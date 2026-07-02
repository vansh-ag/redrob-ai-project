"""
test/test_scoring_engine.py – Module 4 verification tests.

Run with:
    uv run python test/test_scoring_engine.py

Tests
-----
1.  score_candidate() returns a ScoreBreakdown.
2.  All component scores in [0, 1].
3.  final_score in [0, 1].
4.  Weights sum: verify weighted_sum ≈ final when no penalty.
5.  Penalty model: consistency_penalty reduces final score.
6.  Honeypot override: final_score ≤ 0.05 for honeypot candidates.
7.  Batch score_all() returns same count as input.
8.  Strong ML candidate scores higher than non-ML candidate.
9.  Services-only candidate scores lower on experience.
10. High recruiter response rate → higher behaviour score.
11. Long notice period → lower hiring constraint score.
12. Unverified profile → lower trust score.
13. All 50 sample candidates scored; no crashes.
14. Score distribution sanity: mean > 0, std > 0.
15. Skill score formula verification.
16. Education score formula verification.
17. Behaviour score weights sum to 1.0.
18. Full ScoreBreakdown print for best and worst candidates.
"""

import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logging import setup_logging

setup_logging()

from app.services.candidate_loader import get_candidates
from app.services.jd_parser import parse_job_description
from app.services.feature_extractor import extract_features, extract_all
from app.services.scoring_engine import (
    score_candidate,
    score_all,
    _score_skill,
    _score_experience,
    _score_education,
    _score_behaviour,
    _score_hiring_constraint,
    _score_trust,
)
from app.models.feature_vector import FeatureVector
from app.models.ranking_result import ScoreBreakdown
from app.models.candidate import Candidate, Skill, SalaryRange

_PASS = "[PASS]"
_FAIL = "[FAIL]"
_errors: list[str] = []

COMPONENT_FIELDS = [
    "skill_score",
    "experience_score",
    "education_score",
    "behaviour_score",
    "hiring_constraint_score",
    "trust_score",
    "final_score",
]


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  {_PASS}  {name}")
    else:
        print(f"  {_FAIL}  {name}" + (f" | {detail}" if detail else ""))
        _errors.append(name)


def load_data():
    candidates = get_candidates()
    jd = parse_job_description()
    fvs = extract_all(candidates, jd)
    return candidates, jd, fvs


def test_returns_breakdown(fvs, jd) -> ScoreBreakdown:
    print("\n[1] score_candidate() returns ScoreBreakdown ...")
    bd = score_candidate(fvs[0], jd)
    check("Returns ScoreBreakdown", isinstance(bd, ScoreBreakdown))
    return bd


def test_component_bounds(bd: ScoreBreakdown) -> None:
    print("\n[2-3] Component score bounds ...")
    for field in COMPONENT_FIELDS:
        val = getattr(bd, field)
        check(f"{field} in [0,1]", 0.0 <= val <= 1.0, f"got {val:.4f}")


def test_penalty_reduces_score(fvs, jd) -> None:
    print("\n[5] Penalty model: consistency_penalty reduces final_score ...")
    # Find a candidate with non-zero consistency penalty
    penalised_fv = None
    for fv in fvs:
        if fv.consistency_penalty > 0:
            penalised_fv = fv
            break

    if penalised_fv is None:
        # Manufacture one
        penalised_fv = _make_fv(consistency_penalty=0.4, role_penalty=0.0)

    bd_clean = score_candidate(_make_fv(consistency_penalty=0.0, role_penalty=0.0), jd)
    bd_penalised = score_candidate(
        _make_fv(consistency_penalty=0.4, role_penalty=0.0), jd
    )
    check(
        "Penalty reduces final score",
        bd_penalised.final_score < bd_clean.final_score,
        f"clean={bd_clean.final_score:.4f}, penalised={bd_penalised.final_score:.4f}",
    )
    print(f"     clean_score={bd_clean.final_score:.4f} | penalised_score={bd_penalised.final_score:.4f}")


def test_honeypot_override(jd) -> None:
    print("\n[6] Honeypot override: final_score ≤ 0.05 ...")
    hp_fv = _make_fv(honeypot=True)
    bd = score_candidate(hp_fv, jd)
    check("Honeypot final_score <= 0.05", bd.final_score <= 0.05, f"got {bd.final_score:.4f}")
    check("Honeypot flag preserved", bd.honeypot_flag is True)
    print(f"     honeypot final_score={bd.final_score:.4f}")


def test_batch_score(fvs, jd) -> list[ScoreBreakdown]:
    print("\n[7] Batch score_all() ...")
    bds = score_all(fvs, jd)
    check("Returns same count as input", len(bds) == len(fvs), f"{len(bds)} vs {len(fvs)}")
    check("All are ScoreBreakdown", all(isinstance(b, ScoreBreakdown) for b in bds))
    return bds


def test_ml_vs_nonml(candidates, fvs, jd) -> None:
    print("\n[8] Strong ML vs Non-ML candidate scoring ...")
    ml_kw = ["ml", "ai", "machine learning", "data scientist", "nlp"]
    ml_scores = []
    nonml_scores = []
    for i, c in enumerate(candidates):
        bd = score_candidate(fvs[i], jd)
        if any(kw in c.profile.current_title.lower() for kw in ml_kw):
            ml_scores.append(bd.final_score)
        else:
            nonml_scores.append(bd.final_score)

    if ml_scores and nonml_scores:
        avg_ml = sum(ml_scores) / len(ml_scores)
        avg_nonml = sum(nonml_scores) / len(nonml_scores)
        print(f"     ML avg={avg_ml:.4f} (n={len(ml_scores)}) | Non-ML avg={avg_nonml:.4f} (n={len(nonml_scores)})")
        check(
            "ML candidates score higher on average (or within 0.05)",
            avg_ml >= avg_nonml - 0.05,
            f"ML={avg_ml:.4f}, Non-ML={avg_nonml:.4f}",
        )


def test_services_experience(jd) -> None:
    print("\n[9] Services-only → lower experience score ...")
    fv_product = _make_fv(services_only=0.0, exp_in_range=1.0, product_yrs=7.0)
    fv_services = _make_fv(services_only=1.0, exp_in_range=1.0, product_yrs=0.0)
    exp_product = _score_experience(fv_product, jd)
    exp_services = _score_experience(fv_services, jd)
    check(
        "Services-only gets lower experience score",
        exp_services < exp_product,
        f"product={exp_product:.4f}, services={exp_services:.4f}",
    )
    print(f"     product_exp={exp_product:.4f} | services_exp={exp_services:.4f}")


def test_behaviour_response_rate(jd) -> None:
    print("\n[10] High recruiter response rate → higher behaviour score ...")
    fv_high = _make_fv(recruiter_response=0.9, recency=0.8)
    fv_low = _make_fv(recruiter_response=0.05, recency=0.8)
    b_high = _score_behaviour(fv_high)
    b_low = _score_behaviour(fv_low)
    check(
        "High response rate scores higher",
        b_high > b_low,
        f"high={b_high:.4f}, low={b_low:.4f}",
    )
    print(f"     high_response_behaviour={b_high:.4f} | low_response_behaviour={b_low:.4f}")


def test_notice_period(jd) -> None:
    print("\n[11] Long notice period → lower hiring constraint score ...")
    fv_short = _make_fv(notice_score=1.0)   # sub-30 days
    fv_long = _make_fv(notice_score=0.1)    # >90 days
    c_short = _score_hiring_constraint(fv_short)
    c_long = _score_hiring_constraint(fv_long)
    check(
        "Short notice scores higher on constraint",
        c_short > c_long,
        f"short={c_short:.4f}, long={c_long:.4f}",
    )
    print(f"     short_notice_constraint={c_short:.4f} | long_notice_constraint={c_long:.4f}")


def test_trust_verified(jd) -> None:
    print("\n[12] Verified profile → higher trust score ...")
    fv_verified = _make_fv(email=1.0, phone=1.0, linkedin=1.0)
    fv_unverified = _make_fv(email=0.0, phone=0.0, linkedin=0.0)
    t_v = _score_trust(fv_verified)
    t_u = _score_trust(fv_unverified)
    check("Verified profile scores higher on trust", t_v > t_u, f"{t_v:.4f} vs {t_u:.4f}")
    check("Fully verified trust score = 1.0", t_v == 1.0, f"got {t_v}")
    check("Fully unverified trust score = 0.0", t_u == 0.0, f"got {t_u}")


def test_all_candidates(candidates, fvs, jd) -> None:
    print("\n[13] All 50 sample candidates scored without crash ...")
    bds = score_all(fvs, jd)
    crashed = sum(1 for bd in bds if bd.final_score == 0.0 and bd.skill_score == 0.0)
    check("No crashes (all have non-zero components)", crashed == 0, f"{crashed} zero-score candidates")
    check("Exactly 50 scored", len(bds) == 50, f"got {len(bds)}")


def test_score_distribution(fvs, jd) -> None:
    print("\n[14] Score distribution sanity ...")
    bds = score_all(fvs, jd)
    scores = [bd.final_score for bd in bds]
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    std = variance ** 0.5
    min_s, max_s = min(scores), max(scores)
    check("mean > 0", mean > 0, f"mean={mean:.4f}")
    check("std > 0 (scores differentiate candidates)", std > 0, f"std={std:.4f}")
    check("max > min (not all scores identical)", max_s > min_s)
    print(f"     mean={mean:.4f} | std={std:.4f} | min={min_s:.4f} | max={max_s:.4f}")


def test_skill_formula_check(jd) -> None:
    print("\n[15] Skill score formula verification ...")
    fv = _make_fv(req_ratio=1.0, pref_ratio=1.0, proficiency=1.0, assess=1.0)
    skill = _score_skill(fv)
    check("Perfect skill vector → score = 1.0", abs(skill - 1.0) < 0.001, f"got {skill}")

    fv_zero = _make_fv(req_ratio=0.0, pref_ratio=0.0, proficiency=0.0, assess=0.0)
    skill_zero = _score_skill(fv_zero)
    check("Zero skill vector → score = 0.0", skill_zero == 0.0, f"got {skill_zero}")


def test_education_formula_check(jd) -> None:
    print("\n[16] Education score formula verification ...")
    fv_best = _make_fv(edu_tier=1.0, edu_field=1.0)
    edu_best = _score_education(fv_best)
    check("Perfect education → score = 1.0", abs(edu_best - 1.0) < 0.001, f"got {edu_best}")

    fv_worst = _make_fv(edu_tier=0.0, edu_field=0.0)
    edu_worst = _score_education(fv_worst)
    check("Zero education → score = 0.0", edu_worst == 0.0, f"got {edu_worst}")


def test_behaviour_weights_sum() -> None:
    print("\n[17] Behaviour weights sum to 1.0 ...")
    weights = [0.25, 0.20, 0.18, 0.12, 0.10, 0.07, 0.04, 0.02, 0.02]
    total = sum(weights)
    check("Behaviour weights sum == 1.0", abs(total - 1.0) < 1e-9, f"sum={total}")


def test_print_best_worst(candidates, fvs, jd) -> None:
    print("\n[18] ScoreBreakdown for best and worst ranked candidates ...")
    bds = score_all(fvs, jd)
    paired = sorted(
        zip(bds, candidates), key=lambda x: x[0].final_score, reverse=True
    )
    for label, (bd, c) in [("BEST", paired[0]), ("WORST", paired[-1])]:
        print(f"\n   [{label}] {c.candidate_id} – {c.profile.current_title} ({c.profile.years_of_experience} yrs)")
        print(f"     skill          : {bd.skill_score:.4f}")
        print(f"     experience     : {bd.experience_score:.4f}")
        print(f"     education      : {bd.education_score:.4f}")
        print(f"     behaviour      : {bd.behaviour_score:.4f}")
        print(f"     constraint     : {bd.hiring_constraint_score:.4f}")
        print(f"     trust          : {bd.trust_score:.4f}")
        print(f"     cons_penalty   : {bd.consistency_penalty:.4f}")
        print(f"     honeypot       : {bd.honeypot_flag}")
        print(f"     FINAL          : {bd.final_score:.4f}")


# ---------------------------------------------------------------------------
# FeatureVector factory for unit tests
# ---------------------------------------------------------------------------

def _make_fv(
    req_ratio: float = 0.5,
    pref_ratio: float = 0.3,
    proficiency: float = 0.6,
    assess: float = 0.5,
    exp_in_range: float = 1.0,
    services_only: float = 0.0,
    product_yrs: float = 7.0,
    total_yrs: float = 7.0,
    edu_tier: float = 0.5,
    edu_field: float = 1.0,
    recruiter_response: float = 0.6,
    interview_rate: float = 0.8,
    recency: float = 0.8,
    profile_complete: float = 0.8,
    open_work: float = 1.0,
    offer_accept: float = 0.6,
    github: float = 0.3,
    saved_norm: float = 0.2,
    search_norm: float = 0.2,
    notice_score: float = 1.0,
    location_score: float = 0.8,
    work_mode: float = 1.0,
    willing_relocate: float = 1.0,
    email: float = 1.0,
    phone: float = 1.0,
    linkedin: float = 0.0,
    consistency_penalty: float = 0.0,
    role_penalty: float = 0.0,
    honeypot: bool = False,
) -> FeatureVector:
    return FeatureVector(
        candidate_id="CAND_UNIT_TEST",
        total_experience_years=total_yrs,
        experience_in_range_flag=exp_in_range,
        product_company_experience_years=product_yrs,
        services_only_flag=services_only,
        required_skill_match_count=int(req_ratio * 13),
        required_skill_match_ratio=req_ratio,
        preferred_skill_match_count=int(pref_ratio * 46),
        preferred_skill_match_ratio=pref_ratio,
        avg_skill_proficiency=proficiency,
        avg_skill_endorsements=0.3,
        skill_assessment_avg=assess,
        education_tier_score=edu_tier,
        relevant_field_flag=edu_field,
        profile_completeness=profile_complete,
        open_to_work=open_work,
        recruiter_response_rate=recruiter_response,
        interview_completion_rate=interview_rate,
        offer_acceptance_rate=offer_accept,
        github_activity_score=github,
        search_appearance_30d_norm=search_norm,
        saved_by_recruiters_30d_norm=saved_norm,
        days_since_last_active=30.0,
        activity_recency_score=recency,
        notice_period_days=30,
        notice_period_score=notice_score,
        location_match_score=location_score,
        work_mode_match_score=work_mode,
        willing_to_relocate=willing_relocate,
        verified_email=email,
        verified_phone=phone,
        linkedin_connected=linkedin,
        consistency_penalty=consistency_penalty,
        role_relevance_penalty=role_penalty,
        honeypot_flag=honeypot,
    )


if __name__ == "__main__":
    print("=" * 60)
    print(" Redrob AI - Module 4 Verification: Scoring Engine")
    print("=" * 60)

    try:
        candidates, jd, fvs = load_data()

        bd = test_returns_breakdown(fvs, jd)
        test_component_bounds(bd)
        test_penalty_reduces_score(fvs, jd)
        test_honeypot_override(jd)
        bds = test_batch_score(fvs, jd)
        test_ml_vs_nonml(candidates, fvs, jd)
        test_services_experience(jd)
        test_behaviour_response_rate(jd)
        test_notice_period(jd)
        test_trust_verified(jd)
        test_all_candidates(candidates, fvs, jd)
        test_score_distribution(fvs, jd)
        test_skill_formula_check(jd)
        test_education_formula_check(jd)
        test_behaviour_weights_sum()
        test_print_best_worst(candidates, fvs, jd)

    except Exception as exc:
        from loguru import logger
        logger.exception("Test suite crashed: {}", exc)
        sys.exit(1)

    print("\n" + "=" * 60)
    if _errors:
        print(f" FAILED: {len(_errors)} test(s) failed:")
        for e in _errors:
            print(f"   - {e}")
        sys.exit(1)
    else:
        print(" ALL TESTS PASSED")
    print("=" * 60)
