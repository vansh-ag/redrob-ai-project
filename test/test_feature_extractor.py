"""
test/test_feature_extractor.py – Module 3 verification tests.

Run with:
    uv run python test/test_feature_extractor.py

Tests
-----
1.  extract_features() returns a FeatureVector.
2.  All normalised fields are in [0, 1].
3.  candidate_id matches.
4.  Required skill match ratio is in [0, 1].
5.  Preferred skill match ratio is in [0, 1].
6.  experience_in_range_flag is 0 or 0.5 or 1.0.
7.  notice_period_score is in [0, 1].
8.  activity_recency_score is in [0, 1].
9.  services_only_flag is 0 or 1.
10. Batch extract_all() returns same count as input.
11. Honeypot: inflated experience → consistency_penalty > 0.
12. Honeypot flag test: all expert skills with 0 duration.
13. Strong ML candidate gets higher required_skill_match_ratio.
14. Non-ML role gets role_relevance_penalty > 0.
15. Skill match uses fuzzy matching (typo tolerance).
16. offer_acceptance_rate -1 → 0.5 neutral.
17. github_activity_score -1 → 0.0.
18. Full feature vector print for first candidate.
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
from app.models.feature_vector import FeatureVector
from app.models.candidate import Candidate, Skill, CareerEntry, Profile, RedrobSignals, SalaryRange

_PASS = "[PASS]"
_FAIL = "[FAIL]"
_errors: list[str] = []

NORMALISED_FIELDS = [
    "experience_in_range_flag",
    "services_only_flag",
    "required_skill_match_ratio",
    "preferred_skill_match_ratio",
    "avg_skill_proficiency",
    "avg_skill_endorsements",
    "skill_assessment_avg",
    "education_tier_score",
    "relevant_field_flag",
    "profile_completeness",
    "open_to_work",
    "recruiter_response_rate",
    "interview_completion_rate",
    "offer_acceptance_rate",
    "github_activity_score",
    "search_appearance_30d_norm",
    "saved_by_recruiters_30d_norm",
    "activity_recency_score",
    "notice_period_score",
    "location_match_score",
    "work_mode_match_score",
    "willing_to_relocate",
    "verified_email",
    "verified_phone",
    "linkedin_connected",
    "consistency_penalty",
    "role_relevance_penalty",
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
    return candidates, jd


def test_extract_single(candidates, jd) -> FeatureVector:
    print("\n[1] Single extract_features() ...")
    c = candidates[0]
    fv = extract_features(c, jd)
    check("Returns a FeatureVector", isinstance(fv, FeatureVector))
    return fv


def test_normalised_bounds(fv: FeatureVector) -> None:
    print("\n[2] Normalised field bounds [0, 1] ...")
    for field in NORMALISED_FIELDS:
        val = getattr(fv, field)
        check(
            f"  {field} in [0,1]",
            0.0 <= val <= 1.0,
            f"got {val}",
        )


def test_candidate_id(fv: FeatureVector, candidates) -> None:
    print("\n[3] candidate_id match ...")
    check(
        "fv.candidate_id matches source",
        fv.candidate_id == candidates[0].candidate_id,
        f"{fv.candidate_id} vs {candidates[0].candidate_id}",
    )


def test_skill_ratios(fv: FeatureVector) -> None:
    print("\n[4-5] Skill match ratios ...")
    check("required_skill_match_ratio in [0,1]", 0 <= fv.required_skill_match_ratio <= 1)
    check("preferred_skill_match_ratio in [0,1]", 0 <= fv.preferred_skill_match_ratio <= 1)
    print(f"     req_match={fv.required_skill_match_ratio:.3f} ({fv.required_skill_match_count} skills)")
    print(f"     pref_match={fv.preferred_skill_match_ratio:.3f} ({fv.preferred_skill_match_count} skills)")


def test_experience_flag(fv: FeatureVector) -> None:
    print("\n[6] experience_in_range_flag ...")
    check(
        "experience_in_range_flag in {0.0, 0.5, 1.0}",
        fv.experience_in_range_flag in {0.0, 0.5, 1.0},
        f"got {fv.experience_in_range_flag}",
    )


def test_notice_score(fv: FeatureVector) -> None:
    print("\n[7] notice_period_score ...")
    check("notice_period_score in [0,1]", 0 <= fv.notice_period_score <= 1)
    print(f"     notice_days={fv.notice_period_days} | score={fv.notice_period_score}")


def test_recency_score(fv: FeatureVector) -> None:
    print("\n[8] activity_recency_score ...")
    check("activity_recency_score in [0,1]", 0 <= fv.activity_recency_score <= 1)
    print(f"     days_inactive={fv.days_since_last_active:.0f} | recency={fv.activity_recency_score:.3f}")


def test_services_flag(candidates, jd) -> None:
    print("\n[9] services_only_flag ...")
    for c in candidates[:10]:
        fv = extract_features(c, jd)
        check(
            f"{c.candidate_id} services_only_flag in {{0,1}}",
            fv.services_only_flag in {0.0, 1.0},
        )


def test_batch_extract(candidates, jd) -> None:
    print("\n[10] Batch extract_all() ...")
    fvs = extract_all(candidates, jd)
    check("extract_all returns same count as input", len(fvs) == len(candidates),
          f"{len(fvs)} vs {len(candidates)}")
    check("All results are FeatureVectors", all(isinstance(f, FeatureVector) for f in fvs))


def test_consistency_penalty(jd) -> None:
    print("\n[11] Consistency penalty: inflated experience ...")
    # Build a candidate with 25 years claimed but only 2 years career history
    inflated = _make_test_candidate(
        years_exp=25.0,
        career_months=24,  # only 2 years
        title="Senior Engineer",
    )
    fv = extract_features(inflated, jd)
    check(
        "Inflated experience triggers consistency_penalty > 0",
        fv.consistency_penalty > 0,
        f"got {fv.consistency_penalty}",
    )
    print(f"     consistency_penalty={fv.consistency_penalty}")


def test_honeypot_flag(jd) -> None:
    print("\n[12] Honeypot: many expert skills with 0 duration ...")
    honeypot_cand = _make_test_candidate(
        years_exp=8.0,
        career_months=96,
        title="AI Engineer",
        expert_skills_count=6,  # 6 expert skills, all 0 months
    )
    fv = extract_features(honeypot_cand, jd)
    check("Honeypot flag raised", fv.honeypot_flag, f"honeypot={fv.honeypot_flag}")
    check(
        "Consistency penalty > 0 for honeypot",
        fv.consistency_penalty > 0,
        f"got {fv.consistency_penalty}",
    )


def test_ml_vs_nonml(candidates, jd) -> None:
    print("\n[13] ML vs Non-ML required skill match ratio ...")
    # Find candidates with ML-related titles vs non-ML titles
    ml_fvs = []
    non_ml_fvs = []
    ml_keywords = ["ml", "ai", "machine learning", "data scientist", "engineer"]
    for c in candidates:
        fv = extract_features(c, jd)
        title_lower = c.profile.current_title.lower()
        if any(kw in title_lower for kw in ml_keywords):
            ml_fvs.append(fv)
        else:
            non_ml_fvs.append(fv)

    if ml_fvs and non_ml_fvs:
        avg_ml = sum(f.required_skill_match_ratio for f in ml_fvs) / len(ml_fvs)
        avg_nonml = sum(f.required_skill_match_ratio for f in non_ml_fvs) / len(non_ml_fvs)
        print(f"     ML roles avg req_skill_ratio={avg_ml:.3f} (n={len(ml_fvs)})")
        print(f"     Non-ML roles avg req_skill_ratio={avg_nonml:.3f} (n={len(non_ml_fvs)})")
        check("ML roles score higher on skill match (or equal)", avg_ml >= avg_nonml - 0.05)
    else:
        print("     Skipped (insufficient sample)")


def test_role_penalty(jd) -> None:
    print("\n[14] Role relevance penalty for non-ML title ...")
    non_ml = _make_test_candidate(
        years_exp=5.0,
        career_months=60,
        title="Marketing Manager",
        skills=[Skill(name="Marketing", proficiency="expert", endorsements=10, duration_months=60)],
    )
    fv = extract_features(non_ml, jd)
    check(
        "Non-ML title with no ML skills gets role_relevance_penalty > 0",
        fv.role_relevance_penalty > 0,
        f"got {fv.role_relevance_penalty}",
    )
    print(f"     role_relevance_penalty={fv.role_relevance_penalty}")


def test_fuzzy_skill_match(jd) -> None:
    print("\n[15] Fuzzy skill matching (typo tolerance) ...")
    # PyTorch vs Pytorch, TensorFlow vs Tensor Flow
    candidate_with_typos = _make_test_candidate(
        years_exp=6.0,
        career_months=72,
        title="ML Engineer",
        skills=[
            Skill(name="Pytorch", proficiency="advanced", endorsements=20, duration_months=36),
            Skill(name="Tensor Flow", proficiency="advanced", endorsements=15, duration_months=24),
            Skill(name="Python", proficiency="expert", endorsements=50, duration_months=72),
        ],
    )
    fv = extract_features(candidate_with_typos, jd)
    check(
        "Fuzzy matching catches 'Pytorch' for 'PyTorch'",
        fv.preferred_skill_match_count > 0,
        f"got {fv.preferred_skill_match_count} matches",
    )
    print(f"     pref_skill_matches={fv.preferred_skill_match_count} | ratio={fv.preferred_skill_match_ratio:.3f}")


def test_offer_acceptance_neutral(jd) -> None:
    print("\n[16] offer_acceptance_rate -1 → 0.5 neutral ...")
    c = _make_test_candidate(years_exp=5.0, career_months=60, title="Engineer")
    # Default candidate has offer_acceptance_rate=-1
    fv = extract_features(c, jd)
    check(
        "offer_acceptance_rate -1 maps to 0.5",
        fv.offer_acceptance_rate == 0.5,
        f"got {fv.offer_acceptance_rate}",
    )


def test_github_negative(jd) -> None:
    print("\n[17] github_activity_score -1 → 0.0 ...")
    c = _make_test_candidate(years_exp=5.0, career_months=60, title="Engineer")
    # Default candidate has github=-1
    fv = extract_features(c, jd)
    check(
        "github_activity_score -1 maps to 0.0",
        fv.github_activity_score == 0.0,
        f"got {fv.github_activity_score}",
    )


def test_feature_print(candidates, jd) -> None:
    print("\n[18] Feature vector dump (first candidate) ...")
    fv = extract_features(candidates[0], jd)
    print(f"""
     candidate_id              : {fv.candidate_id}
     total_experience_years    : {fv.total_experience_years}
     experience_in_range       : {fv.experience_in_range_flag}
     product_company_yrs       : {fv.product_company_experience_years}
     services_only             : {fv.services_only_flag}
     required_skill_match      : {fv.required_skill_match_count} ({fv.required_skill_match_ratio:.3f})
     preferred_skill_match     : {fv.preferred_skill_match_count} ({fv.preferred_skill_match_ratio:.3f})
     avg_proficiency           : {fv.avg_skill_proficiency:.3f}
     education_tier            : {fv.education_tier_score}
     relevant_edu_field        : {fv.relevant_field_flag}
     profile_completeness      : {fv.profile_completeness:.3f}
     open_to_work              : {fv.open_to_work}
     recruiter_response_rate   : {fv.recruiter_response_rate:.3f}
     interview_completion_rate : {fv.interview_completion_rate:.3f}
     offer_acceptance_rate     : {fv.offer_acceptance_rate:.3f}
     github_activity_score     : {fv.github_activity_score:.3f}
     recency_score             : {fv.activity_recency_score:.3f}
     notice_days               : {fv.notice_period_days} ({fv.notice_period_score:.2f})
     location_match            : {fv.location_match_score:.3f}
     work_mode_match           : {fv.work_mode_match_score:.3f}
     verified_email            : {fv.verified_email}
     verified_phone            : {fv.verified_phone}
     linkedin_connected        : {fv.linkedin_connected}
     consistency_penalty       : {fv.consistency_penalty}
     role_relevance_penalty    : {fv.role_relevance_penalty}
     honeypot_flag             : {fv.honeypot_flag}
    """)


# ---------------------------------------------------------------------------
# Helper: build a minimal synthetic Candidate for unit tests
# ---------------------------------------------------------------------------

def _make_test_candidate(
    years_exp: float,
    career_months: int,
    title: str,
    skills: list[Skill] | None = None,
    expert_skills_count: int = 0,
) -> Candidate:
    """Build a minimal synthetic Candidate for isolated unit tests."""
    from app.models.candidate import (
        Candidate, Profile, CareerEntry, EducationEntry,
        RedrobSignals, SalaryRange
    )
    import json

    if skills is None:
        skills = []

    # Add requested expert skills with 0 duration (honeypot pattern)
    for i in range(expert_skills_count):
        skills.append(
            Skill(name=f"ExpertSkill{i}", proficiency="expert",
                  endorsements=5, duration_months=0)
        )

    return Candidate(
        candidate_id="CAND_TEST01",
        profile=Profile(
            anonymized_name="Test Candidate",
            headline=f"{title} | Test",
            summary="Test summary.",
            location="Pune",
            country="India",
            years_of_experience=years_exp,
            current_title=title,
            current_company="TestCo",
            current_company_size="201-500",
            current_industry="Software",
        ),
        career_history=[
            CareerEntry(
                company="TestCo",
                title=title,
                start_date="2020-01-01",
                end_date=None,
                duration_months=career_months,
                is_current=True,
                industry="Software",
                company_size="201-500",
                description="Worked on ML systems.",
            )
        ],
        education=[
            EducationEntry(
                institution="Test University",
                degree="B.Tech",
                field_of_study="Computer Science",
                start_year=2015,
                end_year=2019,
                tier="tier_2",
            )
        ],
        skills=skills,
        redrob_signals=RedrobSignals(
            profile_completeness_score=75.0,
            signup_date="2024-01-01",
            last_active_date="2026-05-01",
            open_to_work_flag=True,
            profile_views_received_30d=10,
            applications_submitted_30d=2,
            recruiter_response_rate=0.6,
            avg_response_time_hours=24.0,
            skill_assessment_scores={},
            connection_count=200,
            endorsements_received=30,
            notice_period_days=30,
            expected_salary_range_inr_lpa=SalaryRange(min=20.0, max=40.0),
            preferred_work_mode="hybrid",
            willing_to_relocate=True,
            github_activity_score=-1,
            search_appearance_30d=50,
            saved_by_recruiters_30d=5,
            interview_completion_rate=0.8,
            offer_acceptance_rate=-1,
            verified_email=True,
            verified_phone=True,
            linkedin_connected=False,
        ),
    )


if __name__ == "__main__":
    print("=" * 60)
    print(" Redrob AI - Module 3 Verification: Feature Extractor")
    print("=" * 60)

    try:
        candidates, jd = load_data()

        fv = test_extract_single(candidates, jd)
        test_normalised_bounds(fv)
        test_candidate_id(fv, candidates)
        test_skill_ratios(fv)
        test_experience_flag(fv)
        test_notice_score(fv)
        test_recency_score(fv)
        test_services_flag(candidates, jd)
        test_batch_extract(candidates, jd)
        test_consistency_penalty(jd)
        test_honeypot_flag(jd)
        test_ml_vs_nonml(candidates, jd)
        test_role_penalty(jd)
        test_fuzzy_skill_match(jd)
        test_offer_acceptance_neutral(jd)
        test_github_negative(jd)
        test_feature_print(candidates, jd)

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
