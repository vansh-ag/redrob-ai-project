"""
import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
test/test_candidate_loader.py – Module 1 verification tests.

Run with:
    uv run python test/test_candidate_loader.py

Tests
-----
1. Candidates load without errors.
2. Correct count of candidates.
3. Candidate ID format is valid (CAND_XXXXXXX).
4. Each candidate has required fields.
5. ID-based lookup returns correct candidate.
6. Lookup for non-existent ID returns None.
7. Cache: second call returns same object (no reload).
8. RedroBSignals are present and within bounds.
"""

import sys
import re
from pathlib import Path

# Make sure we can import app modules regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logging import setup_logging
setup_logging()

from loguru import logger
from app.services.candidate_loader import (
    get_candidates,
    get_candidate_by_id,
    get_candidate_count,
)
from app.models.candidate import Candidate

CANDIDATE_ID_RE = re.compile(r"^CAND_[0-9]{7}$")

_PASS = "[PASS]"
_FAIL = "[FAIL]"
_errors: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  {_PASS}  {name}")
    else:
        print(f"  {_FAIL}  {name}" + (f" | {detail}" if detail else ""))
        _errors.append(name)


def test_load() -> list[Candidate]:
    print("\n[1] Loading candidates ...")
    candidates = get_candidates()
    check("Load returns a non-empty list", len(candidates) > 0, f"got {len(candidates)}")
    print(f"     -> {len(candidates)} candidates loaded.")
    return candidates


def test_count(candidates: list[Candidate]) -> None:
    print("\n[2] Candidate count check ...")
    count = get_candidate_count()
    check("get_candidate_count() matches list length", count == len(candidates),
          f"count={count}, list len={len(candidates)}")


def test_id_format(candidates: list[Candidate]) -> None:
    print("\n[3] Candidate ID format check (sample: first 20) ...")
    sample = candidates[:20]
    bad = [c.candidate_id for c in sample if not CANDIDATE_ID_RE.match(c.candidate_id)]
    check("All sampled IDs match CAND_XXXXXXX", len(bad) == 0, f"bad IDs: {bad}")


def test_required_fields(candidates: list[Candidate]) -> None:
    print("\n[4] Required fields check (first 5 candidates) ...")
    for c in candidates[:5]:
        has_profile = c.profile is not None
        has_skills = isinstance(c.skills, list)
        has_career = len(c.career_history) > 0
        has_signals = c.redrob_signals is not None
        check(
            f"{c.candidate_id} – profile/skills/career/signals present",
            has_profile and has_skills and has_career and has_signals,
        )


def test_lookup(candidates: list[Candidate]) -> None:
    print("\n[5] ID-based lookup check ...")
    target = candidates[0]
    found = get_candidate_by_id(target.candidate_id)
    check(
        f"Lookup '{target.candidate_id}' returns correct candidate",
        found is not None and found.candidate_id == target.candidate_id,
    )


def test_missing_lookup() -> None:
    print("\n[6] Missing ID lookup returns None ...")
    result = get_candidate_by_id("CAND_9999999")
    check("Non-existent ID returns None", result is None)


def test_cache(candidates: list[Candidate]) -> None:
    print("\n[7] Cache check (second call returns same list object) ...")
    candidates2 = get_candidates()
    check("Second call returns same list object (no reload)", candidates is candidates2)


def test_signals(candidates: list[Candidate]) -> None:
    print("\n[8] RedrobSignals range check (first 10 candidates) ...")
    for c in candidates[:10]:
        sig = c.redrob_signals
        check(
            f"{c.candidate_id} – profile_completeness 0-100",
            0 <= sig.profile_completeness_score <= 100,
            f"got {sig.profile_completeness_score}",
        )
        check(
            f"{c.candidate_id} – recruiter_response_rate 0-1",
            0 <= sig.recruiter_response_rate <= 1,
            f"got {sig.recruiter_response_rate}",
        )
        check(
            f"{c.candidate_id} – notice_period_days 0-180",
            0 <= sig.notice_period_days <= 180,
            f"got {sig.notice_period_days}",
        )


def test_sample_print(candidates: list[Candidate]) -> None:
    print("\n[9] Sample candidate dump (first candidate) ...")
    c = candidates[0]
    print(f"""
     candidate_id          : {c.candidate_id}
     name                  : {c.profile.anonymized_name}
     headline              : {c.profile.headline}
     current_title         : {c.profile.current_title}
     current_company       : {c.profile.current_company}
     years_of_experience   : {c.profile.years_of_experience}
     location              : {c.profile.location}, {c.profile.country}
     skills                : {[s.name for s in c.skills[:5]]} ...
     notice_period_days    : {c.redrob_signals.notice_period_days}
     open_to_work          : {c.redrob_signals.open_to_work_flag}
     recruiter_response_rt : {c.redrob_signals.recruiter_response_rate}
     github_activity_score : {c.redrob_signals.github_activity_score}
    """)


if __name__ == "__main__":
    print("=" * 60)
    print(" Redrob AI – Module 1 Verification: Candidate Loader")
    print("=" * 60)

    try:
        candidates = test_load()
        test_count(candidates)
        test_id_format(candidates)
        test_required_fields(candidates)
        test_lookup(candidates)
        test_missing_lookup()
        test_cache(candidates)
        test_signals(candidates)
        test_sample_print(candidates)
    except Exception as exc:
        logger.exception("Test suite crashed: {}", exc)
        sys.exit(1)

    print("\n" + "=" * 60)
    if _errors:
        print(f" FAILED: {len(_errors)} test(s) failed:")
        for e in _errors:
            print(f"   - {e}")
        sys.exit(1)
    else:
        print(f" ALL TESTS PASSED")
    print("=" * 60)
