"""
test/test_jd_parser.py – Module 2 verification tests.

Run with:
    uv run python test/test_jd_parser.py

Tests
-----
1.  Parser runs without error.
2.  Title is non-empty and contains "AI Engineer" or similar.
3.  Company contains "Redrob".
4.  Experience range: min < max, both > 0.
5.  Experience range is in the expected band (4–10 yrs).
6.  Preferred locations list is non-empty.
7.  India / Pune / Noida appear in locations.
8.  Work mode is a valid enum value.
9.  preferred_notice_days is positive integer.
10. max_notice_days > preferred_notice_days.
11. required_skills list is non-empty.
12. Python is in required_skills.
13. preferred_skills list is non-empty.
14. Key ML skills appear in preferred_skills.
15. disqualifying_companies contains TCS, Infosys, Wipro.
16. non_ml_titles list is non-empty.
17. lru_cache: second call returns same object (no re-parse).
18. open_to_relocation is True.
19. Full JD summary print.
"""

import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logging import setup_logging

setup_logging()

from app.services.jd_parser import parse_job_description, parse_job_description as _parse
from app.models.job_description import JobDescription

_PASS = "[PASS]"
_FAIL = "[FAIL]"
_errors: list[str] = []

VALID_WORK_MODES = {"remote", "hybrid", "onsite", "flexible"}


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"  {_PASS}  {name}")
    else:
        print(f"  {_FAIL}  {name}" + (f" | {detail}" if detail else ""))
        _errors.append(name)


def test_parse() -> JobDescription:
    print("\n[1] Parsing job description ...")
    jd = parse_job_description()
    check("Parser returns a JobDescription", isinstance(jd, JobDescription))
    return jd


def test_title(jd: JobDescription) -> None:
    print("\n[2] Title check ...")
    check("Title is non-empty", bool(jd.title.strip()))
    check(
        "Title references AI / Engineer",
        any(kw in jd.title.lower() for kw in ["ai", "engineer", "ml", "machine"]),
        f"got: {jd.title!r}",
    )
    print(f"     title = {jd.title!r}")


def test_company(jd: JobDescription) -> None:
    print("\n[3] Company check ...")
    check("Company is non-empty", bool(jd.company.strip()))
    check(
        "Company contains 'Redrob'",
        "redrob" in jd.company.lower(),
        f"got: {jd.company!r}",
    )
    print(f"     company = {jd.company!r}")


def test_experience(jd: JobDescription) -> None:
    print("\n[4-5] Experience range check ...")
    check("exp_min > 0", jd.experience_min_years > 0, f"got {jd.experience_min_years}")
    check("exp_max > exp_min", jd.experience_max_years > jd.experience_min_years)
    check("exp_min in range 3-7", 3 <= jd.experience_min_years <= 7, f"got {jd.experience_min_years}")
    check("exp_max in range 7-12", 7 <= jd.experience_max_years <= 12, f"got {jd.experience_max_years}")
    print(f"     experience = {jd.experience_min_years}-{jd.experience_max_years} years")


def test_locations(jd: JobDescription) -> None:
    print("\n[6-7] Location check ...")
    check("locations list is non-empty", len(jd.preferred_locations) > 0)
    locs_lower = [l.lower() for l in jd.preferred_locations]
    check(
        "India / Pune / Noida in locations",
        any(loc in locs_lower for loc in ["india", "pune", "noida"]),
        f"got: {jd.preferred_locations}",
    )
    print(f"     locations = {jd.preferred_locations}")


def test_work_mode(jd: JobDescription) -> None:
    print("\n[8] Work mode check ...")
    check(
        "work_mode is valid enum",
        jd.preferred_work_mode in VALID_WORK_MODES,
        f"got: {jd.preferred_work_mode!r}",
    )
    print(f"     work_mode = {jd.preferred_work_mode!r}")


def test_notice(jd: JobDescription) -> None:
    print("\n[9-10] Notice period check ...")
    check("preferred_notice_days > 0", jd.preferred_notice_days > 0)
    check(
        "max_notice_days > preferred_notice_days",
        jd.max_notice_days > jd.preferred_notice_days,
        f"max={jd.max_notice_days}, preferred={jd.preferred_notice_days}",
    )
    print(f"     preferred_notice={jd.preferred_notice_days}d | max_notice={jd.max_notice_days}d")


def test_required_skills(jd: JobDescription) -> None:
    print("\n[11-12] Required skills check ...")
    check("required_skills is non-empty", len(jd.required_skills) > 0)
    python_present = any("python" in s.lower() for s in jd.required_skills)
    check("Python is in required_skills", python_present, f"got: {jd.required_skills}")
    print(f"     required_skills ({len(jd.required_skills)}): {jd.required_skills[:5]} ...")


def test_preferred_skills(jd: JobDescription) -> None:
    print("\n[13-14] Preferred skills check ...")
    check("preferred_skills is non-empty", len(jd.preferred_skills) > 0)
    lower_pref = [s.lower() for s in jd.preferred_skills]
    key_ml_skills = ["lora", "faiss", "pytorch", "llm", "fine-tuning"]
    for skill in key_ml_skills:
        check(
            f"'{skill}' in preferred_skills",
            any(skill in s for s in lower_pref),
        )
    print(f"     preferred_skills ({len(jd.preferred_skills)}): {jd.preferred_skills[:5]} ...")


def test_disqualifying_companies(jd: JobDescription) -> None:
    print("\n[15] Disqualifying companies check ...")
    check("disqualifying_companies is non-empty", len(jd.disqualifying_companies) > 0)
    dq_lower = [c.lower() for c in jd.disqualifying_companies]
    for expected in ["tcs", "infosys", "wipro"]:
        check(f"'{expected}' in disqualifying_companies", expected in dq_lower)
    print(f"     disqualifying = {jd.disqualifying_companies}")


def test_non_ml_titles(jd: JobDescription) -> None:
    print("\n[16] Non-ML titles check ...")
    check("non_ml_titles is non-empty", len(jd.non_ml_titles) > 0)
    print(f"     non_ml_titles ({len(jd.non_ml_titles)}): {jd.non_ml_titles[:4]} ...")


def test_cache(jd: JobDescription) -> None:
    print("\n[17] lru_cache check (second call returns same object) ...")
    jd2 = parse_job_description()
    check("Same object returned (lru_cache hit)", jd is jd2)


def test_relocation(jd: JobDescription) -> None:
    print("\n[18] Relocation check ...")
    check("open_to_relocation is True", jd.open_to_relocation is True)


def test_summary(jd: JobDescription) -> None:
    print("\n[19] Full JD summary ...")
    print(f"""
     title                  : {jd.title}
     company                : {jd.company}
     experience             : {jd.experience_min_years}-{jd.experience_max_years} years
     preferred_locations    : {jd.preferred_locations}
     work_mode              : {jd.preferred_work_mode}
     open_to_relocation     : {jd.open_to_relocation}
     preferred_notice_days  : {jd.preferred_notice_days}
     max_notice_days        : {jd.max_notice_days}
     required_skills        : {jd.required_skills}
     preferred_skills_count : {len(jd.preferred_skills)}
     disqualifying_cos      : {jd.disqualifying_companies}
     non_ml_titles_count    : {len(jd.non_ml_titles)}
     preferred_edu_fields   : {jd.preferred_education_fields}
    """)


if __name__ == "__main__":
    print("=" * 60)
    print(" Redrob AI - Module 2 Verification: JD Parser")
    print("=" * 60)

    try:
        jd = test_parse()
        test_title(jd)
        test_company(jd)
        test_experience(jd)
        test_locations(jd)
        test_work_mode(jd)
        test_notice(jd)
        test_required_skills(jd)
        test_preferred_skills(jd)
        test_disqualifying_companies(jd)
        test_non_ml_titles(jd)
        test_cache(jd)
        test_relocation(jd)
        test_summary(jd)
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
