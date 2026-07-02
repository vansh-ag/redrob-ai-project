"""
services/candidate_loader.py – Load and cache candidate data.

Responsibilities
----------------
- Read ``sample_candidates.json`` (default) or ``candidates.jsonl`` (full).
- Validate each record against the ``Candidate`` Pydantic model.
- Cache the result in module-level memory so the list is built only once.
- Provide a lookup dict for O(1) access by candidate_id.

Design decisions
----------------
- We use a module-level singleton (``_CACHE``) rather than a class so that
  import-time state is minimal and the cache is populated lazily on the first
  call to ``get_candidates()``.
- Validation errors are logged and skipped rather than crashing the server
  (bad records shouldn't bring down the whole API).
- For the JSONL path we stream line-by-line to keep memory usage low even
  for the 100 K candidate dataset.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

from loguru import logger

from app.core.config import settings
from app.models.candidate import Candidate

# ---------------------------------------------------------------------------
# Module-level cache
# ---------------------------------------------------------------------------

_candidates: Optional[list[Candidate]] = None
_candidate_index: dict[str, Candidate] = {}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def get_candidates(force_reload: bool = False) -> list[Candidate]:
    """
    Return the full list of loaded candidates.

    On first call (or when ``force_reload=True``) the data file is read and
    validated.  Subsequent calls return the cached list instantly.

    Parameters
    ----------
    force_reload:
        If True, drop the cache and re-read the data file.

    Returns
    -------
    list[Candidate]
        All successfully validated candidate records.
    """
    global _candidates, _candidate_index

    if _candidates is not None and not force_reload:
        return _candidates

    path = settings.candidates_path
    logger.info("Loading candidates from: {}", path)

    start = time.perf_counter()

    if not path.exists():
        logger.error("Candidates file not found: {}", path)
        raise FileNotFoundError(f"Candidates file not found: {path}")

    suffix = path.suffix.lower()

    if suffix == ".json":
        candidates, index = _load_json(path)
    elif suffix == ".jsonl":
        candidates, index = _load_jsonl(path)
    else:
        raise ValueError(
            f"Unsupported candidate file format: {suffix!r}. "
            "Expected .json or .jsonl"
        )

    elapsed = time.perf_counter() - start

    _candidates = candidates
    _candidate_index = index

    logger.info(
        "Candidates loaded | count={} | elapsed={:.3f}s | source={}",
        len(_candidates),
        elapsed,
        path.name,
    )

    return _candidates


def get_candidate_by_id(candidate_id: str) -> Optional[Candidate]:
    """
    Return a single candidate by ID, or None if not found.

    Ensures the cache is populated before lookup.

    Parameters
    ----------
    candidate_id:
        The CAND_XXXXXXX string identifier.

    Returns
    -------
    Candidate | None
    """
    get_candidates()  # ensure cache is warm
    return _candidate_index.get(candidate_id)


def get_candidate_count() -> int:
    """
    Return the number of loaded candidates without triggering a reload.

    Returns 0 if the cache has not been populated yet.
    """
    if _candidates is None:
        return 0
    return len(_candidates)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> tuple[list[Candidate], dict[str, Candidate]]:
    """
    Load candidates from a JSON array file (sample_candidates.json).

    Parameters
    ----------
    path:
        Absolute path to the JSON file.

    Returns
    -------
    tuple[list[Candidate], dict[str, Candidate]]
        (ordered list of candidates, lookup dict by candidate_id)
    """
    logger.debug("Reading JSON array from: {}", path)

    try:
        raw: list[dict] = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        logger.error("Failed to parse JSON file {}: {}", path, exc)
        raise

    return _parse_records(raw, source=path.name)


def _load_jsonl(path: Path) -> tuple[list[Candidate], dict[str, Candidate]]:
    """
    Load candidates from a JSON Lines file (candidates.jsonl), one record
    per line.  Streams line-by-line to keep peak memory low.

    Parameters
    ----------
    path:
        Absolute path to the JSONL file.

    Returns
    -------
    tuple[list[Candidate], dict[str, Candidate]]
        (ordered list of candidates, lookup dict by candidate_id)
    """
    logger.debug("Streaming JSONL from: {}", path)

    raw: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw.append(json.loads(line))
            except json.JSONDecodeError as exc:
                logger.warning(
                    "Skipping malformed JSONL line {} in {}: {}",
                    line_no,
                    path.name,
                    exc,
                )

    return _parse_records(raw, source=path.name)


def _parse_records(
    raw_records: list[dict],
    source: str,
) -> tuple[list[Candidate], dict[str, Candidate]]:
    """
    Validate raw dicts against the ``Candidate`` Pydantic model.

    Skips records that fail validation and logs a warning for each.

    Parameters
    ----------
    raw_records:
        List of raw dicts parsed from JSON/JSONL.
    source:
        Filename string used in log messages.

    Returns
    -------
    tuple[list[Candidate], dict[str, Candidate]]
        (valid candidates list, id → candidate lookup dict)
    """
    candidates: list[Candidate] = []
    index: dict[str, Candidate] = {}
    skip_count = 0

    for i, record in enumerate(raw_records):
        try:
            candidate = Candidate.model_validate(record)
        except Exception as exc:  # noqa: BLE001
            cid = record.get("candidate_id", f"record[{i}]")
            logger.warning(
                "Validation failed for {} in {} – skipping | error={}",
                cid,
                source,
                exc,
            )
            skip_count += 1
            continue

        candidates.append(candidate)
        index[candidate.candidate_id] = candidate

    if skip_count:
        logger.warning(
            "Skipped {} invalid records from {} ({} loaded successfully)",
            skip_count,
            source,
            len(candidates),
        )

    return candidates, index
