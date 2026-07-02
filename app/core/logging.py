"""
core/logging.py – Centralised Loguru configuration.

Call ``setup_logging()`` once during application startup. After that every
module can simply do:

    from loguru import logger
    logger.info("Hello")
"""

import sys
from pathlib import Path

from loguru import logger

from app.core.config import settings

# ---------------------------------------------------------------------------
# Log directory – created if it doesn't exist
# ---------------------------------------------------------------------------
_LOG_DIR = Path(__file__).resolve().parent.parent.parent / "logs"
_LOG_DIR.mkdir(parents=True, exist_ok=True)

_LOG_FILE = _LOG_DIR / "redrob.log"

# ---------------------------------------------------------------------------
# Log format strings
# ---------------------------------------------------------------------------
_CONSOLE_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> – "
    "<level>{message}</level>"
)

_FILE_FORMAT = (
    "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
    "{name}:{function}:{line} – {message}"
)


def setup_logging() -> None:
    """
    Remove default Loguru handlers and install:
    - A colourised stderr sink (INFO+ in normal mode, DEBUG in debug mode).
    - A rotating file sink (DEBUG level, max 20 MB, keep 5 backups).
    """
    logger.remove()  # drop default handler

    log_level = "DEBUG" if settings.debug else "INFO"

    # Console sink
    logger.add(
        sys.stderr,
        format=_CONSOLE_FORMAT,
        level=log_level,
        colorize=True,
        backtrace=True,
        diagnose=settings.debug,
    )

    # File sink – always DEBUG so we capture everything for post-mortem
    logger.add(
        str(_LOG_FILE),
        format=_FILE_FORMAT,
        level="DEBUG",
        rotation="20 MB",
        retention=5,
        compression="zip",
        backtrace=True,
        diagnose=True,
        encoding="utf-8",
    )

    logger.info(
        "Logging initialised | level={} | log_file={}",
        log_level,
        _LOG_FILE,
    )
