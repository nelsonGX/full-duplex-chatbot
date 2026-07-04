"""structlog → JSON lines in logs/. perf_counter_ns stamped on every record."""
from __future__ import annotations

import logging
import time
from pathlib import Path

import structlog

from .config import settings

_configured = False


def _mono(_, __, event_dict):
    event_dict["mono_ns"] = time.perf_counter_ns()
    return event_dict


def setup_logging() -> None:
    global _configured
    if _configured:
        return
    Path(settings.log_dir).mkdir(exist_ok=True)
    logfile = open(Path(settings.log_dir) / "session.jsonl", "a", encoding="utf-8")
    logging.basicConfig(format="%(message)s", stream=logfile, level=logging.INFO)
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            _mono,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.INFO),
        logger_factory=structlog.PrintLoggerFactory(file=logfile),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str):
    setup_logging()
    return structlog.get_logger(name)
