"""Shared logger writing to both console and a timestamped file."""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

_FMT = "%(asctime)s %(levelname)-5s %(name)-9s %(message)s"
_DATEFMT = "%H:%M:%S"
_configured = False


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def setup(log_dir: Path, name: str, verbose: bool = False) -> Path:
    """Attach console + file handlers to the root logger.

    The filename carries a UTC timestamp so a re-run never overwrites the
    evidence from a previous run.
    """
    global _configured
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"{name}-{utc_stamp()}.log"

    root = logging.getLogger()
    if _configured:
        return path
    root.setLevel(logging.DEBUG if verbose else logging.INFO)

    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(logging.Formatter(_FMT, _DATEFMT))
    root.addHandler(console)

    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FMT, _DATEFMT))
    root.addHandler(handler)

    _configured = True
    return path


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)
