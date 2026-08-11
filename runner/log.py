"""Shared logger writing to both console and a timestamped file."""

from __future__ import annotations

import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

_FMT = "%(asctime)s %(levelname)-5s %(name)-9s %(message)s"
_DATEFMT = "%H:%M:%S"
_configured = False

# Colour only the console. The log file must stay greppable, so the file
# handler gets the plain formatter and escape codes never reach disk.
_C = {
    "reset": "\033[0m", "dim": "\033[2m", "bold": "\033[1m",
    "red": "\033[31m", "green": "\033[32m", "yellow": "\033[33m",
    "blue": "\033[34m", "cyan": "\033[36m", "grey": "\033[90m",
}
_LEVEL_COLOUR = {
    "DEBUG": "grey", "INFO": "cyan", "WARNI": "yellow",
    "ERROR": "red", "CRITI": "red",
}
# Verdict words and figures worth spotting in a wall of output.
_HIGHLIGHT = [
    (re.compile(r"\b(OK|PASS|통과)\b"), "green"),
    (re.compile(r"\b(NO|FAIL|실패|불가)\b"), "red"),
    (re.compile(r"\[(measured|실측|lookup|조회)\]"), "green"),
    (re.compile(r"\[(unverified|refused|미검증|거부|추정 범위|estimated range)\]"), "yellow"),
]


def supports_colour(stream) -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    if os.environ.get("FORCE_COLOR"):
        return True
    return hasattr(stream, "isatty") and stream.isatty()


class _ColourFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Format from a copy: mutating the record would leak colour codes into
        # the file handler, which shares the same record object.
        text = super().format(record)
        colour = _LEVEL_COLOUR.get(record.levelname[:5], "cyan")
        # Dim the timestamp and logger name, keep the message plain.
        text = re.sub(
            r"^(\S+) (\S+)\s+(\S+)\s",
            lambda m: (
                f"{_C['grey']}{m.group(1)}{_C['reset']} "
                f"{_C[colour]}{m.group(2):<5}{_C['reset']} "
                f"{_C['dim']}{m.group(3):<9}{_C['reset']} "
            ),
            text,
            count=1,
        )
        for pattern, name in _HIGHLIGHT:
            text = pattern.sub(lambda m: f"{_C['bold']}{_C[name]}{m.group(0)}{_C['reset']}", text)
        return text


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
    formatter = _ColourFormatter if supports_colour(sys.stderr) else logging.Formatter
    console.setFormatter(formatter(_FMT, _DATEFMT))
    root.addHandler(console)

    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(_FMT, _DATEFMT))
    root.addHandler(handler)

    _configured = True
    return path


def get(name: str) -> logging.Logger:
    return logging.getLogger(name)
