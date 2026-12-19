"""Logging set-up shared by the CLI and library code."""

from __future__ import annotations

import logging

from rich.logging import RichHandler

_CONFIGURED = False


def configure_logging(level: str | int = "INFO") -> None:
    global _CONFIGURED  # noqa: PLW0603 - process-wide, configured once
    if _CONFIGURED:
        logging.getLogger("medml").setLevel(level)
        return
    handler = RichHandler(rich_tracebacks=True, show_path=False, log_time_format="%H:%M:%S")
    logging.basicConfig(level=logging.WARNING, format="%(message)s", handlers=[handler])
    logging.getLogger("medml").setLevel(level)
    for noisy in ("httpx", "httpcore", "mne", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith("medml") else f"medml.{name}")
