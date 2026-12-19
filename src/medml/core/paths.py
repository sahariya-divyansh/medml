"""Filesystem layout.

Raw downloads, intermediate files and model artifacts live outside version control. Their
roots default to ``./data`` and ``./artifacts`` and can be moved with environment
variables (useful on clusters where data sits on a scratch disk)::

    MEDML_DATA_DIR=/scratch/medml-data MEDML_ARTIFACTS_DIR=/scratch/runs medml ecg train

Reports (metrics JSON, figures, markdown) are small and are committed under ``reports/``;
``MEDML_REPORTS_DIR`` sends them elsewhere, e.g. for a trial run on a subset of the data.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def _root(env: str, default: str) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser().resolve() if value else REPO_ROOT / default


@dataclass(frozen=True, slots=True)
class ProjectPaths:
    """Directories for one project (``ecg``, ``eeg`` or ``mri``)."""

    name: str

    @property
    def raw(self) -> Path:
        """Files exactly as published. Never modified after download."""
        return _root("MEDML_DATA_DIR", "data") / self.name / "raw"

    @property
    def interim(self) -> Path:
        """Cleaned tables and quality reports produced by the ``clean`` stage."""
        return _root("MEDML_DATA_DIR", "data") / self.name / "interim"

    @property
    def processed(self) -> Path:
        """Model-ready arrays produced by the ``preprocess`` stage."""
        return _root("MEDML_DATA_DIR", "data") / self.name / "processed"

    @property
    def artifacts(self) -> Path:
        """Checkpoints, training history and predictions, one sub-folder per run."""
        return _root("MEDML_ARTIFACTS_DIR", "artifacts") / self.name

    @property
    def reports(self) -> Path:
        """Committed results: metrics, figures and generated markdown."""
        return _root("MEDML_REPORTS_DIR", "reports") / self.name

    def ensure(self) -> ProjectPaths:
        for p in (self.raw, self.interim, self.processed, self.artifacts, self.reports):
            p.mkdir(parents=True, exist_ok=True)
        (self.reports / "figures").mkdir(exist_ok=True)
        return self
