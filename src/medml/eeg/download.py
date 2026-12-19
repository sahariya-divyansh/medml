"""Stage 1 - collect: fetch the Sleep Cassette part of Sleep-EDF Expanded (PhysioNet).

Each night is a pair of EDF files: ``SC4ssN*-PSG.edf`` (signals) and
``SC4ssN*-Hypnogram.edf`` (stages scored by a technician in 30 s epochs), where ``ss`` is
the subject and ``N`` the night. Files are checked against PhysioNet's SHA256SUMS.txt.
"""

from __future__ import annotations

import re

from medml.core.download import DownloadSummary, download_files, physionet_files
from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.eeg.config import EEGConfig

log = get_logger(__name__)

PATHS = ProjectPaths("eeg")
_SC_FILE = re.compile(r"^sleep-cassette/SC4(\d{2})(\d)[A-Z0-9]{2}-(PSG|Hypnogram)\.edf$")


def subject_of(name: str) -> int | None:
    m = _SC_FILE.match(name)
    return int(m.group(1)) if m else None


def download(cfg: EEGConfig, *, workers: int = 16) -> DownloadSummary:
    wanted = set(cfg.data.subjects) if cfg.data.subjects is not None else None

    def include(name: str) -> bool:
        if name == "SC-subjects.xls":
            return True
        subject = subject_of(name)
        return subject is not None and (wanted is None or subject in wanted)

    files = physionet_files(cfg.data.base_url, PATHS.ensure().raw, include=include)
    nights = sum(1 for f in files if f.dest.name.endswith("-PSG.edf"))
    log.info("Sleep-EDF: %d files (%d nights) selected", len(files), nights)
    summary = download_files(files, workers=workers, description="Sleep-EDF")
    if not summary.ok:
        raise RuntimeError(f"{len(summary.failed)} Sleep-EDF files failed; re-run to resume")
    return summary
