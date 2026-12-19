"""Stage 1 - collect: fetch PTB-XL 1.0.3 from PhysioNet's open-data mirror on AWS.

Only the metadata tables and the waveforms at the configured sampling rate are fetched
(about 0.5 GB for 100 Hz, 21,799 records x 2 files). Every file is checked against the
SHA-256 published in the dataset's ``SHA256SUMS.txt``.
"""

from __future__ import annotations

from medml.core.download import DownloadSummary, download_files, physionet_files
from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.ecg.config import ECGConfig

log = get_logger(__name__)

PATHS = ProjectPaths("ecg")
METADATA_FILES = frozenset({"ptbxl_database.csv", "scp_statements.csv", "LICENSE.txt", "RECORDS"})


def download(cfg: ECGConfig, *, workers: int = 32) -> DownloadSummary:
    folder = "records100/" if cfg.data.sampling_rate == 100 else "records500/"
    files = physionet_files(
        cfg.data.base_url,
        PATHS.ensure().raw,
        include=lambda name: name in METADATA_FILES or name.startswith(folder),
    )
    log.info("PTB-XL: %d files listed in SHA256SUMS.txt for %s", len(files), folder)
    summary = download_files(files, workers=workers, description="PTB-XL")
    if not summary.ok:
        raise RuntimeError(f"{len(summary.failed)} PTB-XL files failed; re-run to resume")
    return summary
