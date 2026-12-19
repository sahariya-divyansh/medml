"""Stage 1 - collect: fetch and unpack MSD Task01_BrainTumour (7.6 GB).

The archive is downloaded with parallel range requests (resumable), checked against its
pinned MD5, and unpacked with ``tarfile``'s ``data`` filter, which rejects absolute paths,
``..`` components and device files. A marker file records a successful unpack so a re-run
does nothing, even after the archive has been deleted to save disk space.
"""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from medml.core.download import RemoteFile, download_files
from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.mri.config import MRIConfig

log = get_logger(__name__)

PATHS = ProjectPaths("mri")
DATASET_DIRNAME = "Task01_BrainTumour"


def dataset_root() -> Path:
    return PATHS.raw / DATASET_DIRNAME


def _marker() -> Path:
    return PATHS.raw / ".extracted.json"


def download(cfg: MRIConfig, *, workers: int = 12) -> Path:
    raw = PATHS.ensure().raw
    marker = _marker()
    if marker.exists() and dataset_root().is_dir():
        log.info("MSD Task01 already unpacked at %s", dataset_root())
        return dataset_root()

    archive = raw / "Task01_BrainTumour.tar"
    remote = RemoteFile(url=cfg.data.url, dest=archive, md5=cfg.data.md5, size=cfg.data.size)
    summary = download_files([remote], workers=workers, description="MSD Task01")
    if not summary.ok:
        raise RuntimeError(f"download failed: {summary.failed}; re-run to resume")

    log.info("unpacking %s", archive.name)
    with tarfile.open(archive) as tar:
        tar.extractall(raw, filter="data")
    marker.write_text(json.dumps({"archive": archive.name, "md5": cfg.data.md5}))
    if not cfg.data.keep_archive:
        archive.unlink()
        log.info("deleted archive (set data.keep_archive=true to keep it)")
    return dataset_root()
