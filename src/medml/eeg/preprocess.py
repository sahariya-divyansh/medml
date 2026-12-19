"""Stage 3 - signals to model-ready 30 s epochs, plus the subject-wise split.

Per usable night:

1. load the configured channels (default ``EEG Fpz-Cz``) in microvolts;
2. zero-phase FIR band-pass (``l_freq``-``h_freq`` Hz, default 0.3-35 Hz) to remove DC
   drift and high-frequency muscle/line noise, applied to the whole night before cutting
   epochs so there are no filter edge effects at epoch boundaries;
3. cut the kept window into ``(n_epochs, channels, 3000)`` epochs;
4. normalise per night and channel with the median and inter-quartile range (robust to
   the large artefacts in sleep recordings), then clip at ``clip_iqr``. Per-night statistics
   remove between-subject amplitude differences (electrode impedance, skull thickness) and
   use no information from other nights, so there is no train/test leakage.

Arrays are stored as float16 (the normalised signal needs no more precision), together
with per-epoch labels (-1 = unscored, masked from the loss).

The split is by **subject**: both nights of a person always land in the same partition,
otherwise a model could recognise the person rather than the sleep stage.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.eeg.clean import hypnogram_path, nights_path
from medml.eeg.config import EEGConfig

log = get_logger(__name__)

PATHS = ProjectPaths("eeg")


def index_path() -> Path:
    return PATHS.processed / "index.parquet"


def night_arrays(night: str) -> tuple[Path, Path]:
    base = PATHS.processed / "nights"
    return base / f"{night}_x.npy", base / f"{night}_y.npy"


def robust_normalise(x: np.ndarray, clip: float) -> np.ndarray:
    """Per-channel (median, IQR) scaling of a ``(channels, samples)`` array."""
    med = np.median(x, axis=1, keepdims=True)
    q75, q25 = np.percentile(x, [75, 25], axis=1, keepdims=True)
    iqr = np.where(q75 - q25 > 1e-6, q75 - q25, 1.0)
    return np.clip((x - med) / iqr, -clip, clip)


def process_night(args: tuple[dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
    row, data_cfg = args
    raw = mne.io.read_raw_edf(
        row["psg"], include=data_cfg["channels"], preload=True, verbose="ERROR"
    )
    raw.pick(data_cfg["channels"])
    if data_cfg["l_freq"] is not None or data_cfg["h_freq"] is not None:
        raw.filter(data_cfg["l_freq"], data_cfg["h_freq"], fir_design="firwin", verbose="ERROR")
    sig = raw.get_data(units="uV")  # (C, T)
    n = int(data_cfg["epoch_seconds"] * data_cfg["sfreq"])
    start, end = int(row["start_epoch"]), int(row["end_epoch"])
    sig = sig[:, start * n : end * n]
    sig = robust_normalise(sig, data_cfg["clip_iqr"])
    epochs = sig.reshape(sig.shape[0], end - start, n).transpose(1, 0, 2)
    labels = np.load(hypnogram_path(row["night_id"]))[start:end]
    x_path, y_path = night_arrays(row["night_id"])
    x_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(x_path, epochs.astype(np.float16))
    np.save(y_path, labels.astype(np.int8))
    return {"night_id": row["night_id"], "n_epochs": int(end - start)}


def subject_split(subjects: np.ndarray, cfg: EEGConfig) -> dict[int, str]:
    rng = np.random.default_rng(cfg.data.split_seed)
    order = rng.permutation(np.unique(subjects))
    n_test = round(len(order) * cfg.data.test_fraction)
    n_val = max(1, round(len(order) * cfg.data.val_fraction))
    split = {int(s): "test" for s in order[:n_test]}
    split |= {int(s): "val" for s in order[n_test : n_test + n_val]}
    split |= {int(s): "train" for s in order[n_test + n_val :]}
    return split


def preprocess(cfg: EEGConfig, *, workers: int = 3) -> pd.DataFrame:
    PATHS.ensure()
    (PATHS.processed / "nights").mkdir(exist_ok=True)
    nights = pd.read_parquet(nights_path())
    nights = nights[nights.usable].reset_index(drop=True)
    data_cfg = cfg.data.model_dump()
    jobs = [(r, data_cfg) for r in nights.to_dict("records")]
    log.info("preprocessing %d nights (%s)", len(jobs), ", ".join(cfg.data.channels))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        done = pd.DataFrame(list(pool.map(process_night, jobs)))
    index = nights.merge(done, on="night_id")
    split = subject_split(index.subject.to_numpy(), cfg)
    index["split"] = index.subject.map(split)
    index.to_parquet(index_path(), index=False)
    summary = index.groupby("split").agg(
        subjects=("subject", "nunique"), nights=("night_id", "count"), epochs=("epochs_kept", "sum")
    )
    (PATHS.reports / "splits.json").write_text(
        json.dumps(
            {
                "summary": summary.to_dict(orient="index"),
                "subjects": {
                    k: sorted(int(s) for s, v in split.items() if v == k)
                    for k in ("train", "val", "test")
                },
            },
            indent=2,
        )
    )
    log.info("splits:\n%s", summary)
    return index
