"""Stage 3 - build model-ready arrays for one PTB-XL task.

* Keeps records that have at least one label for the task (and, for the training split,
  pass waveform QC).
* Builds the label vocabulary **from the training split only** and drops labels with fewer
  than ``min_label_count`` training examples (they cannot be learned or evaluated reliably).
* Standardises each lead with the mean and standard deviation of the training split. The
  statistics are saved with the arrays and reused at inference time.

Writes ``data/ecg/processed/<task>/{X,y}_<split>.npy``, ``meta_<split>.parquet`` and
``spec.json`` (labels, normalisation statistics, sampling rate).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.ecg.clean import records_path, signals_path
from medml.ecg.config import ECGConfig

log = get_logger(__name__)

PATHS = ProjectPaths("ecg")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True, slots=True)
class DataSpec:
    task: str
    labels: list[str]
    sampling_rate: int
    lead_mean: list[float]
    lead_std: list[float]
    counts: dict[str, int]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> DataSpec:
        return cls(**json.loads(path.read_text()))


def task_dir(cfg: ECGConfig) -> Path:
    return PATHS.processed / cfg.data.task


def multi_hot(label_lists: pd.Series, vocab: list[str]) -> np.ndarray:
    pos = {name: i for i, name in enumerate(vocab)}
    y = np.zeros((len(label_lists), len(vocab)), dtype=np.float32)
    for row, labels in enumerate(label_lists):
        for name in labels:
            if name in pos:
                y[row, pos[name]] = 1.0
    return y


def select_records(table: pd.DataFrame, cfg: ECGConfig) -> pd.DataFrame:
    col = f"labels_{cfg.data.task}"
    has_label = table[col].str.len() > 0
    ok = has_label & ((table.split != "train") | table.qc_pass)
    return table[ok & table.split.isin(SPLITS)].copy()


def build_vocab(train_labels: pd.Series, min_count: int) -> tuple[list[str], dict[str, int]]:
    counts = train_labels.explode().value_counts()
    vocab = sorted(counts[counts >= min_count].index.tolist())
    return vocab, {str(k): int(v) for k, v in counts.items()}


def preprocess(cfg: ECGConfig) -> DataSpec:
    out = task_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    table = pd.read_parquet(records_path())
    signals = np.load(signals_path(cfg.data.sampling_rate), mmap_mode="r")
    sel = select_records(table, cfg)
    col = f"labels_{cfg.data.task}"

    vocab, counts = build_vocab(sel.loc[sel.split == "train", col], cfg.data.min_label_count)
    dropped = sorted(set(counts) - set(vocab))
    if dropped:
        log.info(
            "dropping %d labels rarer than %d: %s", len(dropped), cfg.data.min_label_count, dropped
        )
    # A record whose only labels were dropped has nothing left to predict.
    sel = sel[sel[col].map(lambda ls: any(label in vocab for label in ls))]

    train_rows = sel.loc[sel.split == "train", "row"].to_numpy()
    x_train = np.asarray(signals[np.sort(train_rows)], dtype=np.float64)
    mean = x_train.mean(axis=(0, 2))
    std = x_train.std(axis=(0, 2))
    del x_train

    for split in SPLITS:
        part = sel[sel.split == split].sort_values("row")
        x = (np.asarray(signals[part.row.to_numpy()]) - mean[:, None]) / std[:, None]
        np.save(out / f"X_{split}.npy", x.astype(np.float32))
        np.save(out / f"y_{split}.npy", multi_hot(part[col], vocab))
        part.drop(
            columns=[c for c in part.columns if c.startswith("labels_") and c != col]
        ).to_parquet(out / f"meta_{split}.parquet", index=False)
        log.info("%s: %d records", split, len(part))

    spec = DataSpec(
        task=cfg.data.task,
        labels=vocab,
        sampling_rate=cfg.data.sampling_rate,
        lead_mean=mean.tolist(),
        lead_std=std.tolist(),
        counts={k: counts[k] for k in vocab},
    )
    spec.save(out / "spec.json")
    return spec


def load_split(cfg: ECGConfig, split: str) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    d = task_dir(cfg)
    return (
        np.load(d / f"X_{split}.npy", mmap_mode="r"),
        np.load(d / f"y_{split}.npy"),
        pd.read_parquet(d / f"meta_{split}.parquet"),
    )
