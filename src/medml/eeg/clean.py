"""Stage 2 - validate and clean Sleep-EDF hypnograms and recordings.

Per night this stage:

1. pairs each PSG file with its hypnogram (the hypnogram's two-letter suffix differs from
   the PSG's, so pairing is by subject + night) and joins age/sex from ``SC-subjects.xls``;
2. checks the PSG header: required channels present at the expected sampling rate;
3. converts the hypnogram's (onset, duration, stage) annotations into one label per
   30 s epoch and checks that every annotation is aligned to the epoch grid;
4. maps Rechtschaffen & Kales stages to AASM classes - stages 3 and 4 are merged into
   N3; ``Sleep stage ?`` and ``Movement time`` epochs become *unscored* (label -1);
5. drops epochs past the end of the signal (hypnograms often run past the recording);
6. trims the long wake periods: recordings last about 20 h, so only ``trim_wake_minutes``
   of wake before the first and after the last sleep epoch are kept.

Unscored epochs inside the kept window stay in place (so sequences stay contiguous) and
are masked out of the loss and the metrics.

Outputs: ``data/eeg/interim/nights.parquet``, ``data/eeg/interim/hypnograms/<night>.npy``
and the cleaning funnel in ``reports/eeg/data_quality.json``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.eeg.config import EEGConfig

log = get_logger(__name__)

PATHS = ProjectPaths("eeg")
STAGES = ("W", "N1", "N2", "N3", "REM")
UNSCORED = -1
STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
    "Sleep stage ?": UNSCORED,
    "Movement time": UNSCORED,
}
_NAME = re.compile(r"^SC4(\d{2})(\d)")


def nights_path() -> Path:
    return PATHS.interim / "nights.parquet"


def hypnogram_path(night: str) -> Path:
    return PATHS.interim / "hypnograms" / f"{night}.npy"


def pair_files(folder: Path) -> list[dict[str, Any]]:
    psg = {p.name[:6]: p for p in folder.glob("SC4*-PSG.edf")}
    hyp = {p.name[:6]: p for p in folder.glob("SC4*-Hypnogram.edf")}
    pairs = []
    for key in sorted(psg.keys() | hyp.keys()):
        m = _NAME.match(key)
        assert m is not None
        pairs.append(
            {
                "night_id": key,
                "subject": int(m.group(1)),
                "night": int(m.group(2)),
                "psg": psg.get(key),
                "hypnogram": hyp.get(key),
            }
        )
    return pairs


def annotations_to_epochs(
    onsets: np.ndarray, durations: np.ndarray, descriptions: list[str], epoch_s: int
) -> tuple[np.ndarray, Counter[str], int]:
    """One label per epoch. Returns labels, raw stage counts and misaligned annotations."""
    total = int(np.rint((onsets[-1] + durations[-1]) / epoch_s))
    labels = np.full(total, UNSCORED, dtype=np.int8)
    counts: Counter[str] = Counter()
    misaligned = 0
    for onset, duration, desc in zip(onsets, durations, descriptions, strict=True):
        if desc not in STAGE_MAP:
            raise ValueError(f"unknown hypnogram annotation {desc!r}")
        if onset % epoch_s or duration % epoch_s:
            misaligned += 1
        start, n = int(onset // epoch_s), int(np.rint(duration / epoch_s))
        labels[start : start + n] = STAGE_MAP[desc]
        counts[desc] += n
    return labels, counts, misaligned


def trim_wake(labels: np.ndarray, keep_epochs: int) -> tuple[int, int]:
    """[start, end) window spanning sleep plus ``keep_epochs`` of wake on either side."""
    asleep = np.flatnonzero(labels > 0)
    if asleep.size == 0:
        return 0, 0
    return max(0, int(asleep[0]) - keep_epochs), min(labels.size, int(asleep[-1]) + 1 + keep_epochs)


def clean_night(pair: dict[str, Any], cfg: EEGConfig) -> dict[str, Any]:
    d = cfg.data
    row: dict[str, Any] = {k: pair[k] for k in ("night_id", "subject", "night")}
    problems: list[str] = []
    if pair["psg"] is None or pair["hypnogram"] is None:
        row["problems"] = "missing PSG or hypnogram"
        return row
    raw = mne.io.read_raw_edf(pair["psg"], preload=False, verbose="ERROR")
    missing = [c for c in d.channels if c not in raw.ch_names]
    if missing:
        problems.append(f"missing channels {missing}")
    if abs(raw.info["sfreq"] - d.sfreq) > 1e-6:
        problems.append(f"sfreq {raw.info['sfreq']}")
    signal_epochs = int(raw.n_times / raw.info["sfreq"] // d.epoch_seconds)

    ann = mne.read_annotations(pair["hypnogram"])
    labels, counts, misaligned = annotations_to_epochs(
        ann.onset, ann.duration, list(ann.description), d.epoch_seconds
    )
    if misaligned:
        problems.append(f"{misaligned} annotations off the 30 s grid")
    past_end = max(0, labels.size - signal_epochs)
    labels = labels[:signal_epochs]
    start, end = trim_wake(labels, d.trim_wake_minutes * 60 // d.epoch_seconds)
    if end <= start:
        problems.append("no sleep scored")
    window = labels[start:end]

    hypnogram_path(pair["night_id"]).parent.mkdir(parents=True, exist_ok=True)
    np.save(hypnogram_path(pair["night_id"]), labels)
    row.update(
        psg=str(pair["psg"]),
        hours_recorded=raw.n_times / raw.info["sfreq"] / 3600,
        epochs_scored_raw=int(sum(counts.values())),
        epochs_past_signal_end=past_end,
        epochs_unscored_raw=int(counts["Sleep stage ?"]),
        epochs_movement_raw=int(counts["Movement time"]),
        start_epoch=start,
        end_epoch=end,
        epochs_kept=int((window != UNSCORED).sum()),
        epochs_unscored_in_window=int((window == UNSCORED).sum()),
        epochs_wake_trimmed=int((labels == 0).sum() - (window == 0).sum()),
        problems="; ".join(problems),
        **{f"n_{s}": int((window == i).sum()) for i, s in enumerate(STAGES)},
    )
    return row


def clean(cfg: EEGConfig) -> pd.DataFrame:
    PATHS.ensure()
    folder = PATHS.raw / "sleep-cassette"
    pairs = pair_files(folder)
    if cfg.data.subjects is not None:
        pairs = [p for p in pairs if p["subject"] in set(cfg.data.subjects)]
    rows = []
    for i, pair in enumerate(pairs, 1):
        rows.append(clean_night(pair, cfg))
        if i % 25 == 0:
            log.info("checked %d/%d nights", i, len(pairs))
    df = pd.DataFrame(rows)
    demo = pd.read_excel(PATHS.raw / "SC-subjects.xls", engine="calamine").rename(
        columns={"sex (F=1)": "sex_f"}
    )
    df = df.merge(demo[["subject", "night", "age", "sex_f"]], on=["subject", "night"], how="left")
    df["sex"] = df.sex_f.map({1: "female", 2: "male"})
    df["usable"] = df.problems.fillna("") == ""
    df.drop(columns=["sex_f"]).to_parquet(nights_path(), index=False)

    stage_cols = [f"n_{s}" for s in STAGES]
    funnel = {
        "nights_found": len(pairs),
        "subjects": int(df.subject.nunique()),
        "nights_with_problems": df.loc[~df.usable, ["night_id", "problems"]].to_dict("records"),
        "nights_usable": int(df.usable.sum()),
        "hours_recorded_total": float(df.hours_recorded.sum()),
        "epochs_scored_raw": int(df.epochs_scored_raw.sum()),
        "epochs_past_signal_end_dropped": int(df.epochs_past_signal_end.sum()),
        "epochs_wake_trimmed": int(df.epochs_wake_trimmed.sum()),
        "epochs_unscored_or_movement_masked": int(df.epochs_unscored_in_window.sum()),
        "epochs_kept": int(df.epochs_kept.sum()),
        "stage_counts_kept": {s: int(df[c].sum()) for s, c in zip(STAGES, stage_cols, strict=True)},
    }
    (PATHS.reports / "data_quality.json").write_text(json.dumps(funnel, indent=2))
    log.info("%d nights usable; %d epochs kept", funnel["nights_usable"], funnel["epochs_kept"])
    return df
