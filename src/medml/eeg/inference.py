"""Stage a new overnight recording.

Training data were normalised over the sleep period (plus 30 min of wake each side), which
is unknown for a new recording. Inference therefore runs twice: a first pass normalised
over the whole file locates the sleep period, a second pass re-normalises over that
window, exactly as in training, and produces the final hypnogram.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mne
import numpy as np
import torch

from medml.core.training import load_checkpoint
from medml.eeg.clean import STAGES, trim_wake
from medml.eeg.config import EEGConfig
from medml.eeg.preprocess import robust_normalise
from medml.eeg.train import build, effective_seq_len, predict_night, run_dir


def load_signal(psg: Path, cfg: EEGConfig) -> np.ndarray:
    d = cfg.data
    raw = mne.io.read_raw_edf(psg, include=d.channels, preload=True, verbose="ERROR")
    raw.pick(d.channels)
    if abs(raw.info["sfreq"] - d.sfreq) > 1e-6:
        raw.resample(d.sfreq, verbose="ERROR")
    if d.l_freq is not None or d.h_freq is not None:
        raw.filter(d.l_freq, d.h_freq, fir_design="firwin", verbose="ERROR")
    return raw.get_data(units="uV")


def to_epochs(sig: np.ndarray, start: int, end: int, n: int, clip: float) -> np.ndarray:
    window = robust_normalise(sig[:, start * n : end * n], clip)
    return window.reshape(sig.shape[0], end - start, n).transpose(1, 0, 2).astype(np.float32)


def stage_recording(psg: Path, cfg: EEGConfig, checkpoint: Path | None = None) -> dict[str, Any]:
    model = build(cfg)
    model.load_state_dict(load_checkpoint(checkpoint or run_dir(cfg) / "best.pt")["model"])
    device, seq_len = torch.device("cpu"), effective_seq_len(cfg)
    sig = load_signal(psg, cfg)
    n = int(cfg.data.epoch_seconds * cfg.data.sfreq)
    total = sig.shape[1] // n

    first = predict_night(model, to_epochs(sig, 0, total, n, cfg.data.clip_iqr), seq_len, device)
    keep = cfg.data.trim_wake_minutes * 60 // cfg.data.epoch_seconds
    start, end = trim_wake(first.argmax(1), keep)
    if end <= start:
        start, end = 0, total
    probs = predict_night(model, to_epochs(sig, start, end, n, cfg.data.clip_iqr), seq_len, device)
    stages = ["W"] * total
    for i, k in enumerate(probs.argmax(1)):
        stages[start + i] = STAGES[int(k)]
    return {
        "epoch_seconds": cfg.data.epoch_seconds,
        "sleep_window_epochs": [start, end],
        "hypnogram": stages,
        "minutes_per_stage": {s: stages.count(s) * cfg.data.epoch_seconds / 60 for s in STAGES},
    }
