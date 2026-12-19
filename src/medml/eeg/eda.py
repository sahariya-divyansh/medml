"""Stage 4 - exploratory data analysis for Sleep-EDF.

Figures in ``reports/eeg/figures`` and statistics in ``reports/eeg/eda.json``:

* stage distribution after cleaning -> class imbalance (N1 is ~11%, N3 ~7%);
* average power spectrum per stage -> the frequency signatures a model must pick up
  (this is the Fourier-transform view of the problem);
* one example 30 s epoch per stage;
* a full-night hypnogram;
* the stage-transition matrix -> the next stage depends strongly on the current one,
  which is the case for a sequence model over the night.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import welch

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.core.plotting import SEQUENTIAL, SERIES, TEXT, TEXT_MUTED, save
from medml.eeg.baseline import BANDS
from medml.eeg.clean import STAGES
from medml.eeg.config import EEGConfig
from medml.eeg.preprocess import index_path, night_arrays

log = get_logger(__name__)

PATHS = ProjectPaths("eeg")


def transition_matrix(labels: list[np.ndarray]) -> np.ndarray:
    k = len(STAGES)
    counts = np.zeros((k, k))
    for y in labels:
        a, b = y[:-1], y[1:]
        ok = (a >= 0) & (b >= 0)
        np.add.at(counts, (a[ok], b[ok]), 1)
    return counts


def plot_stage_counts(counts: dict[str, int]) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 2.6))
    total = sum(counts.values())
    ax.bar(list(counts), list(counts.values()), color=[SERIES[i] for i in range(5)], width=0.6)
    for i, v in enumerate(counts.values()):
        ax.text(
            i,
            v + total * 0.005,
            f"{v:,}\n{v / total:.0%}",
            ha="center",
            va="bottom",
            fontsize=8,
            color=TEXT,
        )
    ax.set_ylim(0, max(counts.values()) * 1.3)
    ax.set_ylabel("30 s epochs")
    ax.grid(axis="x", visible=False)
    ax.set_title("Sleep stages after cleaning (all 153 nights)")
    save(fig, PATHS.reports / "figures" / "eda_stage_counts.png")


def plot_spectra(psd_by_stage: dict[str, np.ndarray], freqs: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    band = (freqs >= 0.5) & (freqs <= 30)
    for i, (stage, psd) in enumerate(psd_by_stage.items()):
        ax.semilogy(freqs[band], psd[band], color=SERIES[i], label=stage)
    lows = min(float(p[band].min()) for p in psd_by_stage.values())
    highs = max(float(p[band].max()) for p in psd_by_stage.values())
    ax.set_ylim(lows / 2, highs * 6)
    ymax = highs * 6
    for name, (lo, hi) in BANDS.items():
        ax.axvline(lo, color=TEXT_MUTED, linewidth=0.5, linestyle=":")
        ax.text((lo + hi) / 2, ymax * 0.45, name, ha="center", fontsize=7, color=TEXT_MUTED)
    ax.set_xlim(0, 30)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("power (normalised units^2 / Hz)")
    ax.legend(ncol=5, loc="lower left")
    ax.annotate(
        "spindles (N2)",
        xy=(13.5, float(psd_by_stage["N2"][np.argmin(abs(freqs - 13.5))])),
        xytext=(17, highs * 0.05),
        fontsize=7,
        color=TEXT_MUTED,
        arrowprops={"arrowstyle": "-", "color": TEXT_MUTED, "linewidth": 0.6},
    )
    ax.set_title("Mean Fpz-Cz power spectrum by stage (Welch)")
    save(fig, PATHS.reports / "figures" / "eda_psd_by_stage.png")


def plot_examples(x: np.ndarray, y: np.ndarray, fs: float) -> None:
    fig, axes = plt.subplots(5, 1, figsize=(8, 6.5), sharex=True, sharey=True)
    t = np.arange(x.shape[-1]) / fs
    rng = np.random.default_rng(3)
    for i, stage in enumerate(STAGES):
        idx = rng.choice(np.flatnonzero(y == i))
        axes[i].plot(t, x[idx, 0].astype(np.float32), color=SERIES[i], linewidth=0.6)
        axes[i].set_ylabel(stage, rotation=0, ha="right", va="center")
        axes[i].set_yticks([])
        axes[i].grid(axis="y", visible=False)
    axes[-1].set_xlabel("time (s)")
    axes[0].set_title("One 30 s Fpz-Cz epoch per stage (after band-pass and normalisation)")
    save(fig, PATHS.reports / "figures" / "eda_example_epochs.png")


def plot_hypnogram(y: np.ndarray, night: str) -> None:
    order = [0, 4, 1, 2, 3]  # W, REM, N1, N2, N3 from top to bottom (clinical convention)
    level = {s: r for r, s in enumerate(order)}
    hours = np.arange(y.size) * 30 / 3600
    vals = np.array([level.get(int(v), np.nan) for v in y], dtype=float)
    fig, ax = plt.subplots(figsize=(8, 2.4))
    ax.step(hours, vals, where="post", color=SERIES[0], linewidth=1.0)
    ax.set_yticks(range(5), [STAGES[s] for s in order])
    ax.invert_yaxis()
    ax.set_xlabel("hours from start of kept window")
    ax.set_title(f"Hypnogram scored by a technician - night {night}")
    save(fig, PATHS.reports / "figures" / "eda_hypnogram.png")


def plot_transitions(counts: np.ndarray) -> np.ndarray:
    prob = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(prob, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(5), STAGES)
    ax.set_yticks(range(5), STAGES)
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                f"{prob[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if prob[i, j] > 0.6 else TEXT,
            )
    ax.set_xlabel("next epoch")
    ax.set_ylabel("current epoch")
    ax.set_title("Stage transition probabilities")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, PATHS.reports / "figures" / "eda_transitions.png")
    return prob


def run_eda(cfg: EEGConfig) -> dict[str, Any]:
    PATHS.ensure()
    index = pd.read_parquet(index_path())
    fs = cfg.data.sfreq
    psd_sum: dict[int, np.ndarray] = {}
    psd_n = np.zeros(len(STAGES))
    labels = []
    freqs = np.zeros(0)
    for night in index.night_id:
        x_path, y_path = night_arrays(night)
        x, y = np.load(x_path), np.load(y_path).astype(np.int64)
        labels.append(y)
        freqs, psd = welch(x[:, 0].astype(np.float64), fs=fs, nperseg=int(4 * fs), axis=-1)
        for s in range(len(STAGES)):
            sel = psd[y == s]
            psd_sum[s] = psd_sum.get(s, np.zeros(psd.shape[1])) + sel.sum(axis=0)
            psd_n[s] += sel.shape[0]
    psd_by_stage = {STAGES[s]: psd_sum[s] / psd_n[s] for s in range(len(STAGES))}
    all_y = np.concatenate(labels)
    counts = {s: int((all_y == i).sum()) for i, s in enumerate(STAGES)}

    plot_stage_counts(counts)
    plot_spectra(psd_by_stage, freqs)
    example = index.night_id.iloc[0]
    x_path, y_path = night_arrays(example)
    ex_y = np.load(y_path).astype(np.int64)
    plot_examples(np.load(x_path), ex_y, fs)
    plot_hypnogram(ex_y, example)
    prob = plot_transitions(transition_matrix(labels))

    stats = {
        "nights": len(index),
        "subjects": int(index.subject.nunique()),
        "stage_counts": counts,
        "age_range": [int(index.age.min()), int(index.age.max())],
        "age_median": float(index.age.median()),
        "sex_counts_subjects": index.drop_duplicates("subject").sex.value_counts().to_dict(),
        "transition_probabilities": pd.DataFrame(prob, STAGES, STAGES).round(3).to_dict(),
        "stay_probability": {s: float(prob[i, i]) for i, s in enumerate(STAGES)},
        "stage_share_by_split": index.groupby("split")[[f"n_{s}" for s in STAGES]]
        .sum()
        .pipe(lambda d: d.div(d.sum(axis=1), axis=0))
        .round(4)
        .to_dict(orient="index"),
    }
    (PATHS.reports / "eda.json").write_text(json.dumps(stats, indent=2))
    log.info("EEG EDA written to %s", PATHS.reports)
    return stats
