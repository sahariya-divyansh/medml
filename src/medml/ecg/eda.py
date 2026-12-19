"""Stage 4 - exploratory data analysis for PTB-XL.

Produces the figures in ``reports/ecg/figures`` and ``reports/ecg/eda.json``. The questions
it answers, and why they matter for modelling:

* How imbalanced are the labels, and how often do they co-occur? -> multi-label loss,
  per-label thresholds, macro-averaged metrics.
* Is the official split balanced? -> label prevalence per split should match.
* What do the demographics look like? -> subgroup evaluation by age and sex.
* What do the signals look like after decoding? -> sanity check of units and lead order.
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.core.plotting import SEQUENTIAL, SERIES, TEXT, save
from medml.ecg.clean import LEADS, records_path, signals_path
from medml.ecg.config import ECGConfig
from medml.ecg.labels import SUPERCLASS_NAMES, SUPERCLASSES

log = get_logger(__name__)

PATHS = ProjectPaths("ecg")


def label_matrix(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {c: table.labels_superdiagnostic.map(lambda ls, c=c: c in ls) for c in SUPERCLASSES}
    )


def plot_label_counts(m: pd.DataFrame) -> None:
    counts = m.sum().sort_values()
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.barh(
        [f"{SUPERCLASS_NAMES[c]} ({c})" for c in counts.index],
        counts.to_numpy(),
        color=SERIES[0],
        height=0.6,
    )
    for i, v in enumerate(counts.values):
        ax.text(v + 150, i, f"{v:,} ({v / len(m):.0%})", va="center", fontsize=8, color=TEXT)
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_xlabel("records")
    ax.grid(axis="y", visible=False)
    ax.set_title("Diagnostic super-classes (a record can have several)")
    save(fig, PATHS.reports / "figures" / "eda_label_counts.png")


def plot_cooccurrence(m: pd.DataFrame) -> np.ndarray:
    x = m.to_numpy().astype(int)
    co = x.T @ x
    cond = co / np.diag(co)[:, None]  # P(column | row)
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    im = ax.imshow(cond, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(5), SUPERCLASSES)
    ax.set_yticks(range(5), SUPERCLASSES)
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                f"{cond[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if cond[i, j] > 0.6 else TEXT,
            )
    ax.set_xlabel("... also has label")
    ax.set_ylabel("Records with label ...")
    ax.set_title("Label co-occurrence P(column | row)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, PATHS.reports / "figures" / "eda_label_cooccurrence.png")
    return co


def plot_demographics(table: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 2.8))
    bins = list(range(0, 95, 5))
    for i, sex in enumerate(("male", "female")):
        ax.hist(
            table.loc[table.sex == sex, "age"],
            bins=bins,
            histtype="step",
            linewidth=1.8,
            color=SERIES[i],
            label=sex,
        )
    ax.set_xlabel("age (years; >89 recorded as 90)")
    ax.set_ylabel("records")
    ax.legend()
    ax.set_title("Age by sex")
    save(fig, PATHS.reports / "figures" / "eda_age_sex.png")


def plot_example(table: pd.DataFrame, cfg: ECGConfig) -> None:
    signals = np.load(signals_path(cfg.data.sampling_rate), mmap_mode="r")
    fs = cfg.data.sampling_rate
    picks = {
        "NORM": table[table.labels_superdiagnostic.map(lambda ls: list(ls) == ["NORM"])].iloc[0],
        "MI": table[table.labels_superdiagnostic.map(lambda ls: list(ls) == ["MI"])].iloc[0],
    }
    fig, axes = plt.subplots(12, 2, figsize=(9, 9), sharex=True, sharey="row")
    t = np.arange(signals.shape[-1]) / fs
    for col, (name, row) in enumerate(picks.items()):
        x = signals[int(row.row)]
        for lead in range(12):
            ax = axes[lead, col]
            ax.plot(t, x[lead], color=SERIES[col], linewidth=0.8)
            ax.set_yticks([])
            ax.grid(axis="y", visible=False)
            if col == 0:
                ax.set_ylabel(LEADS[lead], rotation=0, ha="right", va="center", fontsize=8)
        axes[0, col].set_title(f"{SUPERCLASS_NAMES[name]} - ecg_id {int(row.ecg_id)}")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(
        "Two decoded 12-lead records (100 Hz, mV)", x=0.01, ha="left", fontweight="bold", color=TEXT
    )
    save(fig, PATHS.reports / "figures" / "eda_example_ecgs.png")


def run_eda(cfg: ECGConfig) -> dict[str, Any]:
    PATHS.ensure()
    table = pd.read_parquet(records_path())
    labelled = table[table.labels_superdiagnostic.str.len() > 0]
    m = label_matrix(labelled)
    plot_label_counts(m)
    co = plot_cooccurrence(m)
    plot_demographics(table)
    plot_example(table, cfg)

    prevalence = m.groupby(labelled.split.to_numpy()).mean().loc[["train", "val", "test"]].round(4)
    stats: dict[str, Any] = {
        "records": len(table),
        "records_with_superclass": len(labelled),
        "labels_per_record": labelled.labels_superdiagnostic.str.len()
        .value_counts()
        .sort_index()
        .to_dict(),
        "prevalence_by_split": prevalence.to_dict(orient="index"),
        "cooccurrence_counts": pd.DataFrame(co, SUPERCLASSES, SUPERCLASSES).to_dict(),
        "age_median": float(table.age.median()),
        "sex_counts": table.sex.value_counts().to_dict(),
        "validated_by_human": int(table.validated_by_human.sum()),
    }
    (PATHS.reports / "eda.json").write_text(json.dumps(stats, indent=2, default=int))
    log.info("ECG EDA written to %s", PATHS.reports)
    return stats
