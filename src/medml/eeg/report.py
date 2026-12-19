"""Stage 7 - figures and a results page for the EEG project (``reports/eeg/RESULTS.md``)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.core.plotting import SEQUENTIAL, SERIES, TEXT, save
from medml.core.reporting import ci, funnel_table, md_table, plot_history, read_json
from medml.eeg.clean import STAGES
from medml.eeg.config import EEGConfig
from medml.eeg.preprocess import night_arrays
from medml.eeg.train import run_dir

log = get_logger(__name__)

PATHS = ProjectPaths("eeg")
# Phan et al. 2022 (SleepTransformer), Table I: Sleep-EDF-78, Fpz-Cz, 10-fold CV.
LITERATURE = [
    ("SleepEEGNet (Mousavi et al. 2019)", 80.0, 0.730, 73.6),
    ("AttnSleep (Eldele et al. 2021)", 81.3, 0.74, 75.1),
    ("SleepTransformer (Phan et al. 2022)", 81.4, 0.743, 74.3),
    ("SeqSleepNet (Phan et al. 2019)", 82.6, 0.760, 76.4),
    ("XSleepNet2 (Phan et al. 2021)", 84.0, 0.778, 77.9),
]


def plot_confusion(cm: np.ndarray, title: str, path_name: str) -> None:
    norm = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    im = ax.imshow(norm, cmap=SEQUENTIAL, vmin=0, vmax=1)
    ax.set_xticks(range(5), STAGES)
    ax.set_yticks(range(5), STAGES)
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(
                j,
                i,
                f"{norm[i, j]:.2f}\n{cm[i, j]:,}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if norm[i, j] > 0.6 else TEXT,
            )
    ax.set_xlabel("predicted")
    ax.set_ylabel("scored by technician")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, label="share of row")
    save(fig, PATHS.reports / "figures" / path_name)


def plot_hypnograms(night: str, cfg: EEGConfig) -> None:
    out = run_dir(cfg)
    y = np.load(night_arrays(night)[1]).astype(int)
    pred = np.load(out / f"probs_{night}.npy").argmax(1)
    order = [0, 4, 1, 2, 3]
    level = {s: r for r, s in enumerate(order)}
    hours = np.arange(y.size) * 30 / 3600
    fig, axes = plt.subplots(2, 1, figsize=(9, 3.6), sharex=True, sharey=True)
    for ax, seq, name, color in (
        (axes[0], y, "technician", SERIES[0]),
        (axes[1], pred, "model", SERIES[1]),
    ):
        vals = np.array([level.get(int(v), np.nan) for v in seq], dtype=float)
        ax.step(hours, vals, where="post", color=color, linewidth=1.0)
        ax.set_yticks(range(5), [STAGES[s] for s in order])
        ax.set_ylabel(name)
    axes[0].invert_yaxis()
    keep = y >= 0
    acc = float(np.mean(y[keep] == pred[keep]))
    axes[0].set_title(f"Test night {night}: technician vs model (agreement {acc:.1%})")
    axes[1].set_xlabel("hours")
    save(fig, PATHS.reports / "figures" / "hypnogram_test.png")


def plot_per_class_f1(models: dict[str, dict[str, Any]]) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    width = 0.8 / len(models)
    x = np.arange(len(STAGES))
    for i, (name, rep) in enumerate(models.items()):
        vals = [rep["per_class"][s]["f1"] for s in STAGES]
        ax.bar(
            x + (i - (len(models) - 1) / 2) * width, vals, width * 0.92, color=SERIES[i], label=name
        )
    ax.set_xticks(x, STAGES)
    ax.set_ylim(0, 1)
    ax.set_ylabel("F1 (test subjects)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
    save(fig, PATHS.reports / "figures" / "per_class_f1.png")


def report(cfg: EEGConfig) -> dict[str, Any]:
    PATHS.ensure()
    out = run_dir(cfg)
    main = read_json(out / "metrics_test.json")
    if main is None:
        raise FileNotFoundError(f"no evaluation found in {out}; run `medml eeg evaluate` first")
    ablation = read_json(PATHS.artifacts / "cnn_only" / "metrics_test.json")
    baselines = read_json(PATHS.artifacts / "baseline_gbm" / "metrics_test.json") or {}
    run = read_json(out / "run.json") or {}
    history = read_json(out / "history.json") or []
    quality = read_json(PATHS.reports / "data_quality.json") or {}
    splits = read_json(PATHS.reports / "splits.json") or {}

    models: dict[str, dict[str, Any]] = {}
    if "gbm_epoch_only" in baselines:
        models["Spectral features + GBM"] = baselines["gbm_epoch_only"]
    if "gbm_context" in baselines:
        models["Spectral features + GBM, +/-2 epochs"] = baselines["gbm_context"]
    if ablation:
        models["CNN, single epoch"] = ablation
    models["CNN + BiLSTM (20 epochs)"] = main

    plot_confusion(
        np.asarray(main["confusion_matrix"]), "CNN + BiLSTM, test subjects", "confusion_matrix.png"
    )
    best_night = max(main["per_night_accuracy"], key=lambda k: main["per_night_accuracy"][k])
    nights = sorted(main["per_night_accuracy"], key=lambda k: main["per_night_accuracy"][k])
    median_night = nights[len(nights) // 2]
    plot_hypnograms(median_night, cfg)
    plot_per_class_f1(models)
    if history:
        plot_history(
            history, "val_macro_f1", "macro-F1", PATHS.reports / "figures" / "training_curves.png"
        )

    summary = {
        "model": cfg.model.kind,
        "parameters": run.get("parameters"),
        "best_epoch": run.get("best_epoch"),
        "train_minutes": round(run.get("train_seconds", 0) / 60, 1),
        "test": main,
        "comparison": {
            k: {m: v[m] for m in ("accuracy", "macro_f1", "cohen_kappa")} for k, v in models.items()
        },
        "literature_sleep_edf_78": LITERATURE,
    }
    (PATHS.reports / "metrics.json").write_text(json.dumps(summary, indent=2))

    rows = [
        [
            name,
            ci(r["accuracy"]),
            ci(r["macro_f1"]),
            ci(r["cohen_kappa"]),
            f"{r['per_class']['N1']['f1']:.3f}",
        ]
        for name, r in models.items()
    ]
    per_class = [
        [s, f"{v['support']:,}", f"{v['precision']:.3f}", f"{v['recall']:.3f}", f"{v['f1']:.3f}"]
        for s, v in main["per_class"].items()
    ]
    lit = [[n, f"{a / 100:.3f}", f"{m / 100:.3f}", f"{k:.3f}"] for n, a, k, m in LITERATURE]
    test_split = splits.get("summary", {}).get("test", {})
    md = f"""# EEG results - Sleep-EDF-78 sleep staging (Fpz-Cz)

*Generated by `medml eeg report` from the artifacts of run `{cfg.train.run_name}`.*

## Headline (held-out test subjects)

{test_split.get("subjects", "?")} subjects / {test_split.get("nights", "?")} nights /
{main["n"]:,} scored 30 s epochs, none of them seen during training or model selection.
Confidence intervals resample **subjects**, not epochs.

{md_table(["Model", "Accuracy", "Macro-F1", "Cohen's kappa", "N1 F1"], rows)}

![per-class F1](figures/per_class_f1.png)

Published results on Sleep-EDF-78 with the same channel (Fpz-Cz), as tabulated by Phan et al.
(2022, Table I). They use 10-fold cross-validation over all 78 subjects rather than one held-out
split, so they are a reference point, not a like-for-like comparison:

{md_table(["Model", "Accuracy", "Macro-F1", "Cohen's kappa"], lit)}

## Per stage (CNN + BiLSTM, test subjects)

{md_table(["Stage", "Epochs", "Precision", "Recall", "F1"], per_class)}

![confusion matrix](figures/confusion_matrix.png)

![hypnogram](figures/hypnogram_test.png)

Best test night: {best_night} ({main["per_night_accuracy"][best_night]:.1%} agreement); the
figure shows the median night.

## Training

Best epoch {run.get("best_epoch")} of {run.get("epochs_run")} ({run.get("stopped")}),
{summary["train_minutes"]} min on `{run.get("device")}` (torch threads: {run.get("torch_threads")}).

![training curves](figures/training_curves.png)

## Data

{funnel_table(quality)}
"""
    (PATHS.reports / "RESULTS.md").write_text(md)
    log.info("wrote %s", PATHS.reports / "RESULTS.md")
    return summary
