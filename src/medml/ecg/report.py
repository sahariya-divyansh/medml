"""Stage 7 - figures and a results page for the ECG project (``reports/ecg/RESULTS.md``)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.core.plotting import SERIES, TEXT, TEXT_MUTED, save
from medml.core.reporting import ci, funnel_table, md_table, plot_history, read_json
from medml.ecg.config import ECGConfig
from medml.ecg.labels import SUPERCLASS_NAMES
from medml.ecg.preprocess import load_split
from medml.ecg.train import run_dir

log = get_logger(__name__)

PATHS = ProjectPaths("ecg")
# Strodthoff et al. (2020), Table II, super-diagnostic macro AUROC on the same fold-10 test set.
PAPER_AUROC = {
    "resnet1d_wang": 0.930,
    "xresnet1d101": 0.928,
    "inception1d": 0.921,
    "Wavelet+NN": 0.874,
    "ensemble": 0.934,
}


def plot_roc(y: np.ndarray, p: np.ndarray, labels: list[str], metrics: dict[str, Any]) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.plot([0, 1], [0, 1], color=TEXT_MUTED, linewidth=0.8, linestyle="--")
    for j, name in enumerate(labels):
        fpr, tpr, _ = roc_curve(y[:, j], p[:, j])
        auc = metrics["per_label"][name]["auroc"]
        ax.plot(fpr, tpr, color=SERIES[j], linewidth=1.6, label=f"{name}  AUROC {auc:.3f}")
    ax.set_xlabel("false positive rate (1 - specificity)")
    ax.set_ylabel("true positive rate (sensitivity)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right")
    ax.set_title("ROC per class - test fold")
    save(fig, PATHS.reports / "figures" / "roc_test.png")


def plot_comparison(rows: list[tuple[str, dict[str, float] | None, float | None]]) -> None:
    """Our models (point + 95% CI) next to the published numbers (hollow markers)."""
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(rows) + 0.9))
    for i, (_name, est, paper) in enumerate(rows):
        # A row with both markers splits them vertically so the labels never collide.
        shift = 0.17 if est and paper else 0.0
        if est:
            y = i - shift
            ax.errorbar(
                est["value"],
                y,
                xerr=[[est["value"] - est["ci_low"]], [est["ci_high"] - est["value"]]],
                fmt="o",
                color=SERIES[0],
                markersize=6,
                capsize=3,
                linewidth=1.4,
            )
            ax.text(
                est["ci_high"] + 0.003,
                y,
                f"{est['value']:.3f}",
                va="center",
                fontsize=8,
                color=TEXT,
            )
        if paper:
            y = i + shift
            ax.plot(
                paper,
                y,
                "o",
                markerfacecolor="white",
                markeredgecolor=SERIES[1],
                markersize=6,
                markeredgewidth=1.5,
            )
            ax.text(paper + 0.003, y, f"{paper:.3f}", va="center", fontsize=8, color=TEXT_MUTED)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("macro AUROC, test fold 10")
    ax.grid(axis="y", visible=False)
    ax.plot([], [], "o", color=SERIES[0], label="this repo (95% bootstrap CI)")
    ax.plot(
        [],
        [],
        "o",
        markerfacecolor="white",
        markeredgecolor=SERIES[1],
        label="reported by Strodthoff et al. 2020",
    )
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
    save(fig, PATHS.reports / "figures" / "model_comparison.png")


def report(cfg: ECGConfig) -> dict[str, Any]:
    PATHS.ensure()
    out = run_dir(cfg)
    nn_metrics = read_json(out / "metrics_test.json")
    base = read_json(PATHS.artifacts / "baseline_gbm" / "metrics_test.json")
    run = read_json(out / "run.json") or {}
    history = read_json(out / "history.json") or []
    quality = read_json(PATHS.reports / "data_quality.json") or {}
    eda = read_json(PATHS.reports / "eda.json") or {}
    if nn_metrics is None:
        raise FileNotFoundError(f"no evaluation found in {out}; run `medml ecg evaluate` first")

    labels = list(nn_metrics["per_label"])
    _, y_test, _ = load_split(cfg, "test")
    p_test = np.load(out / "probs_test.npy")
    plot_roc(y_test.astype(int), p_test, labels, nn_metrics)
    if history:
        plot_history(
            history,
            "val_macro_auroc",
            "macro AUROC",
            PATHS.reports / "figures" / "training_curves.png",
        )
    plot_comparison(
        [
            ("Features + gradient boosting", base["macro_auroc"] if base else None, None),
            ("Wavelet + shallow NN", None, PAPER_AUROC["Wavelet+NN"]),
            (
                f"ResNet1d (Wang) - {cfg.model.arch}",
                nn_metrics["macro_auroc"],
                PAPER_AUROC["resnet1d_wang"],
            ),
            ("xresnet1d101", None, PAPER_AUROC["xresnet1d101"]),
            ("inception1d", None, PAPER_AUROC["inception1d"]),
            ("Ensemble of all 7 models", None, PAPER_AUROC["ensemble"]),
        ]
    )

    summary = {
        "task": cfg.data.task,
        "model": cfg.model.arch,
        "parameters": run.get("parameters"),
        "best_epoch": run.get("best_epoch"),
        "train_minutes": round(run.get("train_seconds", 0) / 60, 1),
        "test": nn_metrics,
        "baseline_test": base,
        "paper_reference_auroc": PAPER_AUROC,
    }
    (PATHS.reports / "metrics.json").write_text(json.dumps(summary, indent=2))

    per_label_rows = [
        [
            f"{n} - {SUPERCLASS_NAMES.get(n, n)}",
            m["support"],
            f"{m['auroc']:.3f}",
            f"{m['auprc']:.3f}",
            f"{m['precision']:.3f}",
            f"{m['recall']:.3f}",
            f"{m['specificity']:.3f}" if m.get("specificity") is not None else "n/a",
            f"{m['f1']:.3f}",
            f"{m['threshold']:.2f}",
        ]
        for n, m in nn_metrics["per_label"].items()
    ]
    subgroup_rows = [
        [
            kind,
            group,
            f"{v['n']:,}",
            ci({"value": v["macro_auroc"], **v}) if "ci_low" in v else f"{v['macro_auroc']:.3f}",
        ]
        for kind, groups in nn_metrics["subgroups"].items()
        for group, v in groups.items()
    ]
    prevalence = eda.get("prevalence_by_split", {})
    prevalence_rows = [
        [split, *(f"{shares.get(label, 0):.1%}" for label in labels)]
        for split, shares in prevalence.items()
    ]
    n_patients = nn_metrics.get("n_groups")
    resampled = (
        f"{n_patients:,} test patients" if n_patients else f"{nn_metrics['n']:,} test records"
    )
    budget = f"{cfg.train.max_minutes:g} min" if cfg.train.max_minutes else "no time cap"
    md = f"""# ECG results - PTB-XL, {cfg.data.task} task

*Generated by `medml ecg report` from the artifacts of run `{cfg.train.run_name}`.*

## Headline (test fold 10, {nn_metrics["n"]:,} records, never used for training or selection)

Confidence intervals: 1,000 bootstrap resamples of the {resampled}.

{
        md_table(
            ["Model", "Macro AUROC (95% CI)", "Macro F1 (95% CI)", "Macro AUPRC"],
            [
                [
                    "Features + gradient boosting",
                    ci(base["macro_auroc"]) if base else "n/a",
                    ci(base["macro_f1"]) if base else "n/a",
                    f"{base['macro_auprc']:.3f}" if base else "n/a",
                ],
                [
                    f"ResNet1d ({cfg.model.arch}, {run.get('parameters', 0):,} params)",
                    ci(nn_metrics["macro_auroc"]),
                    ci(nn_metrics["macro_f1"]),
                    f"{nn_metrics['macro_auprc']:.3f}",
                ],
            ],
        )
    }

Published macro AUROC on the same test fold (Strodthoff et al., 2020, Table II):
resnet1d_wang {PAPER_AUROC["resnet1d_wang"]:.3f}, xresnet1d101 {PAPER_AUROC["xresnet1d101"]:.3f},
inception1d {PAPER_AUROC["inception1d"]:.3f}, Wavelet+NN {PAPER_AUROC["Wavelet+NN"]:.3f}, and
an ensemble of all their models {PAPER_AUROC["ensemble"]:.3f}. The split is the same; the
training budget is not (this run: {budget} on `{run.get("device")}`). F1 here
uses thresholds tuned on the validation fold, while the paper's F-max picks the best
threshold on the test set itself, so only AUROC is directly comparable.

![model comparison](figures/model_comparison.png)

## Per class (ResNet1d, test fold)

{
        md_table(
            [
                "Class",
                "Support",
                "AUROC",
                "AUPRC",
                "Precision",
                "Recall (sensitivity)",
                "Specificity",
                "F1",
                "Threshold",
            ],
            per_label_rows,
        )
    }

![ROC](figures/roc_test.png)

## Subgroups (macro AUROC, test fold)

{md_table(["Attribute", "Group", "Records", "Macro AUROC (95% CI)"], subgroup_rows)}

When two groups' intervals do not overlap, the gap between them is unlikely to be sampling
noise (overlapping intervals, on the other hand, do not prove the groups are equal).

## Training

Best epoch {run.get("best_epoch")} of {run.get("epochs_run")} ({run.get("stopped")}),
{summary["train_minutes"]} min on `{run.get("device")}` (torch threads: {run.get("torch_threads")}).

![training curves](figures/training_curves.png)

## Data

{funnel_table(quality)}

Label prevalence by split (the official folds are stratified, so these should match):

{md_table(["Split", *labels], prevalence_rows)}
"""
    (PATHS.reports / "RESULTS.md").write_text(md)
    log.info("wrote %s", PATHS.reports / "RESULTS.md")
    return summary
