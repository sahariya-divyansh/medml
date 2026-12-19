"""Stage 7 - figures and a results page for the MRI project (``reports/mri/RESULTS.md``)."""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.core.plotting import SERIES, TEXT_MUTED, save
from medml.core.reporting import ci, funnel_table, md_table, plot_history, read_json
from medml.mri.config import REGIONS, MRIConfig
from medml.mri.download import dataset_root
from medml.mri.preprocess import Geometry, index_path, labels_to_regions, load_volume
from medml.mri.train import predict_slices, run_dir

log = get_logger(__name__)

PATHS = ProjectPaths("mri")
REGION_NAMES = {"WT": "whole tumour", "TC": "tumour core", "ET": "enhancing tumour"}
# Wang et al. 2017 (arXiv:1709.00382), cascaded anisotropic 3D CNNs, BraTS 2017 test set.
LITERATURE = {"WT": 0.874, "TC": 0.775, "ET": 0.783}


def plot_dice_distribution(per_scan: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    rng = np.random.default_rng(0)
    for i, r in enumerate(REGIONS):
        d = per_scan[f"dice_{r}"].to_numpy()
        ax.scatter(
            d, i + rng.uniform(-0.18, 0.18, d.size), s=10, color=SERIES[i], alpha=0.6, linewidths=0
        )
        ax.plot([np.median(d)] * 2, [i - 0.3, i + 0.3], color=SERIES[i], linewidth=2.2)
        ax.text(
            1.02,
            i,
            f"median {np.median(d):.3f}",
            va="center",
            fontsize=8,
            color=TEXT_MUTED,
            transform=ax.get_yaxis_transform(),
        )
    ax.set_yticks(range(3), [f"{REGION_NAMES[r]} ({r})" for r in REGIONS])
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Dice per test scan (full resolution)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Per-scan Dice, {len(per_scan)} test scans")
    save(fig, PATHS.reports / "figures" / "dice_per_scan.png")


def plot_volume_agreement(per_scan: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    hi = float(per_scan[["volume_ml_WT", "pred_volume_ml_WT"]].to_numpy().max()) * 1.05
    ax.plot([0, hi], [0, hi], color=TEXT_MUTED, linewidth=0.8, linestyle="--")
    ax.scatter(
        per_scan.volume_ml_WT, per_scan.pred_volume_ml_WT, s=14, color=SERIES[0], linewidths=0
    )
    r = np.corrcoef(per_scan.volume_ml_WT, per_scan.pred_volume_ml_WT)[0, 1]
    ax.set_xlabel("expert whole-tumour volume (ml)")
    ax.set_ylabel("predicted volume (ml)")
    ax.set_title(f"Tumour volume agreement (r = {r:.3f})")
    save(fig, PATHS.reports / "figures" / "volume_agreement.png")


def plot_examples(per_scan: pd.DataFrame, cfg: MRIConfig) -> None:
    """Best, median and worst test scans (by WT Dice): FLAIR with expert vs model outline."""
    import torch

    from medml.core.training import load_checkpoint
    from medml.mri.model import build_model
    from medml.mri.preprocess import regions_to_labels, slice_paths, to_original_space

    ranked = per_scan.sort_values("dice_WT")
    picks = {
        "worst": ranked.iloc[0],
        "median": ranked.iloc[len(ranked) // 2],
        "best": ranked.iloc[-1],
    }
    index = pd.read_parquet(index_path()).set_index("case")
    model = build_model(cfg.model)
    model.load_state_dict(load_checkpoint(run_dir(cfg) / "best.pt")["model"])
    root = dataset_root()
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.8))
    for ax, (tag, row) in zip(axes, picks.items(), strict=True):
        case = row.case
        x, y = load_volume(
            root / "imagesTr" / f"{case}.nii.gz", root / "labelsTr" / f"{case}.nii.gz"
        )
        assert y is not None
        g = Geometry.from_json(index.loc[case, "geometry"])
        probs = predict_slices(
            model, np.load(slice_paths(case)[0], mmap_mode="r"), torch.device("cpu"), tta=True
        )
        pred = labels_to_regions(regions_to_labels(to_original_space(probs, g) > 0.5))
        target = labels_to_regions(y)
        z = int(np.argmax(target[0].sum(axis=(0, 1))))
        ax.imshow(np.rot90(x[:, :, z, 0]), cmap="gray")
        ax.contour(np.rot90(target[0, :, :, z]), levels=[0.5], colors=[SERIES[0]], linewidths=1.4)
        ax.contour(
            np.rot90(pred[0, :, :, z]),
            levels=[0.5],
            colors=[SERIES[1]],
            linewidths=1.4,
            linestyles="--",
        )
        ax.set_title(f"{tag}: {case}, WT Dice {row.dice_WT:.3f}", loc="center", fontsize=9)
        ax.axis("off")
    handles = [
        Line2D([], [], color=SERIES[0], label="expert (WT)"),
        Line2D([], [], color=SERIES[1], linestyle="--", label="model (WT)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    save(fig, PATHS.reports / "figures" / "examples_test.png")


def report(cfg: MRIConfig) -> dict[str, Any]:
    PATHS.ensure()
    out = run_dir(cfg)
    main = read_json(out / "metrics_test.json")
    if main is None:
        raise FileNotFoundError(f"no evaluation found in {out}; run `medml mri evaluate` first")
    base = read_json(PATHS.artifacts / "baseline_flair_threshold" / "metrics_test.json")
    run = read_json(out / "run.json") or {}
    history = read_json(out / "history.json") or []
    quality = read_json(PATHS.reports / "data_quality.json") or {}
    splits = read_json(PATHS.reports / "splits.json") or {}
    per_scan = pd.read_csv(out / "per_scan_test.csv")

    plot_dice_distribution(per_scan)
    plot_volume_agreement(per_scan)
    plot_examples(per_scan, cfg)
    if history:
        plot_history(
            history,
            "val_mean_dice",
            "mean Dice (16 scans, 128 px)",
            PATHS.reports / "figures" / "training_curves.png",
        )

    summary = {
        "model": "2D U-Net",
        "parameters": run.get("parameters"),
        "best_epoch": run.get("best_epoch"),
        "train_minutes": round(run.get("train_seconds", 0) / 60, 1),
        "test": main,
        "baseline_test": base,
        "literature_reference": LITERATURE,
    }
    (PATHS.reports / "metrics.json").write_text(json.dumps(summary, indent=2))

    rows = []
    for r in REGIONS:
        m = main[r]
        rows.append(
            [
                f"{REGION_NAMES[r]} ({r})",
                ci(m["dice_mean"]),
                f"{m['dice_median']:.3f}",
                "n/a" if np.isnan(m["hd95_median_mm"]) else f"{m['hd95_median_mm']:.1f}",
                f"{m['ceiling_dice_mean']:.3f}",
                ci(base[r]["dice_mean"]) if base and r in base else "not attempted",
                f"{LITERATURE[r]:.3f}",
            ]
        )
    hd95_note = ", ".join(f"{r} {main[r]['hd95_undefined_scans']}" for r in REGIONS)
    split_rows = [
        [k, splits[k]["scans"], f"{splits[k]['slices']:,}", f"{splits[k]['tumour_slices']:,}"]
        for k in ("train", "val", "test")
        if k in splits
    ]
    md = f"""# MRI results - brain tumour segmentation (MSD Task01 / BraTS)

*Generated by `medml mri report` from the artifacts of run `{cfg.train.run_name}`.*

## Headline ({main["n_scans"]} held-out test scans, scored at full 240 x 240 x 155 resolution)

{
        md_table(
            [
                "Region",
                "Mean Dice (95% CI)",
                "Median Dice",
                "Median HD95 (mm)",
                "128 px ceiling",
                "FLAIR-threshold baseline",
                "Wang et al. 2017*",
            ],
            rows,
        )
    }

Mean Dice over the three regions: **{ci(main["mean_dice"])}**. Test-time augmentation:
{"left-right flip" if main.get("tta") else "none"}. Confidence intervals: 1,000 bootstrap
resamples of the test scans. HD95 is undefined when exactly one of prediction and label is
empty; scans left out of the HD95 median for that reason: {hd95_note}.

*Reference only: cascaded anisotropic 3D CNNs with multi-view fusion, trained on GPU at full
resolution and scored on the BraTS 2017 test set (arXiv:1709.00382), not on this split. The
"128 px ceiling" column is the Dice the expert labels themselves reach after the same down- and
up-sampling as the model, i.e. the best this resolution allows.

![per-scan Dice](figures/dice_per_scan.png)

![examples](figures/examples_test.png)

![volume agreement](figures/volume_agreement.png)

## Training

Best epoch {run.get("best_epoch")} of {run.get("epochs_run")} ({run.get("stopped")}),
{summary["train_minutes"]} min on `{run.get("device")}` (torch threads: {run.get("torch_threads")}),
{cfg.sampling.slices_per_epoch:,} slices per epoch ({cfg.sampling.tumour_fraction:.0%} with tumour).

![training curves](figures/training_curves.png)

## Data

{md_table(["Split", "Scans", "Slices kept", "Slices with tumour"], split_rows)}

{funnel_table(quality)}
"""
    (PATHS.reports / "RESULTS.md").write_text(md)
    log.info("wrote %s", PATHS.reports / "RESULTS.md")
    return summary
