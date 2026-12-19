"""Stage 4 - exploratory data analysis for MSD Task01_BrainTumour.

Figures in ``reports/mri/figures`` and statistics in ``reports/mri/eda.json``:

* one scan's four modalities with the expert label outlined - what each sequence shows
  (oedema is bright on FLAIR/T2, enhancing tumour on post-contrast T1);
* tumour volumes per region -> strong size variation, so a size-robust loss (Dice);
* intensity histograms before and after normalisation -> raw MRI intensities are not
  comparable between scans, z-scoring inside the brain makes them so;
* where tumours occur (frequency map over training scans).
"""

from __future__ import annotations

import json
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.core.plotting import SEQUENTIAL, SERIES, TEXT_MUTED, save
from medml.mri.clean import cases_path
from medml.mri.config import MODALITIES, REGIONS
from medml.mri.download import dataset_root
from medml.mri.preprocess import index_path, load_volume, normalise, slice_paths

log = get_logger(__name__)

PATHS = ProjectPaths("mri")
LABEL_NAMES = {1: "oedema", 2: "non-enhancing core", 3: "enhancing tumour"}


def plot_example(case: str) -> None:
    root = dataset_root()
    x, y = load_volume(root / "imagesTr" / f"{case}.nii.gz", root / "labelsTr" / f"{case}.nii.gz")
    assert y is not None
    z = int(np.argmax((y > 0).sum(axis=(0, 1))))
    fig, axes = plt.subplots(1, 5, figsize=(12, 2.9))
    for c, name in enumerate(MODALITIES):
        axes[c].imshow(np.rot90(x[:, :, z, c]), cmap="gray")
        axes[c].set_title(name, loc="center")
    axes[4].imshow(np.rot90(x[:, :, z, 0]), cmap="gray")
    for lab, color in zip((1, 2, 3), SERIES[:3], strict=True):
        axes[4].contour(np.rot90(y[:, :, z] == lab), levels=[0.5], colors=[color], linewidths=1.2)
    axes[4].set_title("FLAIR + expert label", loc="center")
    for ax in axes:
        ax.axis("off")
    handles = [Line2D([], [], color=SERIES[i], label=LABEL_NAMES[i + 1]) for i in range(3)]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(
        f"{case}, axial slice {z} (largest tumour cross-section)",
        x=0.01,
        ha="left",
        fontweight="bold",
    )
    save(fig, PATHS.reports / "figures" / "eda_example_scan.png")


def plot_volumes(cases: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 2.8))
    data = [cases[f"{r.lower()}_ml"].to_numpy() for r in REGIONS]
    parts = ax.boxplot(
        data,
        vert=False,
        widths=0.5,
        patch_artist=True,
        showfliers=True,
        flierprops={"markersize": 3, "markeredgecolor": TEXT_MUTED},
    )
    for patch, color in zip(parts["boxes"], SERIES[:3], strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    for med in parts["medians"]:
        med.set_color("white")
    ax.set_yticks([1, 2, 3], ["whole tumour (WT)", "tumour core (TC)", "enhancing (ET)"])
    ax.set_xlabel("volume (ml)")
    ax.grid(axis="y", visible=False)
    ax.set_title("Tumour volume per scan (n = 484)")
    save(fig, PATHS.reports / "figures" / "eda_tumour_volumes.png")


def plot_normalisation(cases: list[str]) -> None:
    root = dataset_root()
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    for i, case in enumerate(cases):
        x, _ = load_volume(root / "imagesTr" / f"{case}.nii.gz", None)
        brain = (x != 0).any(axis=-1)
        raw = x[..., 0][brain]
        z = normalise(x[..., :1], brain)[..., 0][brain]
        color = SERIES[i % 3] if i < 3 else TEXT_MUTED
        axes[0].hist(raw, bins=120, histtype="step", density=True, color=color, linewidth=1.0)
        axes[1].hist(
            z,
            bins=120,
            histtype="step",
            density=True,
            color=color,
            linewidth=1.0,
            label=case if i < 3 else None,
        )
    axes[0].set_title("FLAIR inside the brain - raw")
    axes[0].set_xlabel("scanner intensity (arbitrary units)")
    axes[1].set_title("after per-scan z-scoring")
    axes[1].set_xlabel("z-score")
    axes[1].set_xlim(-4, 5)
    axes[1].legend()
    for ax in axes:
        ax.set_yticks([])
    save(fig, PATHS.reports / "figures" / "eda_intensity_normalisation.png")


def plot_tumour_map(index: pd.DataFrame) -> None:
    train = index[index.split == "train"]
    acc = None
    for case in train.case:
        lab = np.load(slice_paths(case)[1])
        wt = (lab > 0).any(axis=0).astype(np.float32)
        acc = wt if acc is None else acc + wt
    assert acc is not None
    fig, ax = plt.subplots(figsize=(3.8, 3.6))
    im = ax.imshow(np.rot90(acc / len(train)), cmap=SEQUENTIAL, vmin=0)
    ax.axis("off")
    ax.set_title("Where tumours are (WT, axial projection)", loc="center")
    fig.colorbar(im, ax=ax, fraction=0.046, label="fraction of training scans")
    save(fig, PATHS.reports / "figures" / "eda_tumour_frequency.png")


def run_eda(cfg: Any = None) -> dict[str, Any]:
    del cfg
    PATHS.ensure()
    cases = pd.read_parquet(cases_path())
    index = pd.read_parquet(index_path())
    plot_example("BRATS_001")
    plot_volumes(cases)
    rng = np.random.default_rng(0)
    plot_normalisation(sorted(rng.choice(cases.case, 8, replace=False)))
    plot_tumour_map(index)
    stats = {
        "scans": len(cases),
        "volume_ml": {r: cases[f"{r.lower()}_ml"].describe().round(2).to_dict() for r in REGIONS},
        "brain_ml_median": float(cases.brain_ml.median()),
        "flair_p99_range": [float(cases.FLAIR_p99.min()), float(cases.FLAIR_p99.max())],
        "slices_kept": int(index.n_slices.sum()),
        "tumour_slice_fraction": float(index.n_tumour_slices.sum() / index.n_slices.sum()),
        "tumour_voxel_fraction_of_brain": float((cases.wt_ml / cases.brain_ml).median()),
    }
    (PATHS.reports / "eda.json").write_text(json.dumps(stats, indent=2))
    log.info("MRI EDA written to %s", PATHS.reports)
    return stats
