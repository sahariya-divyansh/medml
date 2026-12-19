"""Classical baseline: FLAIR hyper-intensity thresholding for the whole tumour.

Oedema and tumour are bright on FLAIR, so the simplest possible segmenter is
"z-scored FLAIR above a threshold", optionally keeping only the largest connected
component. The threshold and the post-processing are tuned on the validation scans and
then applied once to the test scans at full resolution. It only addresses WT: the tumour
core and enhancing regions need the other modalities and are not attempted.

This gives the U-Net a floor to beat and shows how much of the problem is plain
intensity.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy import ndimage

from medml.core.logging import get_logger
from medml.core.metrics import dice, mean_ci
from medml.core.paths import ProjectPaths
from medml.mri.config import MRIConfig
from medml.mri.download import dataset_root
from medml.mri.preprocess import load_volume, normalise
from medml.mri.train import SliceStore

log = get_logger(__name__)

PATHS = ProjectPaths("mri")
THRESHOLDS = np.round(np.arange(1.0, 3.01, 0.25), 2)


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, labels, index=range(1, n + 1))
    return labels == (int(np.argmax(sizes)) + 1)


def segment(flair_z: np.ndarray, threshold: float, keep_largest: bool) -> np.ndarray:
    mask = flair_z > threshold
    return largest_component(mask) if keep_largest else mask


def run_baseline(cfg: MRIConfig) -> dict[str, Any]:
    del cfg
    val = SliceStore("val")
    grid = {}
    for keep in (False, True):
        for th in THRESHOLDS:
            scores = []
            for case in val.cases.case:
                flair = np.asarray(val.images(case)[:, 0], dtype=np.float32)
                scores.append(dice(segment(flair, th, keep), val.labels(case) > 0))
            grid[(float(th), keep)] = float(np.mean(scores))
    (best_th, best_keep), best = max(grid.items(), key=lambda kv: kv[1])
    log.info(
        "best on val: threshold %.2f, largest component %s (WT Dice %.3f)", best_th, best_keep, best
    )

    test = SliceStore("test")
    root = dataset_root()
    scores = []
    for case in test.cases.case:
        x, y = load_volume(
            root / "imagesTr" / f"{case}.nii.gz", root / "labelsTr" / f"{case}.nii.gz"
        )
        assert y is not None
        brain = (x != 0).any(axis=-1)
        flair_z = normalise(x[..., :1], brain)[..., 0]
        scores.append(dice(segment(flair_z, best_th, best_keep), y > 0))
    d = np.asarray(scores)
    report: dict[str, Any] = {
        "model": "FLAIR z-score threshold",
        "threshold": best_th,
        "keep_largest_component": best_keep,
        "val_grid": {f"{k[0]}|{k[1]}": v for k, v in grid.items()},
        "WT": {
            "dice_mean": mean_ci(d).as_dict(),
            "dice_median": float(np.median(d)),
        },
        "n_scans": len(d),
    }
    out = PATHS.artifacts / "baseline_flair_threshold"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics_test.json").write_text(json.dumps(report, indent=2))
    log.info("baseline test WT Dice %s", report["WT"]["dice_mean"])
    return report
