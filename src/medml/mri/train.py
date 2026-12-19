"""Stages 5-6 - train and evaluate the brain tumour U-Net.

Training draws a fresh random sample of slices every epoch, over-representing slices
with tumour (``sampling.tumour_fraction``), and applies label-preserving augmentation:
left-right flips (the brain is roughly symmetric), small rotations and scalings, and
per-modality intensity scale/shift (scanner variation).

Model selection uses the mean Dice of the three regions on validation scans, computed on
the stacked model-space slices. Final evaluation maps predictions back to the original
240 x 240 x 155 grid and scores them against the original labels: Dice and the 95th
percentile Hausdorff distance (HD95, mm) per region and per scan, with a scan-level
bootstrap for the confidence intervals. It also reports the *resolution ceiling* - the
Dice obtained by sending the ground truth itself through the down- and up-sampling - so
the cost of working at 128 px is visible.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from medml.core.config import dump_config
from medml.core.logging import get_logger
from medml.core.metrics import dice, hausdorff95, mean_ci
from medml.core.paths import ProjectPaths
from medml.core.runtime import configure_threads, resolve_device, run_metadata, seed_everything
from medml.core.training import fit, load_checkpoint
from medml.mri.config import REGIONS, MRIConfig
from medml.mri.download import dataset_root
from medml.mri.model import build_model, dice_bce_loss
from medml.mri.preprocess import (
    Geometry,
    index_path,
    labels_to_regions,
    regions_to_labels,
    slice_paths,
    to_original_space,
)

log = get_logger(__name__)

PATHS = ProjectPaths("mri")


def run_dir(cfg: MRIConfig) -> Path:
    return PATHS.artifacts / cfg.train.run_name


class SliceStore:
    """Memory-mapped access to the preprocessed slices of one split."""

    def __init__(self, split: str):
        index = pd.read_parquet(index_path())
        self.cases = index[index.split == split].sort_values("case").reset_index(drop=True)
        self._img: dict[str, np.ndarray] = {}
        self._lab: dict[str, np.ndarray] = {}
        all_refs, tumour_refs = [], []
        for ci, case in enumerate(self.cases.case):
            lab = self.labels(case)
            all_refs += [(ci, s) for s in range(lab.shape[0])]
            tumour_refs += [(ci, int(s)) for s in np.flatnonzero(lab.any(axis=(1, 2)))]
        self.all_refs = np.asarray(all_refs)
        self.tumour_refs = np.asarray(tumour_refs)

    def images(self, case: str) -> np.ndarray:
        if case not in self._img:
            self._img[case] = np.load(slice_paths(case)[0], mmap_mode="r")
        return self._img[case]

    def labels(self, case: str) -> np.ndarray:
        if case not in self._lab:
            self._lab[case] = np.load(slice_paths(case)[1])
        return self._lab[case]

    def sample(self, n: int, tumour_fraction: float, rng: np.random.Generator) -> np.ndarray:
        n_t = round(n * tumour_fraction)
        picks = np.concatenate(
            [
                self.tumour_refs[rng.integers(0, len(self.tumour_refs), n_t)],
                self.all_refs[rng.integers(0, len(self.all_refs), n - n_t)],
            ]
        )
        return picks[rng.permutation(n)]

    def batch(self, refs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for ci, s in refs:
            case = self.cases.case[ci]
            xs.append(np.asarray(self.images(case)[s], dtype=np.float32))
            ys.append(labels_to_regions(self.labels(case)[s]))
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ys).astype(np.float32))


def augment(
    x: torch.Tensor, y: torch.Tensor, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Flip, small rotation/scale and per-channel intensity jitter, applied per sample."""
    b = x.shape[0]
    flip = torch.rand(b, generator=gen) < 0.5
    x, y = x.clone(), y.clone()
    x[flip], y[flip] = x[flip].flip(-2), y[flip].flip(-2)

    angle = (torch.rand(b, generator=gen) * 2 - 1) * math.radians(15)
    scale = 1 + (torch.rand(b, generator=gen) * 2 - 1) * 0.1
    cos, sin = torch.cos(angle) / scale, torch.sin(angle) / scale
    theta = torch.stack(
        [torch.stack([cos, -sin, torch.zeros(b)], 1), torch.stack([sin, cos, torch.zeros(b)], 1)], 1
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    y = (F.grid_sample(y, grid, mode="bilinear", align_corners=False) > 0.5).float()

    brain = (x != 0).any(dim=1, keepdim=True)
    gain = 1 + (torch.rand(b, x.shape[1], 1, 1, generator=gen) * 2 - 1) * 0.1
    shift = (torch.rand(b, x.shape[1], 1, 1, generator=gen) * 2 - 1) * 0.1
    x = torch.where(brain, x * gain + shift, x)
    return x, y


@torch.no_grad()
def predict_slices(
    model: nn.Module, images: np.ndarray, device: torch.device, *, tta: bool, batch: int = 32
) -> np.ndarray:
    """Sigmoid probabilities ``(S, 3, H, W)``; with ``tta`` also averages a left-right flip."""
    model.eval()
    out = []
    for i in range(0, images.shape[0], batch):
        x = torch.from_numpy(np.asarray(images[i : i + batch], dtype=np.float32)).to(device)
        p = torch.sigmoid(model(x))
        if tta:
            p = (p + torch.sigmoid(model(x.flip(-2))).flip(-2)) / 2
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def scan_region_dice(probs: np.ndarray, labels: np.ndarray) -> list[float]:
    """Dice per region (WT, TC, ET) for one scan in model space.

    ``probs`` are the stacked slice predictions ``(S, 3, H, W)``; ``labels`` the BraTS label
    slices ``(S, H, W)``. Both are put region-first before indexing, so each score covers
    the whole scan for one region.
    """
    pred = probs.transpose(1, 0, 2, 3) > 0.5
    target = labels_to_regions(labels) > 0
    return [dice(pred[r], target[r]) for r in range(len(REGIONS))]


def train(cfg: MRIConfig, *, val_scans: int = 16) -> Path:
    t, s = cfg.train, cfg.sampling
    seed_everything(t.seed)
    configure_threads(t.threads)
    device = resolve_device(t.device)
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out / "config.yaml")

    train_store, val_store = SliceStore("train"), SliceStore("val")
    rng = np.random.default_rng(t.seed)
    gen = torch.Generator().manual_seed(t.seed)
    # A fixed subset of validation scans keeps per-epoch validation affordable on CPU.
    val_cases = sorted(
        rng.choice(val_store.cases.case, min(val_scans, len(val_store.cases)), replace=False)
    )
    model = build_model(cfg.model)
    meta = run_metadata(device) | {
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_scans": len(train_store.cases),
        "train_slices": len(train_store.all_refs),
        "val_scans_per_epoch": len(val_cases),
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    log.info("U-Net with %d parameters; %d training scans", meta["parameters"], meta["train_scans"])

    def batches(_epoch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        refs = train_store.sample(s.slices_per_epoch, s.tumour_fraction, rng)
        for i in range(0, len(refs) - t.batch_size + 1, t.batch_size):
            x, y = train_store.batch(refs[i : i + t.batch_size])
            yield augment(x, y, gen) if s.augment else (x, y)

    def validate(m: nn.Module) -> dict[str, float]:
        scores = []
        for case in val_cases:
            probs = predict_slices(m, val_store.images(case), device, tta=False)
            scores.append(scan_region_dice(probs, val_store.labels(case)))
        mean = np.mean(scores, axis=0)
        return {
            "val_mean_dice": float(mean.mean()),
            **{f"val_dice_{r}": float(v) for r, v in zip(REGIONS, mean, strict=True)},
        }

    result = fit(
        model,
        batches,
        s.slices_per_epoch // t.batch_size,
        dice_bce_loss,
        validate,
        t,
        out,
        monitor="val_mean_dice",
        device=device,
        checkpoint_extra={"model_config": cfg.model.model_dump()},
    )
    meta |= {
        "best_epoch": result.best_epoch,
        "best_val_mean_dice": result.best_score,
        "epochs_run": result.epochs_run,
        "stopped": result.stopped_reason,
        "train_seconds": result.seconds,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    return out


def load_original_label(case: str) -> np.ndarray:
    import nibabel as nib

    return np.asarray(nib.load(dataset_root() / "labelsTr" / f"{case}.nii.gz").dataobj, np.uint8)


def evaluate(cfg: MRIConfig, *, tta: bool = True) -> dict[str, Any]:
    out = run_dir(cfg)
    device = resolve_device(cfg.train.device)
    configure_threads(cfg.train.threads)
    model = build_model(cfg.model).to(device)
    ckpt = load_checkpoint(out / "best.pt", device)
    model.load_state_dict(ckpt["model"])
    store = SliceStore("test")

    rows = []
    for i, row in enumerate(store.cases.itertuples(), 1):
        case, g = str(row.case), Geometry.from_json(str(row.geometry))
        probs = predict_slices(model, store.images(case), device, tta=tta)
        full = to_original_space(probs, g) > 0.5
        pred = labels_to_regions(regions_to_labels(full)).astype(bool)  # enforce ET < TC < WT
        target = labels_to_regions(load_original_label(case)).astype(bool)
        # Ceiling: ground truth sent through the same 128 px round trip.
        model_space = labels_to_regions(store.labels(case)).transpose(1, 0, 2, 3)
        ceiling = to_original_space(model_space.astype(np.float32), g) > 0.5
        rec: dict[str, Any] = {"case": case}
        for r, name in enumerate(REGIONS):
            rec[f"dice_{name}"] = dice(pred[r], target[r])
            rec[f"hd95_{name}"] = hausdorff95(pred[r], target[r])
            rec[f"ceiling_dice_{name}"] = dice(ceiling[r], target[r])
            rec[f"volume_ml_{name}"] = float(target[r].sum()) / 1000
            rec[f"pred_volume_ml_{name}"] = float(pred[r].sum()) / 1000
        rows.append(rec)
        if i == 1 or i % 10 == 0:
            log.info("scored %d/%d scans", i, len(store.cases))
        if i <= 3:
            np.save(out / f"pred_{case}.npy", regions_to_labels(full))

    per_scan = pd.DataFrame(rows)
    per_scan.to_csv(out / "per_scan_test.csv", index=False)
    report: dict[str, Any] = {"n_scans": len(per_scan), "tta": tta, "epoch": ckpt["epoch"]}
    for name in REGIONS:
        d = per_scan[f"dice_{name}"].to_numpy()
        h = per_scan[f"hd95_{name}"].to_numpy()
        report[name] = {
            "dice_mean": mean_ci(d).as_dict(),
            "dice_median": float(np.median(d)),
            "hd95_median_mm": float(np.nanmedian(h)),
            "hd95_undefined_scans": int(np.isnan(h).sum()),
            "ceiling_dice_mean": float(per_scan[f"ceiling_dice_{name}"].mean()),
        }
    mean_dice = per_scan[[f"dice_{r}" for r in REGIONS]].to_numpy().mean(axis=1)
    report["mean_dice"] = mean_ci(mean_dice).as_dict()
    (out / "metrics_test.json").write_text(json.dumps(report, indent=2))
    log.info(
        "test Dice WT %.3f TC %.3f ET %.3f", *(report[r]["dice_mean"]["value"] for r in REGIONS)
    )
    return report
