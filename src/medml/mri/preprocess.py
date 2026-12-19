"""Stage 3 - turn 3D scans into model-ready 2D slices (and back again for evaluation).

For each usable scan:

1. **Brain mask** - voxels where any modality is non-zero (the data are skull-stripped).
2. **Intensity normalisation** - MRI intensities have no absolute unit, so each modality is
   z-scored over brain voxels only, clipped to +/-5 SD; background is set to 0.
3. **Crop to brain** - the in-plane bounding box of the brain over all slices, padded to a
   square and resized to ``image_size`` (bilinear + anti-aliasing for images; for labels,
   each nested region is area-averaged and thresholded, which preserves thin structures
   better than nearest-neighbour).
4. **Slice selection** - axial slices whose brain area is below ``min_brain_fraction`` of
   the crop are dropped (they are almost empty and would dominate training).

The crop geometry is stored so predictions can be mapped back onto the original
240 x 240 x 155 grid: Dice and HD95 are always computed at full resolution, against the
original labels, not against the resized ones.

The patient-level split is also made here, stratified on whether the scan contains
enhancing tumour (a rough proxy for high- vs low-grade glioma) so both kinds are
represented in every partition.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.mri.clean import cases_path
from medml.mri.config import MRIConfig

log = get_logger(__name__)

PATHS = ProjectPaths("mri")


@dataclass(frozen=True, slots=True)
class Geometry:
    """How a scan's slices were cut out of the original volume."""

    shape: tuple[int, int, int]  # original (X, Y, Z)
    box: tuple[int, int, int, int]  # x0, x1, y0, y1 (exclusive ends) of the brain crop
    side: int  # square side after padding the crop
    pad: tuple[int, int]  # offset of the crop inside the padded square (x, y)
    z: tuple[int, ...]  # kept axial slice indices

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str) -> Geometry:
        d = json.loads(raw)
        return cls(tuple(d["shape"]), tuple(d["box"]), d["side"], tuple(d["pad"]), tuple(d["z"]))


def index_path() -> Path:
    return PATHS.processed / "index.parquet"


def slice_paths(case: str) -> tuple[Path, Path]:
    base = PATHS.processed / "slices"
    return base / f"{case}_img.npy", base / f"{case}_lab.npy"


def labels_to_regions(label: np.ndarray) -> np.ndarray:
    """BraTS label map -> nested binary regions (WT, TC, ET) along a new leading axis."""
    return np.stack([label > 0, np.isin(label, (2, 3)), label == 3]).astype(np.uint8)


def regions_to_labels(regions: np.ndarray) -> np.ndarray:
    """Inverse of ``labels_to_regions`` for (3, ...) boolean arrays; enforces nesting."""
    wt, tc, et = regions[0] > 0, regions[1] > 0, regions[2] > 0
    tc, et = tc & wt, et & tc & wt
    out = np.zeros(wt.shape, np.uint8)
    out[wt] = 1
    out[tc] = 2
    out[et] = 3
    return out


def normalise(x: np.ndarray, brain: np.ndarray) -> np.ndarray:
    """Per-modality z-score inside the brain mask; background 0. ``x`` is (X, Y, Z, C)."""
    out = np.zeros_like(x, dtype=np.float32)
    for c in range(x.shape[-1]):
        vals = x[..., c][brain]
        mu, sd = float(vals.mean()), float(vals.std()) or 1.0
        out[..., c] = np.where(brain, np.clip((x[..., c] - mu) / sd, -5, 5), 0)
    return out


def brain_geometry(brain: np.ndarray, min_fraction: float, margin: int = 2) -> Geometry:
    plane = brain.any(axis=2)
    xs, ys = np.flatnonzero(plane.any(axis=1)), np.flatnonzero(plane.any(axis=0))
    x0, x1 = max(0, xs[0] - margin), min(brain.shape[0], xs[-1] + 1 + margin)
    y0, y1 = max(0, ys[0] - margin), min(brain.shape[1], ys[-1] + 1 + margin)
    h, w = x1 - x0, y1 - y0
    side = max(h, w)
    pad = (int((side - h) // 2), int((side - w) // 2))
    area = brain[x0:x1, y0:y1].sum(axis=(0, 1)) / float(side * side)
    z = tuple(int(i) for i in np.flatnonzero(area >= min_fraction))
    return Geometry(brain.shape, (int(x0), int(x1), int(y0), int(y1)), int(side), pad, z)


def _to_square(arr: np.ndarray, g: Geometry) -> np.ndarray:
    """(X, Y, Z, C) volume -> (S, C, side, side) crops of the kept slices."""
    x0, x1, y0, y1 = g.box
    crop = arr[x0:x1, y0:y1][:, :, list(g.z)]  # (h, w, S, C)
    out = np.zeros((len(g.z), arr.shape[-1], g.side, g.side), dtype=np.float32)
    px, py = g.pad
    out[:, :, px : px + (x1 - x0), py : py + (y1 - y0)] = crop.transpose(2, 3, 0, 1)
    return out


def to_model_space(
    image: np.ndarray, label: np.ndarray | None, g: Geometry, size: int
) -> tuple[np.ndarray, np.ndarray | None]:
    img = torch.from_numpy(_to_square(image, g))
    img = F.interpolate(img, size=(size, size), mode="bilinear", antialias=True)
    if label is None:
        return img.numpy(), None
    regions = labels_to_regions(label).transpose(1, 2, 3, 0)  # (X, Y, Z, 3)
    reg = torch.from_numpy(_to_square(regions.astype(np.float32), g))
    reg = F.interpolate(reg, size=(size, size), mode="area") >= 0.5
    lab = regions_to_labels(reg.numpy().transpose(1, 0, 2, 3))
    return img.numpy(), lab


def to_original_space(probs: np.ndarray, g: Geometry) -> np.ndarray:
    """(S, C, size, size) slice probabilities -> (C, X, Y, Z) on the original grid."""
    side_probs = F.interpolate(
        torch.from_numpy(probs.astype(np.float32)), size=(g.side, g.side), mode="bilinear"
    ).numpy()
    x0, x1, y0, y1 = g.box
    px, py = g.pad
    out = np.zeros((probs.shape[1], *g.shape), dtype=np.float32)
    crop = side_probs[:, :, px : px + (x1 - x0), py : py + (y1 - y0)]  # (S, C, h, w)
    out[:, x0:x1, y0:y1, list(g.z)] = crop.transpose(1, 2, 3, 0)
    return out


def load_volume(image_path: Path, label_path: Path | None) -> tuple[np.ndarray, np.ndarray | None]:
    x = np.asarray(nib.load(image_path).dataobj, dtype=np.float32)
    y = np.asarray(nib.load(label_path).dataobj, dtype=np.uint8) if label_path else None
    return x, y


def _process(args: tuple[str, str, str, int, float]) -> dict[str, Any]:
    case, image_path, label_path, size, min_fraction = args
    torch.set_num_threads(1)
    x, y = load_volume(Path(image_path), Path(label_path))
    brain = (x != 0).any(axis=-1)
    g = brain_geometry(brain, min_fraction)
    img, lab = to_model_space(normalise(x, brain), y, g, size)
    assert lab is not None
    img_path, lab_path = slice_paths(case)
    np.save(img_path, img.astype(np.float16))
    np.save(lab_path, lab)
    return {
        "case": case,
        "n_slices": len(g.z),
        "n_tumour_slices": int((lab > 0).any(axis=(1, 2)).sum()),
        "geometry": g.to_json(),
    }


def assign_splits(cases: pd.DataFrame, cfg: MRIConfig) -> pd.Series:
    d = cfg.data
    ids, strata = cases.case.to_numpy(), cases.has_enhancing.to_numpy()
    rest, test = train_test_split(
        ids, test_size=d.test_fraction, stratify=strata, random_state=d.split_seed
    )
    rest_strata = cases.set_index("case").loc[rest, "has_enhancing"].to_numpy()
    train, val = train_test_split(
        rest,
        test_size=d.val_fraction / (1 - d.test_fraction),
        stratify=rest_strata,
        random_state=d.split_seed,
    )
    split = dict.fromkeys(train, "train") | dict.fromkeys(val, "val") | dict.fromkeys(test, "test")
    return cases.case.map(split)


def preprocess(cfg: MRIConfig, *, workers: int = 3) -> pd.DataFrame:
    PATHS.ensure()
    (PATHS.processed / "slices").mkdir(exist_ok=True)
    cases = pd.read_parquet(cases_path())
    cases = cases[cases.usable].reset_index(drop=True)
    from medml.mri.download import dataset_root

    root = dataset_root()
    jobs = [
        (
            c,
            str(root / "imagesTr" / f"{c}.nii.gz"),
            str(root / "labelsTr" / f"{c}.nii.gz"),
            cfg.data.image_size,
            cfg.data.min_brain_fraction,
        )
        for c in cases.case
    ]
    log.info("preprocessing %d scans to %dpx slices", len(jobs), cfg.data.image_size)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_process, jobs, chunksize=2))
    index = pd.DataFrame(rows).merge(
        cases[["case", "has_tumour", "has_enhancing", "wt_ml", "tc_ml", "et_ml"]], on="case"
    )
    index["split"] = assign_splits(index, cfg)
    index.to_parquet(index_path(), index=False)
    summary = index.groupby("split").agg(
        scans=("case", "count"),
        slices=("n_slices", "sum"),
        tumour_slices=("n_tumour_slices", "sum"),
        with_enhancing=("has_enhancing", "sum"),
    )
    (PATHS.reports / "splits.json").write_text(summary.to_json(orient="index", indent=2))
    log.info("splits:\n%s", summary)
    return index
