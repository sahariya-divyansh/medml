"""Stage 2 - validate and clean MSD Task01_BrainTumour.

Outputs ``data/mri/interim/cases.parquet`` (one row per scan with QC results and tumour
statistics) and ``reports/mri/data_quality.json`` (the cleaning funnel).

Checks per scan:

* the image/label pair listed in ``dataset.json`` exists - macOS ``._*`` resource-fork
  files shipped inside the archive are ignored (they are not NIfTI files);
* image is ``(X, Y, Z, 4)`` and the label ``(X, Y, Z)``, with identical affines (same voxel
  grid) and 1 mm isotropic spacing;
* all intensities are finite and non-negative; no modality is entirely empty;
* labels are a subset of {0, 1, 2, 3} and do not fall outside the brain (skull-stripped
  background); scans with no tumour at all are recorded.

Scans failing a hard check are excluded from every later stage.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd

from medml.core.logging import get_logger
from medml.core.paths import ProjectPaths
from medml.mri.config import MODALITIES, MRIConfig
from medml.mri.download import dataset_root

log = get_logger(__name__)

PATHS = ProjectPaths("mri")
VALID_LABELS = {0, 1, 2, 3}


def cases_path() -> Path:
    return PATHS.interim / "cases.parquet"


def list_cases(root: Path) -> tuple[list[dict[str, str]], int]:
    """Training pairs from dataset.json, plus the number of ``._*`` junk files found."""
    meta = json.loads((root / "dataset.json").read_text())
    if [meta["modality"][str(i)].lower() for i in range(4)] != [m.lower() for m in MODALITIES]:
        raise ValueError(f"unexpected modality order: {meta['modality']}")
    pairs = [
        {
            "case": Path(item["image"]).name.removesuffix(".nii.gz"),
            "image": str(root / item["image"]),
            "label": str(root / item["label"]),
        }
        for item in meta["training"]
    ]
    junk = sum(1 for sub in ("imagesTr", "labelsTr", "imagesTs") for _ in (root / sub).glob("._*"))
    return sorted(pairs, key=lambda p: p["case"]), junk


def inspect_case(pair: dict[str, str]) -> dict[str, Any]:
    """Load one scan and return its QC record. Never raises: problems become fields."""
    row: dict[str, Any] = {"case": pair["case"], "problems": []}
    problems: list[str] = row["problems"]
    img_path, lab_path = Path(pair["image"]), Path(pair["label"])
    if not img_path.is_file() or not lab_path.is_file():
        problems.append("missing file")
        return row
    img, lab = nib.load(img_path), nib.load(lab_path)
    x = np.asarray(img.dataobj, dtype=np.float32)
    y = np.asarray(lab.dataobj)
    row["shape"] = list(x.shape)
    row["spacing"] = [float(s) for s in img.header.get_zooms()[:3]]
    if x.ndim != 4 or x.shape[-1] != 4:
        problems.append(f"image shape {x.shape}")
        return row
    if y.shape != x.shape[:3]:
        problems.append(f"label shape {y.shape} != image {x.shape[:3]}")
        return row
    if not np.allclose(img.affine, lab.affine, atol=1e-3):
        problems.append("image/label affine mismatch")
    if not np.allclose(row["spacing"], 1.0, atol=1e-3):
        problems.append(f"spacing {row['spacing']}")
    if not np.isfinite(x).all():
        problems.append("non-finite intensities")
    if (x < 0).any():
        problems.append("negative intensities")
    empty = [MODALITIES[c] for c in range(4) if not x[..., c].any()]
    if empty:
        problems.append(f"empty modality {empty}")
    values = {int(v) for v in np.unique(y)}
    if not values <= VALID_LABELS:
        problems.append(f"unexpected labels {sorted(values - VALID_LABELS)}")

    brain = (x != 0).any(axis=-1)
    row["brain_ml"] = float(brain.sum()) / 1000.0
    row["label_outside_brain_voxels"] = int(((y > 0) & ~brain).sum())
    row["wt_ml"] = float((y > 0).sum()) / 1000.0
    row["tc_ml"] = float(np.isin(y, (2, 3)).sum()) / 1000.0
    row["et_ml"] = float((y == 3).sum()) / 1000.0
    for c, name in enumerate(MODALITIES):
        row[f"{name}_p99"] = float(np.percentile(x[..., c][brain], 99)) if brain.any() else 0.0
    zs = np.flatnonzero((y > 0).any(axis=(0, 1)))
    row["tumour_slices"] = int(zs.size)
    return row


def clean(cfg: MRIConfig, *, workers: int = 3) -> pd.DataFrame:
    del cfg  # no tunables yet; kept for a uniform stage signature
    PATHS.ensure()
    root = dataset_root()
    pairs, junk = list_cases(root)
    log.info("inspecting %d scans with %d processes", len(pairs), workers)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(inspect_case, pairs, chunksize=4))
    df = pd.DataFrame(rows)
    df["n_problems"] = df.problems.str.len()
    df["usable"] = df.n_problems == 0
    df["has_tumour"] = df.wt_ml > 0
    df["has_enhancing"] = df.et_ml > 0
    df["problems"] = df.problems.map("; ".join)
    df.to_parquet(cases_path(), index=False)

    funnel = {
        "scans_listed": len(pairs),
        "appledouble_junk_files_ignored": junk,
        "scans_with_problems": int((~df.usable).sum()),
        "problems": df.loc[~df.usable, ["case", "problems"]].to_dict("records"),
        "scans_usable": int(df.usable.sum()),
        "scans_without_tumour": int((~df.has_tumour).sum()),
        "scans_without_enhancing_tumour": int((~df.has_enhancing).sum()),
        "scans_with_label_outside_brain": int((df.label_outside_brain_voxels > 0).sum()),
        "wt_ml_median": float(df.wt_ml.median()),
        "brain_ml_median": float(df.brain_ml.median()),
    }
    (PATHS.reports / "data_quality.json").write_text(json.dumps(funnel, indent=2))
    log.info("%d/%d scans usable", funnel["scans_usable"], len(pairs))
    return df
