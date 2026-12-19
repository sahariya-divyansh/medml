"""Segment a new multi-modal MRI scan.

Input: a 4D NIfTI with the channels in MSD order (FLAIR, T1w, T1gd, T2w), skull-stripped
and co-registered (as in BraTS). Output: a NIfTI label map on the input grid with
1 = oedema, 2 = non-enhancing core, 3 = enhancing tumour, plus region volumes in ml.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch

from medml.core.training import load_checkpoint
from medml.mri.config import REGIONS, MRIConfig
from medml.mri.model import build_model
from medml.mri.preprocess import (
    brain_geometry,
    labels_to_regions,
    normalise,
    regions_to_labels,
    to_model_space,
    to_original_space,
)
from medml.mri.train import predict_slices, run_dir


def segment_scan(
    image: Path, output: Path, cfg: MRIConfig, checkpoint: Path | None = None
) -> dict[str, Any]:
    img = nib.load(image)
    x = np.asarray(img.dataobj, dtype=np.float32)
    if x.ndim != 4 or x.shape[-1] != 4:
        raise ValueError(f"expected (X, Y, Z, 4) FLAIR/T1w/T1gd/T2w, got {x.shape}")
    brain = (x != 0).any(axis=-1)
    g = brain_geometry(brain, cfg.data.min_brain_fraction)
    slices, _ = to_model_space(normalise(x, brain), None, g, cfg.data.image_size)

    model = build_model(cfg.model)
    model.load_state_dict(load_checkpoint(checkpoint or run_dir(cfg) / "best.pt")["model"])
    probs = predict_slices(model, slices, torch.device("cpu"), tta=True)
    label = regions_to_labels(to_original_space(probs, g) > 0.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    header = img.header.copy()  # keeps the input's orientation codes and voxel size
    header.set_data_dtype(np.uint8)
    header.set_slope_inter(1, 0)  # never rescale label values
    nib.save(nib.Nifti1Image(label.astype(np.uint8), img.affine, header), output)
    voxel_ml = float(np.prod(img.header.get_zooms()[:3])) / 1000
    regions = labels_to_regions(label)
    return {
        "output": str(output),
        "volume_ml": {r: float(regions[i].sum()) * voxel_ml for i, r in enumerate(REGIONS)},
    }
