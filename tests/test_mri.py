from pathlib import Path

import numpy as np
import pytest
import torch

from medml.core.metrics import dice
from medml.mri.baseline import largest_component, segment
from medml.mri.config import MRIModelConfig
from medml.mri.model import build_model, dice_bce_loss
from medml.mri.preprocess import (
    Geometry,
    brain_geometry,
    labels_to_regions,
    normalise,
    regions_to_labels,
    to_model_space,
    to_original_space,
)
from medml.mri.train import augment


def synthetic_scan() -> tuple[np.ndarray, np.ndarray]:
    """A 'brain' ellipsoid with a nested tumour: oedema > core > enhancing."""
    g = np.mgrid[:96, :96, :60].astype(np.float32)
    c = np.array([48, 44, 30], dtype=np.float32)[:, None, None, None]
    r = np.sqrt((((g - c) / np.array([38, 34, 26])[:, None, None, None]) ** 2).sum(0))
    brain = r < 1
    t = np.sqrt(((g - np.array([60, 50, 30])[:, None, None, None]) ** 2).sum(0))
    label = np.zeros(brain.shape, np.uint8)
    label[(t < 12) & brain] = 1
    label[(t < 7) & brain] = 2
    label[(t < 4) & brain] = 3
    x = np.stack([np.where(brain, 400 + 300 * (label > 0) + 20 * k, 0) for k in range(4)], -1)
    return x.astype(np.float32), label


def test_region_round_trip() -> None:
    _, label = synthetic_scan()
    regions = labels_to_regions(label)
    assert regions.shape == (3, *label.shape)
    assert (regions[2] <= regions[1]).all() and (regions[1] <= regions[0]).all()
    assert (regions_to_labels(regions) == label).all()


def test_normalise_zscores_inside_brain() -> None:
    x, _ = synthetic_scan()
    brain = (x != 0).any(-1)
    z = normalise(x, brain)
    assert np.allclose(z[brain].mean(0), 0, atol=1e-3)
    assert (z[~brain] == 0).all()


def test_geometry_round_trip_preserves_labels() -> None:
    x, label = synthetic_scan()
    brain = (x != 0).any(-1)
    g = brain_geometry(brain, 0.02)
    assert Geometry.from_json(g.to_json()) == g
    img, lab = to_model_space(normalise(x, brain), label, g, 64)
    assert (
        img.shape == (len(g.z), 4, 64, 64) and lab is not None and lab.shape == (len(g.z), 64, 64)
    )
    back = to_original_space(labels_to_regions(lab).transpose(1, 0, 2, 3).astype(np.float32), g)
    target = labels_to_regions(label).astype(bool)
    assert dice(back[0] > 0.5, target[0]) > 0.95


def test_unet_and_loss() -> None:
    model = build_model(MRIModelConfig(base_channels=4, depth=3))
    out = model(torch.randn(2, 4, 64, 64))
    assert out.shape == (2, 3, 64, 64)
    target = (torch.rand(2, 3, 64, 64) > 0.9).float()
    good = dice_bce_loss(target * 20 - 10, target)
    bad = dice_bce_loss(-(target * 20 - 10), target)
    assert good < 0.1 < bad


def test_augment_keeps_masks_binary() -> None:
    x = torch.randn(4, 4, 32, 32)
    y = (torch.rand(4, 3, 32, 32) > 0.5).float()
    xa, ya = augment(x, y, torch.Generator().manual_seed(0))
    assert xa.shape == x.shape and ya.shape == y.shape
    assert set(torch.unique(ya).tolist()) <= {0.0, 1.0}


def test_threshold_baseline() -> None:
    x, label = synthetic_scan()
    brain = (x != 0).any(-1)
    flair = normalise(x[..., :1], brain)[..., 0]
    assert dice(segment(flair, 1.0, keep_largest=True), label > 0) > 0.9
    m = np.zeros((10, 10), bool)
    m[1:3, 1:3] = True
    m[5:9, 5:9] = True
    assert largest_component(m).sum() == 16


@pytest.mark.slow
def test_overfit_one_batch() -> None:
    """The U-Net can drive the loss down on a single batch (catches wiring bugs)."""
    x, label = synthetic_scan()
    brain = (x != 0).any(-1)
    img, lab = to_model_space(normalise(x, brain), label, brain_geometry(brain, 0.02), 32)
    assert lab is not None
    xb = torch.from_numpy(img[20:28])
    yb = torch.from_numpy(labels_to_regions(lab[20:28]).transpose(1, 0, 2, 3).astype(np.float32))
    model = build_model(MRIModelConfig(base_channels=8, depth=2, dropout=0.0))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = None
    for _ in range(60):
        loss = dice_bce_loss(model(xb), yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = first if first is not None else loss.item()
    assert loss.item() < 0.4 * first


def test_segment_scan_writes_label_nifti(tmp_path: Path) -> None:
    import nibabel as nib

    from medml.core.training import save_checkpoint
    from medml.mri.config import MRIConfig
    from medml.mri.inference import segment_scan

    x, _ = synthetic_scan()
    affine = np.diag([1.0, 1.0, 1.0, 1.0])
    nib.save(nib.Nifti1Image(x, affine), tmp_path / "scan.nii.gz")
    cfg = MRIConfig.model_validate(
        {"data": {"image_size": 64}, "model": {"base_channels": 4, "depth": 2}}
    )
    save_checkpoint(tmp_path / "best.pt", build_model(cfg.model))

    out = tmp_path / "seg" / "label.nii.gz"
    result = segment_scan(tmp_path / "scan.nii.gz", out, cfg, tmp_path / "best.pt")

    seg = nib.load(out)
    assert seg.shape == x.shape[:3]
    assert seg.get_data_dtype() == np.uint8
    np.testing.assert_allclose(seg.affine, affine)
    labels = np.asarray(seg.dataobj)
    assert set(np.unique(labels)) <= {0, 1, 2, 3}
    vol = result["volume_ml"]
    assert vol["WT"] >= vol["TC"] >= vol["ET"] >= 0


def test_scan_region_dice_scores_regions_not_slices() -> None:
    """Regression test: the arrays are slice-first, the Dice must be per region.

    Tumour only in the middle slices and an all-empty prediction: every region must score 0.
    (Indexing the slice axis by mistake scores the empty edge slices, i.e. a perfect 1.)
    """
    from medml.mri.train import scan_region_dice

    labels = np.zeros((10, 16, 16), np.uint8)
    labels[4:6, 4:12, 4:12] = 1
    labels[4:6, 6:10, 6:10] = 2
    labels[4:6, 7:9, 7:9] = 3
    empty = np.zeros((10, 3, 16, 16), np.float32)
    assert scan_region_dice(empty, labels) == [0.0, 0.0, 0.0]

    perfect = labels_to_regions(labels).transpose(1, 0, 2, 3).astype(np.float32)
    assert scan_region_dice(perfect, labels) == [1.0, 1.0, 1.0]

    wt_only = perfect.copy()
    wt_only[:, 1:] = 0
    assert scan_region_dice(wt_only, labels) == [1.0, 0.0, 0.0]
