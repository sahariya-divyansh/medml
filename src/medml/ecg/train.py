"""Stages 5-6 - train and evaluate the ECG classifier.

Training sees random ``window_seconds`` crops of each 10 s record (a cheap, label-safe
augmentation: every diagnostic statement applies to the whole record). At inference the
window slides over the record and the window probabilities are averaged.

The model is selected on validation macro AUROC (fold 9). Decision thresholds for the F1
scores are tuned per label on validation, then frozen and applied to the test fold, which
is touched exactly once, in ``evaluate``.
"""

from __future__ import annotations

import json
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
from medml.core.metrics import (
    bootstrap,
    expand_groups,
    group_indices,
    multilabel_report,
    safe_macro_auc,
    tune_thresholds,
)
from medml.core.paths import ProjectPaths
from medml.core.runtime import configure_threads, resolve_device, run_metadata, seed_everything
from medml.core.training import fit, load_checkpoint
from medml.ecg.config import ECGConfig
from medml.ecg.model import build_model, count_parameters
from medml.ecg.preprocess import DataSpec, load_split, task_dir

log = get_logger(__name__)

PATHS = ProjectPaths("ecg")


def run_dir(cfg: ECGConfig) -> Path:
    return PATHS.artifacts / cfg.train.run_name


def random_windows(
    x: np.ndarray, y: np.ndarray, batch_size: int, window: int, rng: np.random.Generator
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    """Shuffled mini-batches of random crops of length ``window``."""
    n, _, length = x.shape
    order = rng.permutation(n)
    offsets = np.arange(window)
    for i in range(0, n - batch_size + 1, batch_size):  # drop last: BatchNorm needs > 1
        idx = order[i : i + batch_size]
        starts = rng.integers(0, length - window + 1, size=idx.size)
        crops = x[
            idx[:, None, None],
            np.arange(x.shape[1])[None, :, None],
            (starts[:, None, None] + offsets[None, None, :]),
        ]
        yield torch.from_numpy(np.ascontiguousarray(crops)), torch.from_numpy(y[idx])


@torch.no_grad()
def sliding_predict(
    model: nn.Module,
    x: np.ndarray,
    window: int,
    stride: int,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Average of sigmoid outputs over windows sliding across each record."""
    model.eval()
    length = x.shape[-1]
    starts = list(range(0, length - window + 1, stride))
    if starts[-1] != length - window:
        starts.append(length - window)
    out = []
    for i in range(0, x.shape[0], batch_size):
        chunk = torch.from_numpy(np.array(x[i : i + batch_size], dtype=np.float32)).to(device)
        probs = torch.stack(
            [torch.sigmoid(model(chunk[..., s : s + window])) for s in starts]
        ).mean(dim=0)
        out.append(probs.cpu().numpy())
    return np.concatenate(out)


def train(cfg: ECGConfig) -> Path:
    t = cfg.train
    seed_everything(t.seed)
    configure_threads(t.threads)
    device = resolve_device(t.device)
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out / "config.yaml")

    spec = DataSpec.load(task_dir(cfg) / "spec.json")
    x_train, y_train, _ = load_split(cfg, "train")
    x_train = np.ascontiguousarray(x_train)  # into RAM: random crops need random access
    x_val, y_val, _ = load_split(cfg, "val")
    fs = spec.sampling_rate
    window = int(cfg.model.window_seconds * fs)
    stride = int(cfg.model.eval_stride_seconds * fs)

    model = build_model(cfg.model, n_leads=x_train.shape[1], n_out=len(spec.labels))
    meta = run_metadata(device) | {"parameters": count_parameters(model), "labels": spec.labels}
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    log.info("%s with %d parameters on %s", cfg.model.arch, meta["parameters"], device)

    rng = np.random.default_rng(t.seed)
    steps = x_train.shape[0] // t.batch_size

    def batches(_epoch: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        return random_windows(x_train, y_train, t.batch_size, window, rng)

    def validate(m: nn.Module) -> dict[str, float]:
        probs = sliding_predict(m, x_val, window, stride, device)
        loss = F.binary_cross_entropy(
            torch.from_numpy(probs).clamp(1e-6, 1 - 1e-6), torch.from_numpy(y_val)
        ).item()
        return {"val_macro_auroc": safe_macro_auc(y_val.astype(int), probs), "val_loss": loss}

    result = fit(
        model,
        batches,
        steps,
        F.binary_cross_entropy_with_logits,
        validate,
        t,
        out,
        monitor="val_macro_auroc",
        device=device,
        checkpoint_extra={"labels": spec.labels, "model_config": cfg.model.model_dump()},
    )
    meta |= {
        "best_epoch": result.best_epoch,
        "best_val_macro_auroc": result.best_score,
        "epochs_run": result.epochs_run,
        "stopped": result.stopped_reason,
        "train_seconds": result.seconds,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    return out


def subgroup_auroc(y: np.ndarray, p: np.ndarray, meta: pd.DataFrame) -> dict[str, Any]:
    """Macro AUROC by sex and age band, with patient-level bootstrap CIs.

    A basic check that performance is not concentrated in one demographic group; the
    intervals show whether a gap between groups is larger than sampling noise.
    """
    bands = pd.cut(
        meta.age, [0, 40, 60, 75, 200], right=False, labels=["<40", "40-59", "60-74", "75+"]
    )
    patients = meta.patient_id.to_numpy()
    out: dict[str, Any] = {}
    for name, groups, order in (
        ("sex", meta.sex, sorted(meta.sex.dropna().unique())),
        ("age", bands, list(bands.cat.categories)),
    ):
        out[name] = {}
        for g in order:
            mask = (groups == g).to_numpy()
            if mask.sum() < 50:
                continue
            ys, ps = y[mask], p[mask]
            buckets = group_indices(patients[mask])

            def auc_at(
                picks: np.ndarray,
                ys: np.ndarray = ys,
                ps: np.ndarray = ps,
                buckets: list[np.ndarray] = buckets,
            ) -> float:
                idx = expand_groups(buckets, picks)
                return safe_macro_auc(ys[idx], ps[idx])

            est = bootstrap(auc_at, len(buckets), n_boot=500)
            out[name][str(g)] = {
                "n": int(mask.sum()),
                "macro_auroc": est.value,
                "ci_low": est.low,
                "ci_high": est.high,
            }
    return out


def evaluate(cfg: ECGConfig) -> dict[str, Any]:
    out = run_dir(cfg)
    device = resolve_device(cfg.train.device)
    ckpt = load_checkpoint(out / "best.pt", device)
    labels: list[str] = ckpt["labels"]
    model = build_model(cfg.model, n_leads=12, n_out=len(labels)).to(device)
    model.load_state_dict(ckpt["model"])
    fs = cfg.data.sampling_rate
    window, stride = int(cfg.model.window_seconds * fs), int(cfg.model.eval_stride_seconds * fs)

    x_val, y_val, _ = load_split(cfg, "val")
    x_test, y_test, meta_test = load_split(cfg, "test")
    p_val = sliding_predict(model, x_val, window, stride, device)
    p_test = sliding_predict(model, x_test, window, stride, device)
    np.save(out / "probs_val.npy", p_val)
    np.save(out / "probs_test.npy", p_test)

    thresholds = tune_thresholds(y_val.astype(int), p_val)
    report = multilabel_report(
        y_test.astype(int), p_test, labels, thresholds, groups=meta_test.patient_id.to_numpy()
    )
    report["subgroups"] = subgroup_auroc(y_test.astype(int), p_test, meta_test)
    report["val_macro_auroc"] = safe_macro_auc(y_val.astype(int), p_val)
    report["model"] = cfg.model.arch
    report["epoch"] = ckpt["epoch"]
    (out / "metrics_test.json").write_text(json.dumps(report, indent=2))
    log.info("test macro AUROC %s", report["macro_auroc"])
    return report


def predict_record(record_path: Path, checkpoint: Path, cfg: ECGConfig) -> dict[str, float]:
    """Probabilities for one WFDB record (``.hea``/``.dat``), resampled to the training rate."""
    from scipy.signal import resample_poly

    from medml.ecg.clean import LEADS, read_wfdb

    spec = DataSpec.load(task_dir(cfg) / "spec.json")
    sig, fs_in, names = read_wfdb(record_path.with_suffix(""))
    if names != LEADS:
        raise ValueError(f"expected leads {LEADS}, got {names}")
    x = sig.T
    if fs_in != spec.sampling_rate:
        x = resample_poly(x, spec.sampling_rate, fs_in, axis=1)
    x = (x - np.array(spec.lead_mean)[:, None]) / np.array(spec.lead_std)[:, None]
    ckpt = load_checkpoint(checkpoint)
    model = build_model(cfg.model, n_leads=12, n_out=len(ckpt["labels"]))
    model.load_state_dict(ckpt["model"])
    fs = spec.sampling_rate
    probs = sliding_predict(
        model,
        x[None].astype(np.float32),
        int(cfg.model.window_seconds * fs),
        int(cfg.model.eval_stride_seconds * fs),
        torch.device("cpu"),
    )[0]
    return {name: float(p) for name, p in zip(ckpt["labels"], probs, strict=True)}
