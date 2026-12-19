"""Stages 5-6 - train and evaluate the sleep stager.

Training samples are runs of ``seq_len`` consecutive epochs from one night. Each training
epoch starts the runs at a fresh random offset, so the model sees different context
boundaries every pass. Unscored epochs (label -1) stay in the sequence but are ignored by
the loss. Inference slides a ``seq_len`` window over the whole night with 50% overlap and
averages the class probabilities for every 30 s epoch.

Model selection uses validation macro-F1, the metric that weights the rare N1 stage as
much as the common N2 stage.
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
from sklearn.metrics import f1_score
from torch import nn

from medml.core.config import dump_config
from medml.core.logging import get_logger
from medml.core.metrics import multiclass_report
from medml.core.paths import ProjectPaths
from medml.core.runtime import configure_threads, resolve_device, run_metadata, seed_everything
from medml.core.training import fit, load_checkpoint
from medml.eeg.clean import STAGES
from medml.eeg.config import EEGConfig
from medml.eeg.model import SleepStager
from medml.eeg.preprocess import index_path, night_arrays

log = get_logger(__name__)

PATHS = ProjectPaths("eeg")
# Mild up-weighting of N1, the rarest and hardest stage (as in TinySleepNet).
CLASS_WEIGHTS = (1.0, 1.5, 1.0, 1.0, 1.0)


def run_dir(cfg: EEGConfig) -> Path:
    return PATHS.artifacts / cfg.train.run_name


def load_nights(split: str) -> list[tuple[str, np.ndarray, np.ndarray]]:
    index = pd.read_parquet(index_path())
    out = []
    for night in index.loc[index.split == split, "night_id"].sort_values():
        x_path, y_path = night_arrays(night)
        out.append((night, np.load(x_path), np.load(y_path).astype(np.int64)))
    return out


def sequence_batches(
    nights: list[tuple[str, np.ndarray, np.ndarray]],
    seq_len: int,
    batch_size: int,
    rng: np.random.Generator,
) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    starts = []
    for i, (_, x, _) in enumerate(nights):
        offset = int(rng.integers(0, seq_len))
        starts += [(i, s) for s in range(offset, x.shape[0] - seq_len + 1, seq_len)]
    order = rng.permutation(len(starts))
    for b in range(0, len(order) - batch_size + 1, batch_size):
        picks = [starts[j] for j in order[b : b + batch_size]]
        xs = np.stack([nights[i][1][s : s + seq_len] for i, s in picks]).astype(np.float32)
        ys = np.stack([nights[i][2][s : s + seq_len] for i, s in picks])
        yield torch.from_numpy(xs), torch.from_numpy(ys)


def n_sequences(nights: list[tuple[str, np.ndarray, np.ndarray]], seq_len: int) -> int:
    return sum(max(0, x.shape[0] // seq_len - 1) for _, x, _ in nights)


@torch.no_grad()
def predict_night(
    model: nn.Module, x: np.ndarray, seq_len: int, device: torch.device, batch_size: int = 64
) -> np.ndarray:
    """Class probabilities ``(n_epochs, 5)`` for one night, averaging overlapping windows."""
    model.eval()
    n = x.shape[0]
    if n < seq_len:  # pad short recordings by repeating the last epoch
        x = np.concatenate([x, np.repeat(x[-1:], seq_len - n, axis=0)])
    stride = max(1, seq_len // 2)
    starts = list(range(0, x.shape[0] - seq_len + 1, stride))
    if starts[-1] != x.shape[0] - seq_len:
        starts.append(x.shape[0] - seq_len)
    probs = np.zeros((x.shape[0], len(STAGES)), dtype=np.float64)
    counts = np.zeros(x.shape[0])
    for b in range(0, len(starts), batch_size):
        chunk = starts[b : b + batch_size]
        xb = torch.from_numpy(np.stack([x[s : s + seq_len] for s in chunk]).astype(np.float32))
        pb = torch.softmax(model(xb.to(device)), dim=-1).cpu().numpy()
        for s, p in zip(chunk, pb, strict=True):
            probs[s : s + seq_len] += p
            counts[s : s + seq_len] += 1
    return (probs / counts[:, None])[:n]


def build(cfg: EEGConfig) -> SleepStager:
    samples = int(cfg.data.epoch_seconds * cfg.data.sfreq)
    return SleepStager(cfg.model, len(cfg.data.channels), len(STAGES), samples)


def effective_seq_len(cfg: EEGConfig) -> int:
    return 1 if cfg.model.kind == "cnn" else cfg.model.seq_len


def train(cfg: EEGConfig) -> Path:
    t = cfg.train
    seed_everything(t.seed)
    configure_threads(t.threads)
    device = resolve_device(t.device)
    out = run_dir(cfg)
    out.mkdir(parents=True, exist_ok=True)
    dump_config(cfg, out / "config.yaml")

    train_nights, val_nights = load_nights("train"), load_nights("val")
    seq_len = effective_seq_len(cfg)
    # The CNN-only ablation sees one epoch per sample; scale the batch to the same epoch count.
    batch_size = t.batch_size * (cfg.model.seq_len if seq_len == 1 else 1)
    model = build(cfg)
    meta = run_metadata(device) | {"parameters": sum(p.numel() for p in model.parameters())}
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    log.info(
        "%s with %d parameters, %d train nights",
        cfg.model.kind,
        meta["parameters"],
        len(train_nights),
    )

    weights = torch.tensor(CLASS_WEIGHTS, device=device)
    rng = np.random.default_rng(t.seed)

    def loss_fn(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(
            logits.flatten(0, 1), target.flatten(), weight=weights, ignore_index=-1
        )

    def validate(m: nn.Module) -> dict[str, float]:
        ys, ps = [], []
        for _, x, y in val_nights:
            ps.append(predict_night(m, x, seq_len, device).argmax(1))
            ys.append(y)
        y_all, p_all = np.concatenate(ys), np.concatenate(ps)
        keep = y_all >= 0
        return {
            "val_macro_f1": float(f1_score(y_all[keep], p_all[keep], average="macro")),
            "val_accuracy": float(np.mean(y_all[keep] == p_all[keep])),
        }

    result = fit(
        model,
        lambda _e: sequence_batches(train_nights, seq_len, batch_size, rng),
        n_sequences(train_nights, seq_len) // batch_size,
        loss_fn,
        validate,
        t,
        out,
        monitor="val_macro_f1",
        device=device,
        checkpoint_extra={"stages": list(STAGES), "model_config": cfg.model.model_dump()},
    )
    meta |= {
        "best_epoch": result.best_epoch,
        "best_val_macro_f1": result.best_score,
        "epochs_run": result.epochs_run,
        "stopped": result.stopped_reason,
        "train_seconds": result.seconds,
    }
    (out / "run.json").write_text(json.dumps(meta, indent=2))
    return out


def evaluate(cfg: EEGConfig) -> dict[str, Any]:
    out = run_dir(cfg)
    device = resolve_device(cfg.train.device)
    model = build(cfg).to(device)
    ckpt = load_checkpoint(out / "best.pt", device)
    model.load_state_dict(ckpt["model"])
    seq_len = effective_seq_len(cfg)

    ys, ps, groups, per_night = [], [], [], {}
    for night, x, y in load_nights("test"):
        prob = predict_night(model, x, seq_len, device)
        np.save(out / f"probs_{night}.npy", prob.astype(np.float32))
        keep = y >= 0
        ys.append(y[keep])
        ps.append(prob.argmax(1)[keep])
        groups.append(np.full(int(keep.sum()), int(night[3:5])))  # subject id
        per_night[night] = float(np.mean(y[keep] == prob.argmax(1)[keep]))
    y_all, p_all = np.concatenate(ys), np.concatenate(ps)
    report = multiclass_report(y_all, p_all, list(STAGES), groups=np.concatenate(groups))
    report["per_night_accuracy"] = per_night
    report["model"] = cfg.model.kind
    report["epoch"] = ckpt["epoch"]
    (out / "metrics_test.json").write_text(json.dumps(report, indent=2))
    log.info(
        "test accuracy %s, macro-F1 %s, kappa %s",
        report["accuracy"],
        report["macro_f1"],
        report["cohen_kappa"],
    )
    return report
