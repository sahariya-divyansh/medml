"""A small, explicit training loop shared by the three projects.

Deliberately not a framework: one function, ``fit``, that every project calls with its own
model, data loader, loss and validation callback. It handles the parts that are easy to
get subtly wrong and tedious to repeat:

* AdamW with a one-cycle (warm-up + cosine) learning-rate schedule. With a wall-clock
  budget the schedule advances by whichever is further along, steps or time, so a run cut
  short by the budget still ends with a fully decayed learning rate;
* gradient clipping;
* model selection on a validation metric with early stopping;
* a wall-clock budget that stops cleanly between batches (useful on CPU);
* a checkpoint of the best model plus a per-epoch ``history.json``.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from medml.core.config import TrainConfig
from medml.core.logging import get_logger

log = get_logger(__name__)

Batch = tuple[torch.Tensor, torch.Tensor]
LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
ValidateFn = Callable[[nn.Module], Mapping[str, float]]


@dataclass(slots=True)
class FitResult:
    best_epoch: int
    best_score: float
    best_metrics: dict[str, float]
    epochs_run: int
    stopped_reason: str
    seconds: float
    history: list[dict[str, Any]] = field(default_factory=list)


def lr_factor(progress: float, warmup_fraction: float) -> float:
    """Linear warm-up, then cosine decay to 2% of the peak. ``progress`` runs from 0 to 1."""
    progress = min(max(progress, 0.0), 1.0)
    if warmup_fraction > 0 and progress < warmup_fraction:
        return max(progress / warmup_fraction, 1e-3)
    rest = (progress - warmup_fraction) / max(1e-9, 1 - warmup_fraction)
    return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * rest))


def _param_groups(model: nn.Module, weight_decay: float) -> list[dict[str, Any]]:
    """No weight decay on biases and normalisation parameters (standard practice)."""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if param.ndim <= 1 or name.endswith(".bias") else decay).append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def save_checkpoint(path: Path, model: nn.Module, **extra: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    # weights_only=True refuses to unpickle arbitrary objects from an untrusted file.
    ckpt: dict[str, Any] = torch.load(path, map_location=map_location, weights_only=True)
    return ckpt


def fit(
    model: nn.Module,
    train_batches: Callable[[int], Iterable[Batch]],
    steps_per_epoch: int,
    loss_fn: LossFn,
    validate: ValidateFn,
    cfg: TrainConfig,
    run_dir: Path,
    *,
    monitor: str,
    device: torch.device,
    checkpoint_extra: Mapping[str, Any] | None = None,
) -> FitResult:
    """Train ``model`` and keep the weights with the best ``monitor`` value (higher is better).

    ``train_batches(epoch)`` returns an iterable of ``(inputs, targets)`` for that epoch, so
    callers control sampling (e.g. a fresh random slice sample each epoch for the MRI model).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    optimizer = torch.optim.AdamW(_param_groups(model, cfg.weight_decay), lr=cfg.lr)
    total_steps = max(1, cfg.epochs * steps_per_epoch)
    step = 0

    best_score, best_epoch, best_metrics = -math.inf, -1, {}
    history: list[dict[str, Any]] = []
    stale = 0
    stopped = "completed all epochs"
    budget = cfg.max_minutes * 60 if cfg.max_minutes else math.inf
    start = time.monotonic()
    ckpt_path = run_dir / "best.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        t0 = time.monotonic()
        total, n = 0.0, 0
        out_of_time = False
        for batch_inputs, batch_targets in train_batches(epoch):
            progress = max(step / total_steps, (time.monotonic() - start) / budget)
            for group in optimizer.param_groups:
                group["lr"] = cfg.lr * lr_factor(progress, cfg.warmup_fraction)
            inputs = batch_inputs.to(device, non_blocking=True)
            targets = batch_targets.to(device, non_blocking=True)
            loss = loss_fn(model(inputs), targets)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch}: {loss.item()}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if cfg.grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
            step += 1
            total += loss.item() * inputs.shape[0]
            n += inputs.shape[0]
            if time.monotonic() - start > budget:
                out_of_time = True
                break

        model.eval()
        with torch.no_grad():
            metrics = {k: float(v) for k, v in validate(model).items()}
        score = metrics[monitor]
        record = {
            "epoch": epoch,
            "train_loss": total / max(n, 1),
            "lr": optimizer.param_groups[0]["lr"],
            "seconds": round(time.monotonic() - t0, 1),
            **metrics,
        }
        history.append(record)
        improved = score > best_score
        if improved:
            best_score, best_epoch, best_metrics, stale = score, epoch, metrics, 0
            save_checkpoint(
                ckpt_path, model, epoch=epoch, metrics=metrics, **(checkpoint_extra or {})
            )
        else:
            stale += 1
        log.info(
            "epoch %3d  loss %.4f  %s %.4f%s  (%.0fs)",
            epoch,
            record["train_loss"],
            monitor,
            score,
            "  *" if improved else "",
            record["seconds"],
        )
        (run_dir / "history.json").write_text(json.dumps(history, indent=2))

        if out_of_time:
            stopped = f"time budget of {cfg.max_minutes} min reached"
            break
        if stale >= cfg.patience:
            stopped = f"early stopping: no improvement in {cfg.patience} epochs"
            break

    result = FitResult(
        best_epoch=best_epoch,
        best_score=best_score,
        best_metrics=best_metrics,
        epochs_run=len(history),
        stopped_reason=stopped,
        seconds=round(time.monotonic() - start, 1),
        history=history,
    )
    log.info("%s; best %s %.4f at epoch %d", stopped, monitor, best_score, best_epoch)
    return result
