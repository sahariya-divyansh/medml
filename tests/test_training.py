import itertools
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from medml.core.config import TrainConfig
from medml.core.training import fit, load_checkpoint, lr_factor


def test_lr_factor_shape() -> None:
    assert lr_factor(0.0, 0.1) < 0.01
    assert lr_factor(0.1, 0.1) == pytest.approx(1.0)
    assert lr_factor(1.0, 0.1) == pytest.approx(0.02)
    values = [lr_factor(p / 100, 0.1) for p in range(10, 101)]
    assert all(a >= b for a, b in itertools.pairwise(values))  # monotone decay


def _problem() -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.randn(256, 4)
    y = (x[:, 0] + x[:, 1] > 0).float().unsqueeze(1)
    return x, y


def test_fit_learns_and_checkpoints(tmp_path: Path) -> None:
    x, y = _problem()
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1))

    def batches(_epoch: int):  # type: ignore[no-untyped-def]
        return [(x[i : i + 32], y[i : i + 32]) for i in range(0, 256, 32)]

    def validate(m: nn.Module) -> dict[str, float]:
        acc = ((m(x) > 0).float() == y).float().mean().item()
        return {"acc": acc}

    cfg = TrainConfig(epochs=15, lr=0.05, patience=15, weight_decay=0.0)
    result = fit(
        model,
        batches,
        8,
        nn.functional.binary_cross_entropy_with_logits,
        validate,
        cfg,
        tmp_path,
        monitor="acc",
        device=torch.device("cpu"),
    )
    assert result.best_score > 0.9
    history = json.loads((tmp_path / "history.json").read_text())
    assert len(history) == result.epochs_run
    assert history[-1]["train_loss"] < history[0]["train_loss"]
    ckpt = load_checkpoint(tmp_path / "best.pt")
    assert ckpt["epoch"] == result.best_epoch


def test_early_stopping(tmp_path: Path) -> None:
    x, y = _problem()
    model = nn.Linear(4, 1)
    cfg = TrainConfig(epochs=50, patience=2)
    result = fit(
        model,
        lambda _e: [(x, y)],
        1,
        nn.functional.binary_cross_entropy_with_logits,
        lambda _m: {"score": 0.5},
        cfg,
        tmp_path,
        monitor="score",
        device=torch.device("cpu"),
    )
    assert result.epochs_run == 3
    assert "early stopping" in result.stopped_reason


def test_non_finite_loss_raises(tmp_path: Path) -> None:
    x, y = _problem()
    with pytest.raises(FloatingPointError):
        fit(
            nn.Linear(4, 1),
            lambda _e: [(x, y)],
            1,
            lambda _p, _t: torch.tensor(float("nan"), requires_grad=True),
            lambda _m: {"s": 0.0},
            TrainConfig(epochs=1),
            tmp_path,
            monitor="s",
            device=torch.device("cpu"),
        )
