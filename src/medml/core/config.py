"""Typed, validated configuration.

Each project defines a pydantic model with sensible defaults. A YAML file in ``configs/``
overrides the defaults, and ``--set dotted.key=value`` on the command line overrides the
file, so every run is fully described by (config file, overrides) and the resolved config
is saved next to the run's artifacts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    """Rejects unknown keys so a typo in a YAML file fails loudly instead of being ignored."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class TrainConfig(StrictModel):
    """Optimisation settings shared by all three projects."""

    seed: int = 42
    epochs: int = Field(30, ge=1)
    batch_size: int = Field(64, ge=1)
    lr: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-2, ge=0)
    # One-cycle schedule: warm up for this fraction of steps, then cosine-anneal.
    warmup_fraction: float = Field(0.1, ge=0, lt=1)
    grad_clip: float | None = 1.0
    patience: int = Field(8, ge=1, description="early stopping on the validation metric")
    max_minutes: float | None = Field(
        None, gt=0, description="wall-clock budget; training stops cleanly when exceeded"
    )
    num_workers: int = Field(0, ge=0)
    threads: int | None = Field(None, ge=1, description="torch intra-op threads (CPU)")
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    run_name: str = "default"


def _set_dotted(tree: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = tree
    for key in keys[:-1]:
        child = node.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError(f"cannot set {dotted!r}: {key!r} is not a section")
        node = child
    node[keys[-1]] = value


def parse_overrides(overrides: list[str] | None) -> dict[str, Any]:
    """Turn ``["train.epochs=5", "data.channels=[EEG Fpz-Cz]"]`` into a nested dict.

    Values are parsed as YAML, so numbers, booleans, null and lists work as expected.
    """
    tree: dict[str, Any] = {}
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override {item!r} must look like key.path=value")
        key, raw = item.split("=", 1)
        _set_dotted(tree, key.strip(), yaml.safe_load(raw))
    return tree


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config[C: BaseModel](
    model: type[C], path: Path | None = None, overrides: list[str] | None = None
) -> C:
    raw: dict[str, Any] = {}
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text()) or {}
        if not isinstance(loaded, dict):
            raise ValueError(f"{path}: top level must be a mapping")
        raw = loaded
    return model.model_validate(deep_merge(raw, parse_overrides(overrides)))


def dump_config(cfg: BaseModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
