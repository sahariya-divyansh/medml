"""Helpers shared by the per-project ``report`` stages."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from medml.core.plotting import SERIES, TEXT_MUTED, save


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def ci(est: dict[str, float] | None, digits: int = 3) -> str:
    """``0.912 (0.901-0.923)`` from an Estimate dict."""
    if not est:
        return "n/a"
    return f"{est['value']:.{digits}f} ({est['ci_low']:.{digits}f}-{est['ci_high']:.{digits}f})"


def fmt_value(v: Any) -> str:
    """A readable table cell: thousands separators, nested dicts as ``key value`` pairs."""
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, int):
        return f"{v:,}"
    if isinstance(v, float):
        return f"{v:,.1f}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {fmt_value(x)}" for k, x in v.items()) or "none"
    if isinstance(v, list):
        return ", ".join(fmt_value(x) for x in v) or "none"
    return str(v)


def funnel_table(quality: dict[str, Any]) -> str:
    """The cleaning funnel from ``data_quality.json`` as a two-column markdown table."""
    return md_table(
        ["Cleaning step", "Value"],
        [[k.replace("_", " "), fmt_value(v)] for k, v in quality.items()],
    )


def md_table(header: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def plot_history(history: list[dict[str, Any]], metric: str, metric_label: str, path: Path) -> None:
    """Training loss and the validation metric, side by side (two panels, never two y-axes)."""
    epochs = [h["epoch"] for h in history]
    best = max(history, key=lambda h: h[metric])
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 2.8))
    axes[0].plot(epochs, [h["train_loss"] for h in history], color=SERIES[0])
    axes[0].set_title("training loss")
    axes[1].plot(epochs, [h[metric] for h in history], color=SERIES[0], marker="o", markersize=3)
    axes[1].scatter(
        [best["epoch"]],
        [best[metric]],
        s=60,
        facecolor="none",
        edgecolor=SERIES[1],
        linewidth=1.5,
        zorder=3,
    )
    # Validation curves rise, so the lower-right corner is free for the label.
    axes[1].text(
        0.98,
        0.05,
        f"best {best[metric]:.3f} at epoch {best['epoch']} (circled)",
        transform=axes[1].transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        color=TEXT_MUTED,
    )
    axes[1].set_title(f"validation {metric_label}")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    save(fig, path)
