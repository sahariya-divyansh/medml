"""Evaluation metrics with bootstrap confidence intervals.

A single test-set number hides how much it would move on a different sample of patients.
Every headline metric in the reports is therefore given with a 95% percentile-bootstrap
interval. When several samples come from the same person (EEG epochs from one night, MRI
slices from one scan), resampling is done over those groups, not over individual samples,
so the interval reflects patient-to-patient variation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

FloatArray = NDArray[np.floating]
IntArray = NDArray[np.integer]


@dataclass(frozen=True, slots=True)
class Estimate:
    value: float
    low: float
    high: float

    def as_dict(self) -> dict[str, float]:
        return {"value": self.value, "ci_low": self.low, "ci_high": self.high}

    def __str__(self) -> str:
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap(
    metric: Callable[[NDArray[np.int64]], float],
    n_units: int,
    *,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> Estimate:
    """Percentile bootstrap of ``metric(indices)`` over ``n_units`` resampling units.

    ``metric`` receives an index array (with repeats) into the units and returns a float;
    samples where the metric is undefined (e.g. a class absent from the resample) should
    return ``nan`` and are skipped.
    """
    rng = np.random.default_rng(seed)
    point = metric(np.arange(n_units))
    stats = np.array([metric(rng.integers(0, n_units, n_units)) for _ in range(n_boot)])
    stats = stats[np.isfinite(stats)]
    if stats.size == 0:
        return Estimate(point, float("nan"), float("nan"))
    low, high = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return Estimate(float(point), float(low), float(high))


def mean_ci(values: NDArray[np.floating], *, n_boot: int = 1000, seed: int = 0) -> Estimate:
    """Bootstrap CI of the mean of per-unit scores (e.g. one Dice per scan)."""
    v = np.asarray(values, dtype=np.float64)

    def mean_at(idx: NDArray[np.int64]) -> float:
        return float(v[idx].mean())

    return bootstrap(mean_at, v.size, n_boot=n_boot, seed=seed)


def group_indices(groups: NDArray[np.generic]) -> list[NDArray[np.int64]]:
    """Sample indices belonging to each distinct group, in order of first appearance."""
    _, first, inverse = np.unique(groups, return_index=True, return_inverse=True)
    order = np.argsort(first)
    buckets: list[list[int]] = [[] for _ in order]
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    for i, g in enumerate(inverse):
        buckets[rank[g]].append(i)
    return [np.asarray(b, dtype=np.int64) for b in buckets]


def expand_groups(buckets: list[NDArray[np.int64]], picks: NDArray[np.int64]) -> NDArray[np.int64]:
    return np.concatenate([buckets[i] for i in picks]) if picks.size else np.empty(0, np.int64)


# --------------------------------------------------------------------------- multi-label


def safe_macro_auc(y_true: IntArray, y_score: FloatArray) -> float:
    """Macro AUROC over the labels that have both classes present (nan if none do)."""
    aucs = [
        roc_auc_score(y_true[:, j], y_score[:, j])
        for j in range(y_true.shape[1])
        if 0 < y_true[:, j].sum() < y_true.shape[0]
    ]
    return float(np.mean(aucs)) if aucs else float("nan")


def tune_thresholds(y_true: IntArray, y_score: FloatArray) -> FloatArray:
    """Per-label threshold maximising F1 on (validation) data."""
    grid = np.linspace(0.02, 0.98, 49)
    best = np.full(y_true.shape[1], 0.5)
    for j in range(y_true.shape[1]):
        f1s = [f1_score(y_true[:, j], y_score[:, j] >= t, zero_division=0.0) for t in grid]
        best[j] = grid[int(np.argmax(f1s))]
    return best


def multilabel_report(
    y_true: IntArray,
    y_score: FloatArray,
    labels: list[str],
    thresholds: FloatArray,
    groups: NDArray[np.generic] | None = None,
    *,
    n_boot: int = 1000,
) -> dict[str, object]:
    """Macro AUROC and F1 with (group-)bootstrap CIs, plus per-label scores.

    ``groups`` (e.g. patient ids) makes the bootstrap resample whole groups, so several
    recordings of one patient move together.
    """
    y_pred = (y_score >= thresholds).astype(int)
    n = y_true.shape[0]
    buckets = group_indices(groups) if groups is not None else None
    n_units = len(buckets) if buckets is not None else n

    def take(picks: NDArray[np.int64]) -> NDArray[np.int64]:
        return expand_groups(buckets, picks) if buckets is not None else picks

    def auc_at(picks: NDArray[np.int64]) -> float:
        idx = take(picks)
        return safe_macro_auc(y_true[idx], y_score[idx])

    def f1_at(picks: NDArray[np.int64]) -> float:
        idx = take(picks)
        return float(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0.0))

    per_label = {}
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0.0)
    for j, name in enumerate(labels):
        both = 0 < y_true[:, j].sum() < n
        negatives = y_true[:, j] == 0
        per_label[name] = {
            "auroc": float(roc_auc_score(y_true[:, j], y_score[:, j])) if both else None,
            "auprc": float(average_precision_score(y_true[:, j], y_score[:, j])) if both else None,
            "precision": float(p[j]),
            "recall": float(r[j]),
            "specificity": float(np.mean(y_pred[negatives, j] == 0)) if negatives.any() else None,
            "f1": float(f[j]),
            "threshold": float(thresholds[j]),
            "support": int(s[j]),
        }
    return {
        "n": n,
        "n_groups": n_units if buckets is not None else None,
        "macro_auroc": bootstrap(auc_at, n_units, n_boot=n_boot).as_dict(),
        "macro_f1": bootstrap(f1_at, n_units, n_boot=n_boot).as_dict(),
        "macro_auprc": float(
            np.mean([v["auprc"] for v in per_label.values() if v["auprc"] is not None])
        ),
        "per_label": per_label,
    }


# --------------------------------------------------------------------------- multi-class


def multiclass_report(
    y_true: IntArray,
    y_pred: IntArray,
    labels: list[str],
    groups: NDArray[np.generic] | None = None,
    *,
    n_boot: int = 1000,
) -> dict[str, object]:
    """Accuracy, macro-F1 and Cohen's kappa with (group-)bootstrap CIs, plus per-class scores."""
    k = len(labels)
    buckets = group_indices(groups) if groups is not None else None
    n_units = len(buckets) if buckets is not None else y_true.shape[0]

    def take(picks: NDArray[np.int64]) -> NDArray[np.int64]:
        return expand_groups(buckets, picks) if buckets is not None else picks

    def acc(picks: NDArray[np.int64]) -> float:
        idx = take(picks)
        return float(np.mean(y_true[idx] == y_pred[idx]))

    def mf1(picks: NDArray[np.int64]) -> float:
        idx = take(picks)
        return float(
            f1_score(y_true[idx], y_pred[idx], labels=range(k), average="macro", zero_division=0.0)
        )

    def kappa(picks: NDArray[np.int64]) -> float:
        idx = take(picks)
        return float(cohen_kappa_score(y_true[idx], y_pred[idx], labels=range(k)))

    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=range(k), average=None, zero_division=0.0
    )
    return {
        "n": int(y_true.shape[0]),
        "n_groups": n_units if buckets is not None else None,
        "accuracy": bootstrap(acc, n_units, n_boot=n_boot).as_dict(),
        "macro_f1": bootstrap(mf1, n_units, n_boot=n_boot).as_dict(),
        "cohen_kappa": bootstrap(kappa, n_units, n_boot=n_boot).as_dict(),
        "per_class": {
            name: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, name in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(k)).tolist(),
    }


# --------------------------------------------------------------------------- segmentation


def dice(pred: NDArray[np.bool_], target: NDArray[np.bool_]) -> float:
    """Dice coefficient; 1.0 when both masks are empty (BraTS convention)."""
    denom = int(pred.sum()) + int(target.sum())
    if denom == 0:
        return 1.0
    return 2.0 * int(np.logical_and(pred, target).sum()) / denom


def hausdorff95(
    pred: NDArray[np.bool_], target: NDArray[np.bool_], spacing: tuple[float, ...] | None = None
) -> float:
    """95th-percentile symmetric surface distance in physical units.

    Returns 0 when both masks are empty and ``nan`` when exactly one is (undefined; reported
    separately rather than replaced by an arbitrary penalty).
    """
    from scipy import ndimage

    if not pred.any() and not target.any():
        return 0.0
    if not pred.any() or not target.any():
        return float("nan")

    def surface(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        eroded = ndimage.binary_erosion(mask, iterations=1, border_value=0)
        return np.logical_and(mask, ~eroded)

    sp = spacing or (1.0,) * pred.ndim
    s_pred, s_tgt = surface(pred), surface(target)
    dt_tgt = ndimage.distance_transform_edt(~s_tgt, sampling=sp)
    dt_pred = ndimage.distance_transform_edt(~s_pred, sampling=sp)
    distances = np.concatenate([dt_tgt[s_pred], dt_pred[s_tgt]])
    return float(np.percentile(distances, 95))
