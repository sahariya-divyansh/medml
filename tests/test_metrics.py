import numpy as np
import pytest

from medml.core.metrics import (
    bootstrap,
    dice,
    group_indices,
    hausdorff95,
    multiclass_report,
    multilabel_report,
    safe_macro_auc,
    tune_thresholds,
)


def test_dice_edge_cases() -> None:
    a = np.zeros((4, 4), bool)
    assert dice(a, a) == 1.0  # both empty
    b = a.copy()
    b[0, 0] = True
    assert dice(b, a) == 0.0
    assert dice(b, b) == 1.0
    c = b.copy()
    c[0, 1] = True
    assert dice(b, c) == pytest.approx(2 / 3)


def test_hausdorff95_on_shifted_squares() -> None:
    a = np.zeros((40, 40), bool)
    a[10:20, 10:20] = True
    b = np.roll(a, 3, axis=0)
    assert hausdorff95(a, a) == 0.0
    assert hausdorff95(a, b) == pytest.approx(3.0, abs=0.01)
    assert hausdorff95(a, b, spacing=(2.0, 1.0)) == pytest.approx(6.0, abs=0.01)
    assert np.isnan(hausdorff95(a, np.zeros_like(a)))
    assert hausdorff95(np.zeros_like(a), np.zeros_like(a)) == 0.0


def test_bootstrap_interval_contains_point(rng: np.random.Generator) -> None:
    x = rng.normal(5, 1, 500)
    est = bootstrap(lambda idx: float(x[idx].mean()), x.size, n_boot=300)
    assert est.low < est.value < est.high
    assert est.high - est.low < 0.3


def test_group_indices_preserve_order() -> None:
    groups = np.array([3, 3, 1, 1, 1, 2])
    assert [g.tolist() for g in group_indices(groups)] == [[0, 1], [2, 3, 4], [5]]


def test_multiclass_perfect_and_grouped() -> None:
    y = np.array([0, 1, 2, 3, 4] * 20)
    rep = multiclass_report(
        y, y, ["W", "N1", "N2", "N3", "REM"], groups=np.repeat(np.arange(10), 10), n_boot=50
    )
    assert rep["accuracy"]["value"] == 1.0
    assert rep["cohen_kappa"]["value"] == pytest.approx(1.0)
    assert rep["n_groups"] == 10
    assert np.trace(np.asarray(rep["confusion_matrix"])) == 100


def test_multilabel_report_and_thresholds(rng: np.random.Generator) -> None:
    y = rng.integers(0, 2, (300, 3))
    scores = np.clip(y * 0.6 + rng.uniform(0, 0.5, y.shape), 0, 1)
    th = tune_thresholds(y, scores)
    assert th.shape == (3,) and ((th > 0) & (th < 1)).all()
    rep = multilabel_report(y, scores, ["a", "b", "c"], th, n_boot=50)
    assert rep["macro_auroc"]["value"] > 0.9
    assert set(rep["per_label"]) == {"a", "b", "c"}
    assert all(0 <= v["specificity"] <= 1 for v in rep["per_label"].values())


def test_multilabel_report_group_bootstrap(rng: np.random.Generator) -> None:
    y = rng.integers(0, 2, (300, 3))
    scores = np.clip(y * 0.6 + rng.uniform(0, 0.5, y.shape), 0, 1)
    patients = np.repeat(np.arange(100), 3)  # three recordings per patient
    rep = multilabel_report(y, scores, ["a", "b", "c"], np.full(3, 0.5), patients, n_boot=50)
    assert rep["n"] == 300 and rep["n_groups"] == 100
    auc = rep["macro_auroc"]
    assert auc["ci_low"] <= auc["value"] <= auc["ci_high"]


def test_safe_macro_auc_skips_constant_labels() -> None:
    y = np.array([[0, 1], [1, 1], [0, 1], [1, 1]])
    s = np.array([[0.1, 0.5], [0.9, 0.5], [0.2, 0.5], [0.8, 0.5]])
    assert safe_macro_auc(y, s) == 1.0
