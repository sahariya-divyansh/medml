"""Classical baseline: spectral features (Fourier transform) + gradient-boosted trees.

Sleep stages are defined by frequency content - slow delta waves in N3, alpha in relaxed
wake, sleep spindles (sigma, 12-15 Hz) in N2, mixed theta in N1 and REM - so the
textbook feature set is the power spectrum of each 30 s epoch:

* Welch power spectral density (4 s Hann windows, 50% overlap);
* log absolute and relative power in delta, theta, alpha, sigma and beta bands, plus the
  usual band ratios;
* spectral edge frequency (95%) and spectral entropy;
* time-domain statistics: standard deviation, Hjorth mobility and complexity,
  zero-crossing rate, skewness and kurtosis.

Two variants are trained: features of the epoch alone (comparable to the CNN-only
network) and with the features of the two epochs on either side appended (a hand-made
version of the context the LSTM learns).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew
from sklearn.ensemble import HistGradientBoostingClassifier

from medml.core.logging import get_logger
from medml.core.metrics import multiclass_report
from medml.core.paths import ProjectPaths
from medml.eeg.clean import STAGES
from medml.eeg.config import EEGConfig
from medml.eeg.train import CLASS_WEIGHTS, load_nights

log = get_logger(__name__)

PATHS = ProjectPaths("eeg")
BANDS = {"delta": (0.5, 4), "theta": (4, 8), "alpha": (8, 12), "sigma": (12, 15), "beta": (15, 30)}


def spectral_features(x: np.ndarray, fs: float) -> np.ndarray:
    """Features for ``(n_epochs, samples)`` single-channel epochs -> ``(n_epochs, n_feat)``."""
    freqs, psd = welch(x, fs=fs, nperseg=int(4 * fs), axis=-1)
    in_range = (freqs >= 0.5) & (freqs <= 30)
    total = psd[:, in_range].sum(axis=1) + 1e-12
    band = {
        k: psd[:, (freqs >= lo) & (freqs < hi)].sum(axis=1) + 1e-12 for k, (lo, hi) in BANDS.items()
    }
    feats = [np.log(v) for v in band.values()]
    feats += [v / total for v in band.values()]
    feats += [
        np.log(band["theta"] / band["delta"]),
        np.log(band["alpha"] / band["delta"]),
        np.log(band["sigma"] / band["delta"]),
        np.log((band["theta"] + band["alpha"]) / (band["beta"] + band["sigma"])),
    ]
    cum = np.cumsum(psd[:, in_range], axis=1) / total[:, None]
    feats.append(freqs[in_range][np.argmax(cum >= 0.95, axis=1)])
    p = psd[:, in_range] / total[:, None]
    feats.append(-(p * np.log(p + 1e-12)).sum(axis=1))

    d1, d2 = np.diff(x, axis=-1), np.diff(x, n=2, axis=-1)
    var0, var1, var2 = x.var(axis=-1) + 1e-12, d1.var(axis=-1) + 1e-12, d2.var(axis=-1) + 1e-12
    mobility = np.sqrt(var1 / var0)
    feats += [
        np.log(np.sqrt(var0)),
        mobility,
        np.sqrt(var2 / var1) / mobility,
        np.mean(np.diff(np.sign(x), axis=-1) != 0, axis=-1),
        skew(x, axis=-1),
        kurtosis(x, axis=-1),
    ]
    return np.stack(feats, axis=1).astype(np.float32)


def with_context(f: np.ndarray, k: int = 2) -> np.ndarray:
    """Append the features of the ``k`` previous and next epochs (edge-padded)."""
    padded = np.pad(f, ((k, k), (0, 0)), mode="edge")
    return np.concatenate([padded[i : i + f.shape[0]] for i in range(2 * k + 1)], axis=1)


def featurise_split(
    split: str, fs: float, context: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, gs = [], [], []
    for night, x, y in load_nights(split):
        f = spectral_features(x[:, 0].astype(np.float64), fs)
        if context:
            f = with_context(f, context)
        keep = y >= 0
        xs.append(f[keep])
        ys.append(y[keep])
        gs.append(np.full(int(keep.sum()), int(night[3:5])))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)


def run_baseline(cfg: EEGConfig) -> dict[str, Any]:
    fs = cfg.data.sfreq
    results: dict[str, Any] = {}
    for context in (0, 2):
        name = "gbm_context" if context else "gbm_epoch_only"
        x_tr, y_tr, _ = featurise_split("train", fs, context)
        x_te, y_te, g_te = featurise_split("test", fs, context)
        log.info(
            "%s: %d train / %d test epochs, %d features", name, len(y_tr), len(y_te), x_tr.shape[1]
        )
        clf = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.08,
            max_leaf_nodes=63,
            l2_regularization=1.0,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=cfg.train.seed,
        )
        clf.fit(x_tr, y_tr, sample_weight=np.asarray(CLASS_WEIGHTS)[y_tr])
        report = multiclass_report(y_te, clf.predict(x_te), list(STAGES), groups=g_te)
        report["model"] = f"spectral features + gradient boosting (context +/-{context})"
        results[name] = report
        log.info("%s accuracy %s macro-F1 %s", name, report["accuracy"], report["macro_f1"])
    out = PATHS.artifacts / "baseline_gbm"
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics_test.json").write_text(json.dumps(results, indent=2))
    return results
