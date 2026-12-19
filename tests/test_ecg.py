from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from medml.ecg.baseline import detect_r_peaks, record_features, rhythm_features
from medml.ecg.clean import clean_demographics, signal_qc, validate_schema
from medml.ecg.config import ECGModelConfig
from medml.ecg.labels import parse_scp_codes, task_labels
from medml.ecg.model import build_model
from medml.ecg.preprocess import build_vocab, multi_hot
from medml.ecg.train import random_windows, sliding_predict


@pytest.fixture
def statements() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "diagnostic": [True, True, True, False, False],
            "form": [False, False, True, True, False],
            "rhythm": [False, False, False, False, True],
            "diagnostic_class": ["NORM", "MI", "STTC", None, None],
            "diagnostic_subclass": ["NORM", "IMI", "NST_", None, None],
        },
        index=["NORM", "IMI", "NDT", "LVOLT", "SR"],
    )


def test_parse_scp_codes_is_safe() -> None:
    assert parse_scp_codes("{'NORM': 100.0, 'SR': 0.0}") == {"NORM": 100.0, "SR": 0.0}
    with pytest.raises(ValueError):
        parse_scp_codes("__import__('os')")


def test_task_labels(statements: pd.DataFrame) -> None:
    codes = {"IMI": 50.0, "NDT": 100.0, "LVOLT": 0.0, "SR": 0.0, "UNKNOWN": 100.0}
    assert task_labels(codes, statements, "superdiagnostic") == ["MI", "STTC"]
    assert task_labels(codes, statements, "subdiagnostic") == ["IMI", "NST_"]
    assert task_labels(codes, statements, "form") == ["LVOLT", "NDT"]
    assert task_labels(codes, statements, "rhythm") == ["SR"]
    assert task_labels(codes, statements, "superdiagnostic", min_likelihood=80) == ["STTC"]


def test_signal_qc_flags_problems() -> None:
    x = np.random.default_rng(0).normal(0, 0.3, (12, 1000)).astype(np.float32)
    assert signal_qc(x, 1e-3, 20)["qc_pass"]
    flat = x.copy()
    flat[3] = 0.1
    out = signal_qc(flat, 1e-3, 20)
    assert not out["qc_pass"] and out["flat_leads"] == "AVR"
    nan = x.copy()
    nan[0, 5] = np.nan
    assert signal_qc(nan, 1e-3, 20)["n_nonfinite"] == 1
    big = x.copy()
    big[0, 0] = 50
    assert not signal_qc(big, 1e-3, 20)["qc_pass"]


def test_schema_rejects_patient_leakage() -> None:
    cols = [
        "age",
        "sex",
        "height",
        "weight",
        "scp_codes",
        "filename_lr",
        "filename_hr",
        "validated_by_human",
        "baseline_drift",
        "static_noise",
        "burst_noise",
        "electrodes_problems",
        "pacemaker",
    ]
    df = pd.DataFrame(
        {
            "ecg_id": [1, 2],
            "patient_id": [7, 7],
            "strat_fold": [1, 10],
            **{c: [None, None] for c in cols},
        }
    )
    with pytest.raises(ValueError, match="more than one fold"):
        validate_schema(df)


def test_demographics() -> None:
    df = pd.DataFrame(
        {"age": [300.0, 40.0], "height": [50.0, 170.0], "weight": [70.0, 500.0], "sex": [0, 1]}
    )
    out = clean_demographics(df)
    assert out.age.tolist() == [90.0, 40.0]
    assert out.height.isna().tolist() == [True, False]
    assert out.weight.isna().tolist() == [False, True]
    assert out.sex.tolist() == ["male", "female"]


def test_vocab_and_multi_hot() -> None:
    labels = pd.Series([["MI"], ["MI", "NORM"], ["HYP"]])
    vocab, counts = build_vocab(labels, min_count=2)
    assert vocab == ["MI"] and counts["MI"] == 2
    y = multi_hot(pd.Series([["MI", "NORM"], ["NORM"]]), ["MI", "NORM"])
    assert y.tolist() == [[1, 1], [0, 1]]


@pytest.mark.parametrize("arch", ["resnet1d_wang", "xresnet1d"])
def test_models_forward(arch: str) -> None:
    model = build_model(ECGModelConfig(arch=arch, width=16, depth=2), n_leads=12, n_out=5)
    assert model(torch.randn(4, 12, 250)).shape == (4, 5)


def test_windows_and_sliding_predict(rng: np.random.Generator) -> None:
    x = rng.normal(size=(10, 12, 1000)).astype(np.float32)
    y = rng.integers(0, 2, (10, 5)).astype(np.float32)
    batches = list(random_windows(x, y, 4, 250, rng))
    assert len(batches) == 2  # last partial batch dropped
    xb, yb = batches[0]
    assert xb.shape == (4, 12, 250) and yb.shape == (4, 5)
    model = build_model(ECGModelConfig(width=8, depth=1), 12, 5).eval()
    probs = sliding_predict(model, x, 250, 125, torch.device("cpu"), batch_size=3)
    assert probs.shape == (10, 5) and ((probs >= 0) & (probs <= 1)).all()


def test_r_peak_detector_on_synthetic_rhythm() -> None:
    fs = 100
    t = np.arange(1000) / fs
    sig = np.zeros_like(t)
    for beat in np.arange(0.3, 10, 0.75):  # 80 bpm
        sig += 1.2 * np.exp(-(((t - beat) / 0.012) ** 2)) + 0.3 * np.exp(
            -(((t - beat - 0.25) / 0.06) ** 2)
        )
    peaks = detect_r_peaks(sig, fs)
    assert len(peaks) == 13
    _, hr, sdnn, _ = rhythm_features(sig, fs)
    assert hr == pytest.approx(80, abs=1.5) and sdnn < 0.02
    feats = record_features(np.tile(sig, (12, 1)), fs)
    assert feats.shape == (12 * 14 + 4,) and np.isfinite(feats).all()


def test_predict_record_resamples_and_returns_label_probabilities(tmp_path: Path) -> None:
    import wfdb

    from medml.core.training import save_checkpoint
    from medml.ecg.clean import LEADS
    from medml.ecg.config import ECGConfig
    from medml.ecg.preprocess import DataSpec, task_dir
    from medml.ecg.train import predict_record

    cfg = ECGConfig.model_validate({"model": {"width": 16, "depth": 1}})
    labels = ["CD", "HYP", "MI", "NORM", "STTC"]
    task_dir(cfg).mkdir(parents=True)
    DataSpec("superdiagnostic", labels, 100, [0.0] * 12, [0.2] * 12, {}).save(
        task_dir(cfg) / "spec.json"
    )
    save_checkpoint(tmp_path / "best.pt", build_model(cfg.model, 12, 5), labels=labels)

    t = np.arange(5000) / 500  # 10 s at 500 Hz: predict_record must resample to 100 Hz
    signal = np.stack([0.5 * np.sin(2 * np.pi * 1.2 * t + k) for k in range(12)], axis=1)
    wfdb.wrsamp(
        "rec",
        fs=500,
        units=["mV"] * 12,
        sig_name=list(LEADS),
        p_signal=signal,
        fmt=["16"] * 12,
        write_dir=str(tmp_path),
    )

    probs = predict_record(tmp_path / "rec.hea", tmp_path / "best.pt", cfg)
    assert list(probs) == labels
    assert all(0.0 <= p <= 1.0 for p in probs.values())


def test_subgroup_auroc_orders_groups_and_gives_intervals(rng: np.random.Generator) -> None:
    from medml.ecg.train import subgroup_auroc

    n = 400
    y = rng.integers(0, 2, (n, 2))
    p = np.clip(y * 0.5 + rng.uniform(0, 0.6, y.shape), 0, 1)
    meta = pd.DataFrame(
        {
            "age": rng.integers(20, 95, n),
            "sex": rng.choice(["female", "male"], n),
            "patient_id": rng.integers(0, 300, n),
        }
    )
    out = subgroup_auroc(y, p, meta)
    assert list(out["age"]) == ["<40", "40-59", "60-74", "75+"]
    assert list(out["sex"]) == ["female", "male"]
    for group in (*out["age"].values(), *out["sex"].values()):
        assert group["ci_low"] <= group["macro_auroc"] <= group["ci_high"]
