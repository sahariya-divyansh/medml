from pathlib import Path

import numpy as np
import pytest
import torch

from medml.eeg.baseline import spectral_features, with_context
from medml.eeg.clean import UNSCORED, annotations_to_epochs, trim_wake
from medml.eeg.config import EEGConfig, EEGModelConfig
from medml.eeg.model import SleepStager
from medml.eeg.preprocess import robust_normalise, subject_split
from medml.eeg.train import predict_night, sequence_batches


def test_annotations_map_to_aasm() -> None:
    onsets = np.array([0.0, 60.0, 90.0, 150.0, 180.0])
    durs = np.array([60.0, 30.0, 60.0, 30.0, 30.0])
    desc = ["Sleep stage W", "Sleep stage 1", "Sleep stage 4", "Sleep stage ?", "Sleep stage R"]
    labels, counts, misaligned = annotations_to_epochs(onsets, durs, desc, 30)
    assert labels.tolist() == [0, 0, 1, 3, 3, UNSCORED, 4]
    assert counts["Sleep stage 4"] == 2 and misaligned == 0


def test_misaligned_and_unknown_annotations() -> None:
    _, _, misaligned = annotations_to_epochs(
        np.array([0.0, 45.0]), np.array([45.0, 30.0]), ["Sleep stage W", "Sleep stage 2"], 30
    )
    assert misaligned == 2
    with pytest.raises(ValueError, match="unknown"):
        annotations_to_epochs(np.array([0.0]), np.array([30.0]), ["Lights off"], 30)


def test_trim_wake() -> None:
    labels = np.array([0] * 100 + [2] * 10 + [0] * 100)
    assert trim_wake(labels, 60) == (40, 170)
    assert trim_wake(np.zeros(10, int), 60) == (0, 0)


def test_robust_normalise_ignores_outliers(rng: np.random.Generator) -> None:
    x = rng.normal(0, 10, (1, 10_000))
    x[0, :10] = 1e6
    z = robust_normalise(x, clip=20)
    assert np.abs(np.median(z)) < 0.05 and z.max() == 20


def test_subject_split_is_disjoint_and_complete() -> None:
    subjects = np.repeat(np.arange(30), 2)
    split = subject_split(subjects, EEGConfig())
    assert set(split) == set(range(30))
    counts = {k: sum(v == k for v in split.values()) for k in ("train", "val", "test")}
    assert counts == {"train": 21, "val": 3, "test": 6}


@pytest.mark.parametrize("kind", ["cnn", "cnn_lstm"])
def test_model_shapes(kind: str) -> None:
    model = SleepStager(EEGModelConfig(kind=kind, filters=8, hidden=8), in_channels=2)
    assert model(torch.randn(3, 5, 2, 3000)).shape == (3, 5, 5)


def test_sequences_and_overlapping_inference(rng: np.random.Generator) -> None:
    nights = [("SC4001", rng.normal(size=(50, 1, 3000)).astype(np.float16), rng.integers(0, 5, 50))]
    xb, yb = next(iter(sequence_batches(nights, 10, 2, rng)))
    assert xb.shape == (2, 10, 1, 3000) and yb.shape == (2, 10)
    model = SleepStager(EEGModelConfig(filters=8, hidden=8), 1).eval()
    probs = predict_night(model, nights[0][1], 10, torch.device("cpu"))
    assert probs.shape == (50, 5) and np.allclose(probs.sum(1), 1, atol=1e-5)
    short = predict_night(model, nights[0][1][:4], 10, torch.device("cpu"))
    assert short.shape == (4, 5)


def test_spectral_features_find_the_right_band() -> None:
    t = np.arange(3000) / 100
    slow, spindle = np.sin(2 * np.pi * 2 * t), np.sin(2 * np.pi * 13.5 * t)
    f = spectral_features(np.stack([slow, spindle]), 100.0)
    rel = f[:, 5:10]  # relative delta, theta, alpha, sigma, beta
    assert rel[0].argmax() == 0 and rel[1].argmax() == 3
    assert with_context(f, 2).shape == (2, f.shape[1] * 5)


def test_stage_recording_resamples_and_covers_the_whole_night(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End-to-end inference on a fake 2 h recording at 200 Hz (the model expects 100 Hz)."""
    import mne

    from medml.core.training import save_checkpoint
    from medml.eeg.clean import STAGES
    from medml.eeg.inference import stage_recording
    from medml.eeg.train import build

    fs, hours = 200.0, 2
    t = np.arange(int(hours * 3600 * fs)) / fs
    signal = 30e-6 * np.sin(2 * np.pi * 2.0 * t) + 5e-6 * np.random.default_rng(0).normal(
        size=t.size
    )
    raw = mne.io.RawArray(
        np.stack([signal, signal]), mne.create_info(["EEG Fpz-Cz", "EOG"], fs, "eeg"), verbose=0
    )

    def fake_read_raw_edf(path: object, **kwargs: object) -> mne.io.BaseRaw:
        return raw.copy()

    monkeypatch.setattr(mne.io, "read_raw_edf", fake_read_raw_edf)
    cfg = EEGConfig.model_validate({"model": {"filters": 8, "hidden": 8, "seq_len": 4}})
    save_checkpoint(tmp_path / "best.pt", build(cfg))

    out = stage_recording(tmp_path / "night.edf", cfg, tmp_path / "best.pt")

    n_epochs = hours * 3600 // 30
    assert len(out["hypnogram"]) == n_epochs
    assert set(out["hypnogram"]) <= set(STAGES)
    start, end = out["sleep_window_epochs"]
    assert 0 <= start < end <= n_epochs
    assert sum(out["minutes_per_stage"].values()) == pytest.approx(hours * 60)
