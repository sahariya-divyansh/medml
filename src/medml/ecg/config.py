"""Configuration for the PTB-XL ECG classification pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from medml.core.config import StrictModel, TrainConfig

PTBXL_BASE_URL = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3"

Task = Literal["superdiagnostic", "subdiagnostic", "diagnostic", "form", "rhythm"]


class ECGDataConfig(StrictModel):
    base_url: str = PTBXL_BASE_URL
    sampling_rate: Literal[100, 500] = 100
    task: Task = "superdiagnostic"
    # PTB-XL annotates each SCP statement with a likelihood (0-100). The benchmark paper
    # keeps every statement regardless of likelihood; raise this to train on confident
    # labels only.
    min_likelihood: float = Field(0.0, ge=0, le=100)
    # The dataset ships a patient-wise, label-stratified 10-fold split. Folds 9 and 10 were
    # validated by a cardiologist and are the recommended validation and test folds.
    train_folds: list[int] = Field(default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8])
    val_folds: list[int] = Field(default_factory=lambda: [9])
    test_folds: list[int] = Field(default_factory=lambda: [10])
    # Cleaning: recordings with a dead (flat) lead or a physiologically implausible
    # amplitude are dropped from *training* only. Validation and test stay untouched so
    # scores remain comparable with published results.
    flatline_std_mv: float = Field(1e-3, ge=0)
    max_abs_mv: float = Field(20.0, gt=0)
    min_label_count: int = Field(10, ge=1, description="drop labels rarer than this in train")


class ECGModelConfig(StrictModel):
    arch: Literal["resnet1d_wang", "xresnet1d"] = "resnet1d_wang"
    width: int = Field(128, ge=8)
    depth: int = Field(3, ge=1, description="residual stages (xresnet1d) / blocks (wang)")
    dropout: float = Field(0.2, ge=0, lt=1)
    # Train on random 2.5 s crops; at inference slide the window over the 10 s record and
    # average the window probabilities (as in the PTB-XL benchmark).
    window_seconds: float = Field(2.5, gt=0)
    eval_stride_seconds: float = Field(1.25, gt=0)


class ECGConfig(StrictModel):
    data: ECGDataConfig = Field(default_factory=ECGDataConfig)
    model: ECGModelConfig = Field(default_factory=ECGModelConfig)
    train: TrainConfig = Field(
        default_factory=lambda: TrainConfig(epochs=40, batch_size=128, lr=3e-3, patience=8)
    )
