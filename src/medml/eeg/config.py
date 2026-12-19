"""Configuration for the Sleep-EDF sleep-staging pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from medml.core.config import StrictModel, TrainConfig

SLEEP_EDF_BASE_URL = "https://physionet-open.s3.amazonaws.com/sleep-edfx/1.0.0"


class EEGDataConfig(StrictModel):
    base_url: str = SLEEP_EDF_BASE_URL
    # Sleep Cassette subject ids (0-82; 78 subjects exist). ``null`` means all of them
    # ("Sleep-EDF-78"); ``[0, 1, ..., 19]`` is the older 20-subject benchmark subset.
    subjects: list[int] | None = None
    channels: list[str] = Field(default_factory=lambda: ["EEG Fpz-Cz"])
    epoch_seconds: int = 30
    sfreq: float = 100.0
    # Band-pass applied before epoching; ``null`` disables either edge.
    l_freq: float | None = 0.3
    h_freq: float | None = 35.0
    # Recordings are ~20 h long and mostly wake. Following common practice we keep only
    # this many minutes of wake before the first and after the last sleep epoch.
    trim_wake_minutes: int = Field(30, ge=0)
    clip_iqr: float = Field(20.0, gt=0, description="clip normalised signal at +/- this")
    # Subject-wise split: no subject appears in more than one partition.
    val_fraction: float = Field(0.1, gt=0, lt=0.5)
    test_fraction: float = Field(0.2, gt=0, lt=0.5)
    split_seed: int = 7


class EEGModelConfig(StrictModel):
    kind: Literal["cnn_lstm", "cnn"] = "cnn_lstm"
    seq_len: int = Field(20, ge=1, description="consecutive 30 s epochs per training sample")
    filters: int = Field(128, ge=8)
    hidden: int = Field(128, ge=8)
    rnn_layers: int = Field(1, ge=1)
    bidirectional: bool = True
    dropout: float = Field(0.5, ge=0, lt=1)


class EEGConfig(StrictModel):
    data: EEGDataConfig = Field(default_factory=EEGDataConfig)
    model: EEGModelConfig = Field(default_factory=EEGModelConfig)
    train: TrainConfig = Field(
        default_factory=lambda: TrainConfig(epochs=30, batch_size=32, lr=1e-3, patience=6)
    )
