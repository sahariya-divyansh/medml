"""Sleep-staging network: a per-epoch CNN followed by a sequence model over the night.

The CNN (after TinySleepNet, Supratak & Guo 2020) turns each 30 s epoch into a feature
vector. The first convolution has a wide kernel (0.5 s) and stride, so it acts as a
learned filter bank over the frequency bands that define sleep stages (delta, theta,
alpha, spindles). A bidirectional LSTM then reads the sequence of epoch features, so the
prediction for each epoch can use what came before and after it - which is how human
scorers work (e.g. N1 is judged by its transition from wake, REM by its surroundings).

``kind="cnn"`` drops the LSTM and classifies each epoch alone; it is kept as an ablation
to measure what the sequence context adds.
"""

from __future__ import annotations

import torch
from torch import nn

from medml.eeg.config import EEGModelConfig


class EpochEncoder(nn.Module):
    def __init__(self, in_channels: int, filters: int, dropout: float, samples: int = 3000):
        super().__init__()

        def conv(cin: int, k: int, stride: int = 1) -> list[nn.Module]:
            return [
                nn.Conv1d(cin, filters, k, stride=stride, padding=k // 2, bias=False),
                nn.BatchNorm1d(filters),
                nn.ReLU(inplace=True),
            ]

        self.net = nn.Sequential(
            *conv(in_channels, 50, stride=6),
            nn.MaxPool1d(8, 8),
            nn.Dropout(dropout),
            *conv(filters, 8),
            *conv(filters, 8),
            *conv(filters, 8),
            nn.MaxPool1d(4, 4),
            nn.Flatten(),
            nn.Dropout(dropout),
        )
        with torch.no_grad():
            self.out_features = int(self.net(torch.zeros(2, in_channels, samples)).shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SleepStager(nn.Module):
    """Input ``(batch, seq_len, channels, samples)``; output ``(batch, seq_len, n_classes)``."""

    def __init__(
        self, cfg: EEGModelConfig, in_channels: int, n_classes: int = 5, samples: int = 3000
    ):
        super().__init__()
        self.encoder = EpochEncoder(in_channels, cfg.filters, cfg.dropout, samples)
        d = self.encoder.out_features
        self.rnn: nn.LSTM | None = None
        if cfg.kind == "cnn_lstm":
            self.rnn = nn.LSTM(
                d,
                cfg.hidden,
                num_layers=cfg.rnn_layers,
                batch_first=True,
                bidirectional=cfg.bidirectional,
                dropout=cfg.dropout if cfg.rnn_layers > 1 else 0.0,
            )
            d = cfg.hidden * (2 if cfg.bidirectional else 1)
        self.dropout = nn.Dropout(cfg.dropout)
        self.classifier = nn.Linear(d, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, length = x.shape[:2]
        feats = self.encoder(x.flatten(0, 1)).view(b, length, -1)
        if self.rnn is not None:
            feats, _ = self.rnn(feats)
        return self.classifier(self.dropout(feats))
