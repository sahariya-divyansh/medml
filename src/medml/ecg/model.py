"""1D convolutional networks for 12-lead ECGs.

``resnet1d_wang`` follows the residual baseline of Wang et al. (2017), which the PTB-XL
benchmark (Strodthoff et al., 2020) found to be among the strongest single models.
``xresnet1d`` is a deeper bag-of-tricks ResNet (He et al., 2019) adapted to 1D, with a
down-sampling stem; it is cheaper per sample at equal width.

Both end in concat pooling (average + max over time) and a small MLP head, as in the
benchmark's fastai implementation, and output one logit per label (multi-label).
"""

from __future__ import annotations

import torch
from torch import nn

from medml.ecg.config import ECGModelConfig


def conv_bn(cin: int, cout: int, k: int, stride: int = 1, act: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv1d(cin, cout, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout),
    ]
    if act:
        layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class BasicBlock1d(nn.Module):
    def __init__(self, cin: int, cout: int, kernels: tuple[int, int] = (5, 3), stride: int = 1):
        super().__init__()
        self.body = nn.Sequential(
            conv_bn(cin, cout, kernels[0], stride), conv_bn(cout, cout, kernels[1], act=False)
        )
        self.shortcut: nn.Module = (
            nn.Identity()
            if cin == cout and stride == 1
            else nn.Sequential(
                nn.AvgPool1d(stride, ceil_mode=True) if stride > 1 else nn.Identity(),
                conv_bn(cin, cout, 1, act=False),
            )
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.shortcut(x))


class ConcatPool1d(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x.mean(dim=-1), x.amax(dim=-1)], dim=1)


def head(features: int, n_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        ConcatPool1d(),
        nn.BatchNorm1d(2 * features),
        nn.Dropout(dropout / 2),
        nn.Linear(2 * features, features),
        nn.ReLU(inplace=True),
        nn.BatchNorm1d(features),
        nn.Dropout(dropout),
        nn.Linear(features, n_out),
    )


class ResNet1dWang(nn.Module):
    def __init__(
        self, n_leads: int, n_out: int, width: int = 128, depth: int = 3, dropout: float = 0.2
    ):
        super().__init__()
        self.stem = conv_bn(n_leads, width, 7)
        self.blocks = nn.Sequential(*[BasicBlock1d(width, width) for _ in range(depth)])
        self.head = head(width, n_out, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.stem(x)))


class XResNet1d(nn.Module):
    def __init__(
        self, n_leads: int, n_out: int, width: int = 64, depth: int = 3, dropout: float = 0.2
    ):
        super().__init__()
        self.stem = nn.Sequential(
            conv_bn(n_leads, 32, 5, stride=2),
            conv_bn(32, 32, 5),
            conv_bn(32, width, 5),
            nn.MaxPool1d(3, stride=2, padding=1),
        )
        stages: list[nn.Module] = []
        cin = width
        for i in range(depth):
            cout = width * 2 ** min(i, 2)
            stride = 1 if i == 0 else 2
            stages += [BasicBlock1d(cin, cout, stride=stride), BasicBlock1d(cout, cout)]
            cin = cout
        self.stages = nn.Sequential(*stages)
        self.head = head(cin, n_out, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.stages(self.stem(x)))


def build_model(cfg: ECGModelConfig, n_leads: int, n_out: int) -> nn.Module:
    if cfg.arch == "resnet1d_wang":
        return ResNet1dWang(n_leads, n_out, cfg.width, cfg.depth, cfg.dropout)
    return XResNet1d(n_leads, n_out, cfg.width, cfg.depth, cfg.dropout)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
