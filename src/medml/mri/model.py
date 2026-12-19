"""2D U-Net (Ronneberger et al., 2015) and the Dice + BCE loss.

The network takes the four MRI modalities of an axial slice as input channels and
predicts three *overlapping* binary maps - whole tumour (WT), tumour core (TC) and
enhancing tumour (ET) - with a sigmoid per channel. Predicting the nested BraTS regions
directly optimises what is evaluated, instead of the four mutually exclusive raw labels.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from medml.mri.config import MRIModelConfig


class DoubleConv(nn.Sequential):
    def __init__(self, cin: int, cout: int, dropout: float = 0.0):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Dropout2d(dropout) if dropout else nn.Identity(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.LeakyReLU(0.01, inplace=True),
        )


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base: int = 16,
        depth: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        widths = [base * 2**i for i in range(depth + 1)]
        self.down = nn.ModuleList([DoubleConv(in_channels, widths[0])])
        self.down.extend(DoubleConv(widths[i], widths[i + 1]) for i in range(depth - 1))
        self.bottleneck = DoubleConv(widths[depth - 1], widths[depth], dropout)
        self.up = nn.ModuleList(
            nn.ConvTranspose2d(widths[i + 1], widths[i], 2, stride=2)
            for i in reversed(range(depth))
        )
        self.dec = nn.ModuleList(
            DoubleConv(2 * widths[i], widths[i]) for i in reversed(range(depth))
        )
        self.head = nn.Conv2d(widths[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = F.max_pool2d(x, 2)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips), strict=True):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x)


def build_model(cfg: MRIModelConfig) -> UNet:
    return UNet(4, 3, cfg.base_channels, cfg.depth, cfg.dropout)


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice (per region, over the whole batch) plus binary cross-entropy.

    Dice handles the extreme foreground/background imbalance (tumour is ~1-5% of a slice);
    BCE keeps gradients well-behaved early in training and on tumour-free slices.
    """
    probs = torch.sigmoid(logits)
    dims = (0, 2, 3)
    inter = (probs * target).sum(dims)
    denom = probs.sum(dims) + target.sum(dims)
    dice = 1 - ((2 * inter + smooth) / (denom + smooth)).mean()
    return dice + F.binary_cross_entropy_with_logits(logits, target)
