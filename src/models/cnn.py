"""
CIFAR-10 CNN Architecture
=========================
3 convolutional blocks → 2 fully-connected layers → 10-class output.
Each conv block uses BatchNorm + ReLU + Dropout2d.
"""
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv2d → BatchNorm2d → ReLU (double-layer block)."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.block(x))


class CIFAR10CNN(nn.Module):
    """
    CNN classifier for CIFAR-10.

    Architecture:
        Block-1 : 3  → 32  ch, 32×32 → 16×16  (MaxPool)
        Block-2 : 32 → 64  ch, 16×16 → 8×8    (MaxPool)
        Block-3 : 64 → 128 ch, 8×8   → 4×4    (MaxPool)
        FC      : 2048 → fc_layers → 10
    """

    def __init__(
        self,
        num_classes: int = 10,
        dropout: float = 0.3,
        fc_layers: List[int] = None,
    ):
        super().__init__()
        fc_layers = fc_layers or [512, 256]

        self.features = nn.Sequential(
            ConvBlock(3,   32,  dropout=0.10),
            nn.MaxPool2d(2, 2),

            ConvBlock(32,  64,  dropout=0.20),
            nn.MaxPool2d(2, 2),

            ConvBlock(64,  128, dropout=0.30),
            nn.MaxPool2d(2, 2),
        )

        # Fully-connected head
        prev = 128 * 4 * 4  # = 2048
        layers: List[nn.Module] = []
        for hidden in fc_layers:
            layers += [
                nn.Linear(prev, hidden),
                nn.BatchNorm1d(hidden),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev = hidden
        layers.append(nn.Linear(prev, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(self.forward(x), dim=1)


def build_model(cfg: dict) -> CIFAR10CNN:
    """Instantiate the model from a config dict."""
    arch = cfg.get("model", {}).get("architecture", {})
    return CIFAR10CNN(
        num_classes=cfg.get("model", {}).get("num_classes", 10),
        dropout=arch.get("dropout", 0.3),
        fc_layers=arch.get("fc_layers", [512, 256]),
    )
