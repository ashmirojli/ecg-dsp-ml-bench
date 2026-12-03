"""Non-dilated causal 1D-CNN baseline for fair Stage 3 ablation against CausalTCN."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.tcn import CausalConv1d


class CausalCNNBaseline(nn.Module):
    """Plain stacked causal 1D-CNN (dilation=1) matching TCN depth/channel budget."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: list[int] | tuple[int, ...] = (32, 32, 32, 32, 32),
        kernel_size: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        layers = []
        c_in = in_channels
        for c_out in channels:
            layers.append(CausalConv1d(c_in, c_out, kernel_size=kernel_size, dilation=1))
            layers.append(nn.BatchNorm1d(c_out))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            c_in = c_out

        self.backbone = nn.Sequential(*layers)
        self.head = nn.Conv1d(c_in, 1, kernel_size=1)
        self.receptive_field = 1 + (kernel_size - 1) * len(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (B, T)."""
        return self.head(self.backbone(x)).squeeze(1)
