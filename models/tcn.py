"""Strictly causal 1D Temporal Convolutional Network (TCN) for R-peak probability estimation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Module):
    """1D convolution padded strictly on the left so y[t] depends only on x[<= t]."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
    ) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            dilation=dilation,
            padding=0,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.left_pad > 0:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x)


class CausalTCNBlock(nn.Module):
    """Two-layer dilated causal residual block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = CausalConv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.norm2 = nn.BatchNorm1d(out_channels)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.conv1(x)))
        h = self.drop(h)
        h = F.gelu(self.norm2(self.conv2(h)))
        h = self.drop(h)
        return F.gelu(h + self.skip(x))


class CausalTCN(nn.Module):
    """Small causal 1D-TCN mapping 1-ch or 2-ch ECG streams to per-sample R-peak logits."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: list[int] | tuple[int, ...] = (32, 32, 32, 32, 32),
        kernel_size: int = 7,
        dilations: list[int] | tuple[int, ...] = (1, 2, 4, 8, 16),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if len(channels) != len(dilations):
            raise ValueError("channels and dilations must have the same length.")

        blocks = []
        c_in = in_channels
        for c_out, dil in zip(channels, dilations):
            blocks.append(CausalTCNBlock(c_in, c_out, kernel_size, dil, dropout=dropout))
            c_in = c_out

        self.network = nn.Sequential(*blocks)
        self.head = nn.Conv1d(c_in, 1, kernel_size=1)
        self.receptive_field = 1 + 2 * (kernel_size - 1) * sum(dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw logits of shape (B, T) for BCEWithLogitsLoss."""
        feat = self.network(x)
        return self.head(feat).squeeze(1)


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
