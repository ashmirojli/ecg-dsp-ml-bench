"""Reusable PyTorch training and causal inference utilities for Stage 3 models."""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from models.cnn_baseline import CausalCNNBaseline
from models.tcn import CausalTCN, count_parameters


class WindowedECGDataset(Dataset):
    """Slices causally normalized (C, T) streams and targets into fixed windows."""

    def __init__(
        self,
        streams: list[tuple[np.ndarray, np.ndarray]],
        window_samples: int,
        stride_samples: int,
        warmup_samples: int = 720,
    ) -> None:
        self.streams = streams
        self.window_samples = window_samples
        self.index_map: list[tuple[int, int]] = []

        for s_idx, (x, _) in enumerate(streams):
            n = x.shape[1]
            for start in range(warmup_samples, n - window_samples + 1, stride_samples):
                self.index_map.append((s_idx, start))

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        s_idx, start = self.index_map[idx]
        x, y = self.streams[s_idx]
        end = start + self.window_samples
        return (
            torch.from_numpy(x[:, start:end].copy()).float(),
            torch.from_numpy(y[start:end].copy()).float(),
        )


@dataclass
class TrainResult:
    """Trained Stage 3 model and profiling metadata."""

    model: nn.Module
    n_params: int
    train_time_sec: float
    epochs_ran: int
    best_val_loss: float
    device_used: str


def resolve_device(device_arg: str = "auto") -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def build_stage3_model(arch: str, in_channels: int, cfg: dict[str, Any]) -> nn.Module:
    nn_cfg = cfg["stage3_nn"]
    if arch == "tcn":
        t = nn_cfg["tcn"]
        return CausalTCN(
            in_channels=in_channels,
            channels=t["channels"],
            kernel_size=int(t["kernel_size"]),
            dilations=t["dilations"],
            dropout=float(t["dropout"]),
        )
    if arch == "cnn":
        c = nn_cfg["cnn_baseline"]
        return CausalCNNBaseline(
            in_channels=in_channels,
            channels=c["channels"],
            kernel_size=int(c["kernel_size"]),
            dropout=float(c["dropout"]),
        )
    raise ValueError(f"Unknown Stage 3 architecture {arch!r}; expected 'tcn' or 'cnn'.")


def train_beat_model(
    train_streams: list[tuple[np.ndarray, np.ndarray]],
    val_streams: list[tuple[np.ndarray, np.ndarray]] | None,
    in_channels: int,
    cfg: dict[str, Any],
    arch: str = "tcn",
    device_arg: str = "auto",
    seed: int | None = None,
    epochs_override: int | None = None,
    pos_weight_val: float | None = None,
) -> TrainResult:
    """Train a CausalTCN or CausalCNNBaseline on windowed streams (with AMP on CUDA)."""
    use_seed = int(cfg["seed"] if seed is None else seed)
    torch.manual_seed(use_seed)
    np.random.seed(use_seed)

    device = resolve_device(device_arg)
    fs = int(cfg["data"]["fs"])
    win_samples = int(round(float(cfg["windowing"]["window_sec"]) * fs))
    stride_samples = int(round(float(cfg["windowing"]["stride_sec"]) * fs))
    warmup_samples = int(round(float(cfg["windowing"]["anc_warmup_sec"]) * fs))

    train_ds = WindowedECGDataset(train_streams, win_samples, stride_samples, warmup_samples)
    tr_cfg = cfg["stage3_nn"]["training"]
    batch_size = int(tr_cfg["batch_size"])
    epochs = int(epochs_override if epochs_override is not None else tr_cfg["epochs"])
    lr = float(tr_cfg["lr"])
    wd = float(tr_cfg["weight_decay"])
    patience = int(tr_cfg["early_stopping_patience"])
    pw = float(cfg["stage3_nn"].get("pos_weight", 1.5) if pos_weight_val is None else pos_weight_val)

    use_cuda = device.type == "cuda"
    n_workers = 2 if (use_cuda and sys.platform != "win32") else 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, drop_last=False,
        pin_memory=use_cuda, num_workers=n_workers,
    )
    val_loader = None
    if val_streams:
        val_ds = WindowedECGDataset(val_streams, win_samples, stride_samples, warmup_samples)
        if len(val_ds) > 0:
            val_loader = DataLoader(
                val_ds, batch_size=batch_size, shuffle=False, drop_last=False,
                pin_memory=use_cuda, num_workers=n_workers,
            )

    model = build_stage3_model(arch, in_channels, cfg).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    epochs_ran = 0

    t0 = time.perf_counter()
    for epoch in range(epochs):
        ep_t0 = time.perf_counter()
        epochs_ran = epoch + 1
        model.train()
        train_loss_sum = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=use_cuda)
            yb = yb.to(device, non_blocking=use_cuda)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.item())
            n_batches += 1
        scheduler.step()

        train_loss = train_loss_sum / max(n_batches, 1)
        if val_loader is not None:
            model.eval()
            val_loss_sum = 0.0
            v_batches = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device, non_blocking=use_cuda)
                    yb = yb.to(device, non_blocking=use_cuda)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        val_loss_sum += float(criterion(model(xb), yb).item())
                    v_batches += 1
            metric_loss = val_loss_sum / max(v_batches, 1)
        else:
            metric_loss = train_loss

        print(
            f"  [Epoch {epochs_ran:02d}/{epochs:02d}] train={train_loss:.4f} val={metric_loss:.4f} "
            f"({time.perf_counter() - ep_t0:.1f}s)",
            flush=True,
        )

        if metric_loss < best_loss - 1e-4:
            best_loss = metric_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if val_loader is not None and no_improve >= patience:
                break

    train_time = time.perf_counter() - t0
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return TrainResult(
        model=model,
        n_params=count_parameters(model),
        train_time_sec=float(train_time),
        epochs_ran=epochs_ran,
        best_val_loss=float(best_loss),
        device_used=str(device),
    )


@torch.no_grad()
def predict_record_probs(
    model: nn.Module,
    x_stream: np.ndarray,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Run strictly causal full-record inference returning R-peak probabilities [0, 1]."""
    model.eval()
    dev = torch.device(device)
    xt = torch.from_numpy(x_stream[None, :, :]).float().to(dev)
    logits = model(xt).squeeze(0)
    probs = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    return probs
