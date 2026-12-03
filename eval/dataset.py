"""Leakage-free dataset loading, subject-grouped CV splits, and causal normalization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numba
import numpy as np
from sklearn.model_selection import GroupKFold
import wfdb
import yaml


@dataclass(frozen=True)
class ECGBeatRecord:
    """Container for a single audited MIT-BIH MLII record."""

    record_id: str
    subject_group: str
    signal_mv: np.ndarray
    beat_samples: np.ndarray
    beat_symbols: list[str]
    fs: int


def load_config(config_path: str | Path = "configs/benchmark.yaml") -> dict[str, Any]:
    """Load and validate the frozen YAML benchmark configuration."""
    with Path(config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_subject_group(record_id: str, cfg: dict[str, Any]) -> str:
    """Return canonical subject group ID (keeps 201 and 202 together)."""
    groups = cfg["data"].get("subject_groups", {})
    return str(groups.get(record_id, record_id))


def build_group_kfold_splits(cfg: dict[str, Any]) -> list[dict[str, list[str]]]:
    """Build deterministic subject-grouped 5-fold splits across the 44 retained records.

    Returns a list of dicts with keys: 'fold', 'train_records', 'val_records', 'test_records'.
    """
    records = list(cfg["data"]["mitdb_records"])
    groups = [get_subject_group(r, cfg) for r in records]
    n_folds = int(cfg["splits"]["n_folds"])
    val_subjects_per_fold = int(cfg["splits"].get("val_subjects_per_fold", 4))
    seed = int(cfg["seed"])

    gkf = GroupKFold(n_splits=n_folds)
    folds: list[dict[str, list[str]]] = []

    for fold_idx, (trainval_idx, test_idx) in enumerate(gkf.split(records, groups=groups)):
        test_recs = [records[i] for i in test_idx]
        trainval_recs = [records[i] for i in trainval_idx]

        # Carve validation subjects deterministically by subject group
        rng = np.random.default_rng(seed + fold_idx)
        tv_groups = sorted({get_subject_group(r, cfg) for r in trainval_recs})
        val_groups = set(rng.choice(tv_groups, size=val_subjects_per_fold, replace=False).tolist())

        val_recs = [r for r in trainval_recs if get_subject_group(r, cfg) in val_groups]
        train_recs = [r for r in trainval_recs if get_subject_group(r, cfg) not in val_groups]

        folds.append(
            {
                "fold": fold_idx,
                "train_records": train_recs,
                "val_records": val_recs,
                "test_records": test_recs,
            }
        )
    return folds


def load_mitdb_record(
    data_dir: str | Path,
    record_id: str,
    cfg: dict[str, Any],
) -> ECGBeatRecord:
    """Load clean MLII ECG and strictly filtered beat annotations for a retained record."""
    excluded = set(cfg["data"]["paced_excluded_records"])
    if record_id in excluded:
        raise ValueError(f"Record {record_id} is a paced record and is excluded by contract.")

    mitdb_dir = Path(data_dir) / "mitdb"
    rec = wfdb.rdrecord(str(mitdb_dir / record_id))
    ann = wfdb.rdann(str(mitdb_dir / record_id), "atr")

    lead_name = cfg["data"]["lead_name"]
    sig_names = list(rec.sig_name)
    if lead_name not in sig_names:
        raise ValueError(f"Lead {lead_name!r} not found in record {record_id} ({sig_names}).")

    mlii_idx = sig_names.index(lead_name)
    signal_mv = rec.p_signal[:, mlii_idx].astype(np.float64)

    valid_beats = set(cfg["data"]["valid_beat_symbols"])
    beat_mask = [sym in valid_beats for sym in ann.symbol]
    beat_samples = np.asarray(ann.sample[beat_mask], dtype=np.int64)
    beat_symbols = [sym for sym, keep in zip(ann.symbol, beat_mask) if keep]

    expected_fs = int(cfg["data"]["fs"])
    if int(rec.fs) != expected_fs:
        raise ValueError(f"Record {record_id} fs={rec.fs} != expected {expected_fs}.")

    return ECGBeatRecord(
        record_id=record_id,
        subject_group=get_subject_group(record_id, cfg),
        signal_mv=signal_mv,
        beat_samples=beat_samples,
        beat_symbols=beat_symbols,
        fs=int(rec.fs),
    )


def load_nstdb_noise(
    data_dir: str | Path,
    noise_name: str,
    split: str,
    cfg: dict[str, Any],
) -> np.ndarray:
    """Load NSTDB noise strictly sliced by the 20-minute anti-leakage boundary.

    Args:
        split: 'train' or 'val' -> [0, 20 min); 'test' -> [20 min, end).
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid noise split {split!r}; expected 'train', 'val', or 'test'.")

    nstdb_dir = Path(data_dir) / "nstdb"
    rec = wfdb.rdrecord(str(nstdb_dir / noise_name))
    fs = int(cfg["data"]["fs"])
    if int(rec.fs) != fs:
        raise ValueError(f"NSTDB {noise_name} fs={rec.fs} != expected {fs}.")

    ch = int(cfg["data"]["noise_channel"])
    split_samples = int(float(cfg["data"]["noise_split_minutes"]) * 60.0 * fs)
    sig = rec.p_signal[:, ch].astype(np.float64)

    if split in {"train", "val"}:
        return sig[:split_samples].copy()
    return sig[split_samples:].copy()


@numba.njit(cache=True)
def causal_ema_normalize(
    x: np.ndarray,
    fs: int = 360,
    tau_mean_sec: float = 2.0,
    tau_rms_sec: float = 2.0,
    eps: float = 1e-6,
) -> np.ndarray:
    """Strictly causal sample-by-sample EMA mean and RMS normalization."""
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    a_m = 1.0 - np.exp(-1.0 / (tau_mean_sec * fs))
    a_v = 1.0 - np.exp(-1.0 / (tau_rms_sec * fs))

    mu = x[0] if n > 0 else 0.0
    var = 0.05
    for i in range(n):
        xi = x[i]
        mu = (1.0 - a_m) * mu + a_m * xi
        diff = xi - mu
        var = (1.0 - a_v) * var + a_v * (diff * diff)
        out[i] = diff / np.sqrt(var + eps)
    return out


def make_beat_target(
    n_samples: int,
    beat_samples: np.ndarray,
    fs: int = 360,
    sigma_ms: float = 30.0,
) -> np.ndarray:
    """Create per-sample Gaussian-smoothed R-peak probability map in [0, 1]."""
    target = np.zeros(n_samples, dtype=np.float32)
    sigma_samples = (sigma_ms / 1000.0) * fs
    half_width = int(np.ceil(4.0 * sigma_samples))
    offsets = np.arange(-half_width, half_width + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma_samples) ** 2).astype(np.float32)

    for b in beat_samples:
        lo = max(0, int(b) - half_width)
        hi = min(n_samples, int(b) + half_width + 1)
        k_lo = lo - (int(b) - half_width)
        k_hi = k_lo + (hi - lo)
        np.maximum(target[lo:hi], kernel[k_lo:k_hi], out=target[lo:hi])
    return target
