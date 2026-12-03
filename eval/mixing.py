"""Leakage-free noise mixing, coupling path simulation, and stress conditions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import zlib

import numpy as np
from scipy import signal

from eval.dataset import load_nstdb_noise


@dataclass
class CorruptedSignal:
    """Outputs of the controlled signal-corruption pipeline."""

    clean_ecg: np.ndarray       # DC-removed clean ECG s[n]
    primary_d: np.ndarray       # Primary corrupted input d[n]
    reference_ref: np.ndarray   # Imperfect reference ref[n] = x[n] + v[n] (+ alpha * s_leaked)
    coupled_noise: np.ndarray   # Actual noise component added to s[n]
    h_primary: np.ndarray       # First coupling FIR filter h1
    h_shifted: np.ndarray | None  # Second coupling FIR filter h2 if path_shift enabled
    shift_sample: int | None


def _ac_rms(x: np.ndarray, fs: int, highpass_hz: float = 0.5) -> float:
    """Compute RMS of the >0.5 Hz AC component so DC offset never skews SNR."""
    sos = signal.butter(2, highpass_hz, btype="highpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    return float(np.sqrt(np.mean(y ** 2)))


def _tile_noise_to_length(noise_seg: np.ndarray, target_len: int, offset: int) -> np.ndarray:
    """Deterministically slice/tile a noise recording without crossing split boundaries."""
    n = len(noise_seg)
    start = offset % n
    rolled = np.roll(noise_seg, -start)
    if target_len <= n:
        return rolled[:target_len].copy()
    reps = int(np.ceil(target_len / n))
    return np.tile(rolled, reps)[:target_len].copy()


def _sample_coupling_fir(rng: np.random.Generator, n_taps: int) -> np.ndarray:
    """Sample a causal random FIR coupling path h with unit L2 norm and decaying envelope."""
    decay = np.exp(-np.arange(n_taps) / max(n_taps / 3.0, 1.0))
    raw = rng.standard_normal(n_taps) * decay
    # Ensure meaningful leading energy so coupling is causal & invertible within filter_order
    raw[0] += np.sign(raw[0] if raw[0] != 0 else 1.0) * 0.5
    norm = float(np.linalg.norm(raw))
    return (raw / max(norm, 1e-12)).astype(np.float64)


def build_noise_source(
    data_dir: str | Path,
    noise_mode: str,
    split: str,
    n_samples: int,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Build normalized noise source x[n] strictly from the requested split ('train'/'val'/'test')."""
    if noise_mode == "em":
        seg = load_nstdb_noise(data_dir, "em", split, cfg)
        offset = int(rng.integers(0, len(seg)))
        x = _tile_noise_to_length(seg, n_samples, offset)
        x = x - np.mean(x)
        return x / (np.std(x) + 1e-12)

    if noise_mode == "combined":
        weights = cfg["corruption"]["combined_noise_weights"]
        x_sum = np.zeros(n_samples, dtype=np.float64)
        for name, w in weights.items():
            seg = load_nstdb_noise(data_dir, name, split, cfg)
            offset = int(rng.integers(0, len(seg)))
            part = _tile_noise_to_length(seg, n_samples, offset)
            part = part - np.mean(part)
            part = part / (np.std(part) + 1e-12)
            x_sum += float(w) * part
        return x_sum / (np.std(x_sum) + 1e-12)

    raise ValueError(f"Unsupported noise_mode {noise_mode!r}; expected 'em' or 'combined'.")


def corrupt_record(
    clean_signal_mv: np.ndarray,
    data_dir: str | Path,
    record_id: str,
    split: str,
    snr_db: float,
    cfg: dict[str, Any],
    noise_mode: str | None = None,
    stress_overrides: dict[str, Any] | None = None,
) -> CorruptedSignal:
    """Apply controlled causal coupling, SNR scaling, imperfect ref, and optional stress tests."""
    fs = int(cfg["data"]["fs"])
    corr_cfg = cfg["corruption"]
    mode = noise_mode or corr_cfg["primary_noise"]

    # Deterministic seed per (base_seed, record, split, snr, mode) across processes
    seed_str = f"{cfg['seed']}:{record_id}:{split}:{snr_db}:{mode}"
    local_seed = zlib.crc32(seed_str.encode("utf-8")) ^ int(cfg["seed"])
    rng = np.random.default_rng(local_seed)

    # Remove constant DC offset from clean ECG before mixing
    s_clean = clean_signal_mv.astype(np.float64) - float(np.mean(clean_signal_mv))
    n = len(s_clean)

    x = build_noise_source(data_dir, mode, split, n, cfg, rng)

    n_taps = int(corr_cfg["coupling_filter_taps"])
    h1 = _sample_coupling_fir(rng, n_taps)
    coupled_1 = signal.lfilter(h1, [1.0], x)

    # Resolve stress conditions
    stress = {
        "path_shift": dict(corr_cfg["stress_conditions"]["path_shift"]),
        "nonlinearity": dict(corr_cfg["stress_conditions"]["nonlinearity"]),
        "ref_leakage": dict(corr_cfg["stress_conditions"]["ref_leakage"]),
    }
    if stress_overrides:
        for k, v in stress_overrides.items():
            if k in stress:
                stress[k].update(v)

    # Calibrate baseline scaling from h1 (pre-shift path) so pre-shift waveform is strictly unchanged
    coupled_1_zm = coupled_1 - np.mean(coupled_1)
    sig_ac_rms = _ac_rms(s_clean, fs=fs, highpass_hz=float(corr_cfg["ac_highpass_hz"]))
    base_noise_rms = float(np.sqrt(np.mean(coupled_1_zm ** 2))) + 1e-12
    target_noise_rms = sig_ac_rms * (10.0 ** (-snr_db / 20.0))
    scale = target_noise_rms / base_noise_rms

    h2 = None
    shift_sample = None
    coupled = coupled_1_zm.copy()
    if stress["path_shift"].get("enabled", False):
        shift_sample = int(float(stress["path_shift"]["shift_fraction"]) * n)
        h2 = _sample_coupling_fir(rng, n_taps)
        coupled_2 = signal.lfilter(h2, [1.0], x)
        coupled_2_zm = coupled_2 - np.mean(coupled_2)
        coupled[shift_sample:] = coupled_2_zm[shift_sample:]

    if stress["nonlinearity"].get("enabled", False):
        drive = float(stress["nonlinearity"]["drive"])
        coupled = np.tanh(drive * coupled) / drive
        coupled = coupled - np.mean(coupled)

    scaled_noise = coupled * scale

    d = s_clean + scaled_noise

    # Construct imperfect reference ref[n] = x[n] + v[n] (+ optional alpha * s_leaked)
    ref_snr_db = float(corr_cfg["ref_noise_snr_db"])
    x_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-12
    v_rms = x_rms * (10.0 ** (-ref_snr_db / 20.0))
    v = rng.standard_normal(n) * v_rms
    ref = x + v

    if stress["ref_leakage"].get("enabled", False):
        alpha = float(stress["ref_leakage"]["alpha"])
        # Scale leakage relative to reference RMS so effect is well-controlled across subjects
        s_unit = s_clean / (sig_ac_rms + 1e-12)
        ref = ref + alpha * x_rms * s_unit

    return CorruptedSignal(
        clean_ecg=s_clean,
        primary_d=d,
        reference_ref=ref,
        coupled_noise=scaled_noise,
        h_primary=h1,
        h_shifted=h2,
        shift_sample=shift_sample,
    )
