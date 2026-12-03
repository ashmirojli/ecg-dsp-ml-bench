"""Stage 2 Signal Quality Index (SQI): statistical PDF & spectral fault-diagnostic features."""

from __future__ import annotations

import numpy as np
from scipy import signal


SQI_FEATURE_NAMES = [
    "log_var",
    "skewness",
    "excess_kurtosis",
    "bimodality_coeff",
    "nonstationarity_ratio",
    "clipping_fraction",
    "qrs_bandpower_ratio",
    "lf_drift_ratio",
    "hf_noise_ratio",
]


def extract_window_sqi_features(window: np.ndarray, fs: int = 360) -> np.ndarray:
    """Compute fault-diagnostic PDF and spectral features from Stage 1 ANC output window."""
    w = np.asarray(window, dtype=np.float64)
    n = len(w)
    mu = float(np.mean(w))
    centered = w - mu
    var = float(np.mean(centered ** 2))
    std = float(np.sqrt(var)) + 1e-12

    z = centered / std
    skew = float(np.mean(z ** 3))
    kurt_excess = float(np.mean(z ** 4)) - 3.0
    # Sarle's bimodality coefficient in [0, 1]; clean ECG is strongly unimodal-peaked/skewed
    bimodality = float((skew * skew + 1.0) / max(kurt_excess + 3.0, 1e-6))

    # Nonstationarity across 5 sub-windows (~2s each for a 10s window)
    n_sub = 5
    sub_len = max(n // n_sub, 1)
    trimmed = centered[: n_sub * sub_len].reshape(n_sub, sub_len)
    sub_rms = np.sqrt(np.mean(trimmed ** 2, axis=1)) + 1e-12
    nonstat_ratio = float(np.max(sub_rms) / np.min(sub_rms))

    # Saturation / extreme impulse fraction
    clip_frac = float(np.mean((np.abs(z) > 6.0) | (np.abs(w) > 5.0)))

    # Spectral bandpower ratios via Welch PSD
    nperseg = min(512, n)
    freqs, psd = signal.welch(centered, fs=fs, nperseg=nperseg)
    total_05_60 = float(np.trapezoid(psd[(freqs >= 0.5) & (freqs <= 60.0)], freqs[(freqs >= 0.5) & (freqs <= 60.0)])) + 1e-12
    total_05_40 = float(np.trapezoid(psd[(freqs >= 0.5) & (freqs <= 40.0)], freqs[(freqs >= 0.5) & (freqs <= 40.0)])) + 1e-12

    qrs_mask = (freqs >= 5.0) & (freqs <= 20.0)
    lf_mask = freqs < 0.5
    hf_mask = (freqs > 40.0) & (freqs <= 100.0)

    p_qrs = float(np.trapezoid(psd[qrs_mask], freqs[qrs_mask])) if np.any(qrs_mask) else 0.0
    p_lf = float(np.trapezoid(psd[lf_mask], freqs[lf_mask])) if np.any(lf_mask) else 0.0
    p_hf = float(np.trapezoid(psd[hf_mask], freqs[hf_mask])) if np.any(hf_mask) else 0.0

    return np.array(
        [
            float(np.log1p(var)),
            skew,
            kurt_excess,
            bimodality,
            float(np.log1p(nonstat_ratio)),
            clip_frac,
            p_qrs / total_05_60,
            p_lf / total_05_40,
            p_hf / total_05_40,
        ],
        dtype=np.float64,
    )


def extract_record_window_features(
    stage1_output: np.ndarray,
    fs: int = 360,
    window_sec: float = 10.0,
    stride_sec: float = 5.0,
    warmup_samples: int = 720,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Extract SQI feature matrix (n_windows, n_features) and (start, end) bounds."""
    win_len = int(round(window_sec * fs))
    stride = int(round(stride_sec * fs))
    n = len(stage1_output)

    bounds: list[tuple[int, int]] = []
    feats: list[np.ndarray] = []
    for start in range(warmup_samples, n - win_len + 1, stride):
        end = start + win_len
        bounds.append((start, end))
        feats.append(extract_window_sqi_features(stage1_output[start:end], fs=fs))

    if not feats:
        return np.empty((0, len(SQI_FEATURE_NAMES)), dtype=np.float64), []
    return np.vstack(feats), bounds
