"""Linear-phase FIR (latency-compensated) vs causal IIR bandpass preprocessing."""

from __future__ import annotations

import numpy as np
from scipy import signal


def causal_iir_bandpass(
    x: np.ndarray,
    fs: int = 360,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Strictly causal Butterworth IIR bandpass (non-linear phase delay)."""
    sos = signal.butter(order, [low_hz, high_hz], btype="bandpass", fs=fs, output="sos")
    arr = np.asarray(x, dtype=np.float64)
    return signal.sosfilt(sos, arr - arr[0])


def linear_phase_fir_bandpass(
    x: np.ndarray,
    fs: int = 360,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    numtaps: int = 145,
) -> tuple[np.ndarray, int]:
    """Symmetric Type-I linear-phase FIR bandpass, latency-compensated cleanly.

    Returns (aligned_signal, group_delay_samples) where aligned_signal[n] corresponds to
    input index n by shifting out the exact integer group delay (numtaps - 1) // 2.
    """
    if numtaps % 2 == 0:
        raise ValueError("numtaps must be odd for exact integer group delay.")
    taps = signal.firwin(numtaps, [low_hz, high_hz], pass_zero="bandpass", fs=fs, window="hamming")
    delay = (numtaps - 1) // 2
    arr = np.asarray(x, dtype=np.float64)
    y_causal = signal.lfilter(taps, [1.0], arr - arr[0])
    # Compensate known constant group delay cleanly against reference annotations
    y_aligned = np.zeros_like(y_causal)
    y_aligned[: len(y_causal) - delay] = y_causal[delay:]
    return y_aligned, delay
