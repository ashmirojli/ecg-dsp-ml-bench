"""Causal Pan-Tompkins R-peak detector and neural probability peak picker."""

from __future__ import annotations

import numba
import numpy as np
from scipy import signal


@numba.njit(cache=True)
def _pan_tompkins_decision(
    bp_sig: np.ndarray,
    mwi_sig: np.ndarray,
    fs: int,
    refractory_samples: int,
    mwi_win_samples: int,
) -> np.ndarray:
    """Adaptive dual-threshold Pan-Tompkins decision with causal local R-peak refinement."""
    n = len(mwi_sig)
    if n == 0:
        return np.empty(0, dtype=np.int64)

    init_len = min(n, 2 * fs)
    init_max = 0.0
    for i in range(init_len):
        if mwi_sig[i] > init_max:
            init_max = mwi_sig[i]
    if init_max <= 0.0:
        init_max = 1e-6

    spki = 0.25 * init_max
    npki = 0.1 * spki
    thresh_i1 = npki + 0.25 * (spki - npki)
    thresh_i2 = 0.5 * thresh_i1

    # Derivative approximation of bandpass for T-wave discrimination
    peaks_out = np.empty(n // max(refractory_samples, 1) + 16, dtype=np.int64)
    n_peaks = 0

    last_qrs_mwi = -refractory_samples
    last_r_idx = -refractory_samples
    rr_hist = np.full(8, float(int(0.8 * fs)), dtype=np.float64)
    rr_ptr = 0
    rr_avg = float(int(0.8 * fs))

    # Candidate MWI local maxima
    for i in range(1, n - 1):
        val = mwi_sig[i]
        if not (val >= mwi_sig[i - 1] and val > mwi_sig[i + 1]):
            continue

        # Searchback check if long gap without QRS (> 1.66 * rr_avg)
        if n_peaks > 0 and (i - last_qrs_mwi) > int(1.66 * rr_avg):
            sb_start = max(last_qrs_mwi + refractory_samples, 1)
            best_sb_idx = -1
            best_sb_val = thresh_i2
            for j in range(sb_start, i):
                if mwi_sig[j] >= mwi_sig[j - 1] and mwi_sig[j] > mwi_sig[j + 1]:
                    if mwi_sig[j] > best_sb_val:
                        best_sb_val = mwi_sig[j]
                        best_sb_idx = j
            if best_sb_idx != -1:
                # Refine causally inside [best_sb_idx - mwi_win_samples, best_sb_idx]
                lo = max(0, best_sb_idx - mwi_win_samples)
                r_idx = lo
                best_bp = abs(bp_sig[lo])
                for k in range(lo + 1, best_sb_idx + 1):
                    ak = abs(bp_sig[k])
                    if ak > best_bp:
                        best_bp = ak
                        r_idx = k

                if r_idx - last_r_idx >= refractory_samples:
                    peaks_out[n_peaks] = r_idx
                    n_peaks += 1
                    spki = 0.25 * best_sb_val + 0.75 * spki
                    if last_qrs_mwi >= 0:
                        rr = float(best_sb_idx - last_qrs_mwi)
                        if 0.3 * fs <= rr <= 2.0 * fs:
                            rr_hist[rr_ptr] = rr
                            rr_ptr = (rr_ptr + 1) & 7
                            rr_avg = float(np.mean(rr_hist))
                    last_qrs_mwi = best_sb_idx
                    last_r_idx = r_idx
                    thresh_i1 = npki + 0.25 * (spki - npki)
                    thresh_i2 = 0.5 * thresh_i1

        if (i - last_qrs_mwi) < refractory_samples:
            # Inside refractory period: update noise estimate if small
            if val < thresh_i1:
                npki = 0.125 * val + 0.875 * npki
                thresh_i1 = npki + 0.25 * (spki - npki)
                thresh_i2 = 0.5 * thresh_i1
            continue

        if val > thresh_i1:
            # T-wave check between 200 ms and 360 ms after previous QRS
            is_twave = False
            if n_peaks > 0 and (i - last_qrs_mwi) < int(0.36 * fs):
                lo_cur = max(1, i - mwi_win_samples)
                slope_cur = 0.0
                for k in range(lo_cur, i + 1):
                    d_k = abs(bp_sig[k] - bp_sig[k - 1])
                    if d_k > slope_cur:
                        slope_cur = d_k

                lo_prev = max(1, last_qrs_mwi - mwi_win_samples)
                slope_prev = 0.0
                for k in range(lo_prev, last_qrs_mwi + 1):
                    d_k = abs(bp_sig[k] - bp_sig[k - 1])
                    if d_k > slope_prev:
                        slope_prev = d_k

                if slope_cur < 0.5 * slope_prev:
                    is_twave = True

            if is_twave:
                npki = 0.125 * val + 0.875 * npki
            else:
                # Causal R-peak refinement: peak of |bp_sig| within [i - mwi_win, i]
                lo = max(0, i - mwi_win_samples)
                r_idx = lo
                best_bp = abs(bp_sig[lo])
                for k in range(lo + 1, i + 1):
                    ak = abs(bp_sig[k])
                    if ak > best_bp:
                        best_bp = ak
                        r_idx = k

                if r_idx - last_r_idx >= refractory_samples:
                    peaks_out[n_peaks] = r_idx
                    n_peaks += 1
                    if last_qrs_mwi >= 0:
                        rr = float(i - last_qrs_mwi)
                        if 0.3 * fs <= rr <= 2.0 * fs:
                            rr_hist[rr_ptr] = rr
                            rr_ptr = (rr_ptr + 1) & 7
                            rr_avg = float(np.mean(rr_hist))
                    last_qrs_mwi = i
                    last_r_idx = r_idx
                    spki = 0.125 * val + 0.875 * spki
        else:
            npki = 0.125 * val + 0.875 * npki

        thresh_i1 = npki + 0.25 * (spki - npki)
        thresh_i2 = 0.5 * thresh_i1

    return peaks_out[:n_peaks]


def detect_r_peaks_pan_tompkins(
    ecg: np.ndarray,
    fs: int = 360,
    refractory_ms: float = 200.0,
    mwi_ms: float = 150.0,
) -> np.ndarray:
    """Strictly causal Pan-Tompkins R-peak detector (System 1 / System 2)."""
    x = np.asarray(ecg, dtype=np.float64)
    if len(x) < fs:
        return np.empty(0, dtype=np.int64)

    # 1. Causal 5-15 Hz Butterworth bandpass (2nd-order SOS)
    sos = signal.butter(2, [5.0, 15.0], btype="bandpass", fs=fs, output="sos")
    bp = signal.sosfilt(sos, x - x[0])

    # 2. Causal 5-point derivative approximation (scaled to fs): y[n] = (2x[n] + x[n-1] - x[n-3] - 2x[n-4])
    deriv = np.zeros_like(bp)
    deriv[4:] = (2.0 * bp[4:] + bp[3:-1] - bp[1:-3] - 2.0 * bp[:-4]) * (fs / 8.0)

    # 3. Squaring
    sq = deriv * deriv

    # 4. Causal moving-window integration (uniform FIR over last mwi_ms)
    win = max(1, int(round((mwi_ms / 1000.0) * fs)))
    mwi_b = np.full(win, 1.0 / win, dtype=np.float64)
    mwi = signal.lfilter(mwi_b, [1.0], sq)

    refractory_samples = max(1, int(round((refractory_ms / 1000.0) * fs)))
    return _pan_tompkins_decision(bp, mwi, int(fs), refractory_samples, win)


def pick_peaks_from_probs(
    probs: np.ndarray,
    fs: int = 360,
    threshold: float = 0.35,
    min_distance_ms: float = 200.0,
) -> np.ndarray:
    """Extract R-peak sample indices from predicted R-peak probability map."""
    min_dist = max(1, int(round((min_distance_ms / 1000.0) * fs)))
    peaks, _ = signal.find_peaks(probs, height=threshold, distance=min_dist)
    return peaks.astype(np.int64)
