"""Numba-accelerated causal Adaptive Noise Cancellation (LMS, NLMS, RLS)."""

from __future__ import annotations

from dataclasses import dataclass
import numba
import numpy as np


@dataclass
class ANCResult:
    """Outputs and diagnostics from Stage 1 Adaptive Noise Cancellation."""

    algorithm: str
    cleaned_ecg: np.ndarray     # Error output e[n] = d[n] - y[n]
    noise_estimate: np.ndarray  # Filter output y[n]
    weights_final: np.ndarray   # Final tap weights w
    macs_per_sample: int
    n_resets: int


@numba.njit(cache=True)
def _lms_kernel(d: np.ndarray, ref: np.ndarray, order: int, mu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = len(d)
    e = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    w = np.zeros(order, dtype=np.float64)
    x_buf = np.zeros(order, dtype=np.float64)
    n_resets = 0

    for i in range(n):
        # Shift delay line causally: x_buf[0] = ref[i]
        for k in range(order - 1, 0, -1):
            x_buf[k] = x_buf[k - 1]
        x_buf[0] = ref[i]

        yi = 0.0
        for k in range(order):
            yi += w[k] * x_buf[k]
        ei = d[i] - yi
        y[i] = yi
        e[i] = ei

        step = mu * ei
        w_sq = 0.0
        for k in range(order):
            w[k] += step * x_buf[k]
            w_sq += w[k] * w[k]

        if not np.isfinite(w_sq) or w_sq > 1e6:
            w[:] = 0.0
            n_resets += 1

    return e, y, w, n_resets


@numba.njit(cache=True)
def _nlms_kernel(
    d: np.ndarray, ref: np.ndarray, order: int, mu: float, eps: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = len(d)
    e = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    w = np.zeros(order, dtype=np.float64)
    x_buf = np.zeros(order, dtype=np.float64)
    n_resets = 0

    for i in range(n):
        for k in range(order - 1, 0, -1):
            x_buf[k] = x_buf[k - 1]
        x_buf[0] = ref[i]

        yi = 0.0
        norm_sq = eps
        for k in range(order):
            xk = x_buf[k]
            yi += w[k] * xk
            norm_sq += xk * xk

        ei = d[i] - yi
        y[i] = yi
        e[i] = ei

        gain = (mu * ei) / norm_sq
        w_sq = 0.0
        for k in range(order):
            w[k] += gain * x_buf[k]
            w_sq += w[k] * w[k]

        if not np.isfinite(w_sq) or w_sq > 1e6:
            w[:] = 0.0
            n_resets += 1

    return e, y, w, n_resets


@numba.njit(cache=True)
def _rls_kernel(
    d: np.ndarray,
    ref: np.ndarray,
    order: int,
    lam: float,
    p_init_diag: float,
    max_weight_norm: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    n = len(d)
    e = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.float64)
    w = np.zeros(order, dtype=np.float64)
    x_buf = np.zeros(order, dtype=np.float64)
    P = np.eye(order, dtype=np.float64) * p_init_diag
    Px = np.zeros(order, dtype=np.float64)
    k_gain = np.zeros(order, dtype=np.float64)
    inv_lam = 1.0 / lam
    max_w_sq = max_weight_norm * max_weight_norm
    n_resets = 0

    for i in range(n):
        for m in range(order - 1, 0, -1):
            x_buf[m] = x_buf[m - 1]
        x_buf[0] = ref[i]

        # y[i] = w^T x_buf
        yi = 0.0
        for m in range(order):
            yi += w[m] * x_buf[m]
        ei = d[i] - yi
        y[i] = yi
        e[i] = ei

        # Px = P @ x_buf and denom = lam + x_buf^T Px
        denom = lam
        for r in range(order):
            s = 0.0
            for c in range(order):
                s += P[r, c] * x_buf[c]
            Px[r] = s
            denom += x_buf[r] * s

        if denom < 1e-12 or not np.isfinite(denom):
            P[:, :] = np.eye(order, dtype=np.float64) * p_init_diag
            n_resets += 1
            continue

        inv_denom = 1.0 / denom
        w_sq = 0.0
        for r in range(order):
            kr = Px[r] * inv_denom
            k_gain[r] = kr
            w[r] += kr * ei
            w_sq += w[r] * w[r]

        # Covariance update P = (P - k_gain @ Px^T) / lam
        trace_p = 0.0
        for r in range(order):
            kr = k_gain[r]
            for c in range(order):
                P[r, c] = (P[r, c] - kr * Px[c]) * inv_lam
            trace_p += P[r, r]

        # Periodic symmetry enforcement
        if (i & 63) == 63:
            for r in range(order):
                for c in range(r + 1, order):
                    avg = 0.5 * (P[r, c] + P[c, r])
                    P[r, c] = avg
                    P[c, r] = avg

        # Numerical stability reset if weights or covariance blow up
        if (not np.isfinite(w_sq)) or (not np.isfinite(trace_p)) or w_sq > max_w_sq or trace_p > 1e6 * order:
            P[:, :] = np.eye(order, dtype=np.float64) * p_init_diag
            if not np.isfinite(w_sq) or w_sq > max_w_sq:
                w[:] = 0.0
            n_resets += 1

    return e, y, w, n_resets


def run_anc(
    d: np.ndarray,
    ref: np.ndarray,
    algorithm: str = "nlms",
    order: int = 32,
    mu: float = 0.1,
    eps: float = 1e-6,
    lam: float = 0.999,
    p_init_diag: float = 10.0,
    max_weight_norm: float = 20.0,
) -> ANCResult:
    """Run causal adaptive noise cancellation on primary d[n] and reference ref[n]."""
    d_arr = np.ascontiguousarray(d, dtype=np.float64)
    ref_arr = np.ascontiguousarray(ref, dtype=np.float64)
    if len(d_arr) != len(ref_arr):
        raise ValueError("Primary d and reference ref must have identical lengths.")

    algo = algorithm.lower()
    if algo == "lms":
        e, y, w, resets = _lms_kernel(d_arr, ref_arr, order, float(mu))
        macs = 2 * order
    elif algo == "nlms":
        e, y, w, resets = _nlms_kernel(d_arr, ref_arr, order, float(mu), float(eps))
        macs = 3 * order
    elif algo == "rls":
        e, y, w, resets = _rls_kernel(
            d_arr, ref_arr, order, float(lam), float(p_init_diag), float(max_weight_norm)
        )
        macs = 2 * order * order + 3 * order
    else:
        raise ValueError(f"Unknown ANC algorithm {algorithm!r}; expected 'lms', 'nlms', or 'rls'.")

    return ANCResult(
        algorithm=algo,
        cleaned_ecg=e,
        noise_estimate=y,
        weights_final=w,
        macs_per_sample=macs,
        n_resets=int(resets),
    )


def compute_snr_gain_db(
    clean_s: np.ndarray,
    d: np.ndarray,
    e: np.ndarray,
    warmup_samples: int = 720,
) -> float:
    """Compute steady-state noise-power attenuation (dB) achieved by Stage 1 ANC."""
    in_err = d[warmup_samples:] - clean_s[warmup_samples:]
    out_err = e[warmup_samples:] - clean_s[warmup_samples:]
    in_err = in_err - np.mean(in_err)
    out_err = out_err - np.mean(out_err)
    p_in = float(np.mean(in_err ** 2)) + 1e-12
    p_out = float(np.mean(out_err ** 2)) + 1e-12
    return float(10.0 * np.log10(p_in / p_out))
