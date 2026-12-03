"""Beat-matching F1/Precision/Recall, HR MAE (BPM), RR error (ms), and bootstrap CIs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class BeatMatchResult:
    """Beat-detection and timing error statistics at a single tolerance."""

    tolerance_ms: float
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    matched_ref_indices: np.ndarray
    matched_pred_indices: np.ndarray
    timing_errors_ms: np.ndarray


def match_beats(
    ref_beats: np.ndarray,
    pred_beats: np.ndarray,
    fs: int = 360,
    tolerance_ms: float = 50.0,
    start_sample: int = 0,
    end_sample: int | None = None,
) -> BeatMatchResult:
    """One-to-one closest-first beat matching within +-tolerance_ms."""
    ref = np.asarray(ref_beats, dtype=np.int64)
    pred = np.asarray(pred_beats, dtype=np.int64)

    if end_sample is not None:
        ref = ref[(ref >= start_sample) & (ref < end_sample)]
        pred = pred[(pred >= start_sample) & (pred < end_sample)]
    else:
        ref = ref[ref >= start_sample]
        pred = pred[pred >= start_sample]

    ref = np.sort(ref)
    pred = np.sort(pred)
    tol_samples = int(round((tolerance_ms / 1000.0) * fs))

    if len(ref) == 0 or len(pred) == 0:
        tp = 0
        fp = len(pred)
        fn = len(ref)
        return BeatMatchResult(
            tolerance_ms=tolerance_ms,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=0.0,
            recall=0.0,
            f1=0.0,
            matched_ref_indices=np.empty(0, dtype=np.int64),
            matched_pred_indices=np.empty(0, dtype=np.int64),
            timing_errors_ms=np.empty(0, dtype=np.float64),
        )

    # Collect all candidate pairs within tolerance, sort by |r - p| ascending
    candidates: list[tuple[int, int, int]] = []
    p_start = 0
    for r_i, r_val in enumerate(ref):
        while p_start < len(pred) and pred[p_start] < r_val - tol_samples:
            p_start += 1
        p_j = p_start
        while p_j < len(pred) and pred[p_j] <= r_val + tol_samples:
            candidates.append((int(abs(int(pred[p_j]) - int(r_val))), r_i, p_j))
            p_j += 1

    candidates.sort(key=lambda x: x[0])
    used_r = np.zeros(len(ref), dtype=bool)
    used_p = np.zeros(len(pred), dtype=bool)
    matched_r: list[int] = []
    matched_p: list[int] = []
    errs_samples: list[int] = []

    for dist, r_i, p_j in candidates:
        if not used_r[r_i] and not used_p[p_j]:
            used_r[r_i] = True
            used_p[p_j] = True
            matched_r.append(r_i)
            matched_p.append(p_j)
            errs_samples.append(int(pred[p_j]) - int(ref[r_i]))

    order = np.argsort(matched_r)
    matched_r_arr = np.asarray(matched_r, dtype=np.int64)[order]
    matched_p_arr = np.asarray(matched_p, dtype=np.int64)[order]
    errs_ms = (np.asarray(errs_samples, dtype=np.float64)[order] / fs) * 1000.0

    tp = len(matched_r_arr)
    fp = len(pred) - tp
    fn = len(ref) - tp
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return BeatMatchResult(
        tolerance_ms=tolerance_ms,
        tp=tp,
        fp=fp,
        fn=fn,
        precision=float(prec),
        recall=float(rec),
        f1=float(f1),
        matched_ref_indices=matched_r_arr,
        matched_pred_indices=matched_p_arr,
        timing_errors_ms=errs_ms,
    )


def _window_bpm(beats_in_win: np.ndarray, fs: int, window_sec: float) -> float:
    """Compute window BPM smoothly via beat span when >= 2 beats exist."""
    if len(beats_in_win) >= 2:
        span = float(beats_in_win[-1] - beats_in_win[0])
        if span > 0:
            return float((len(beats_in_win) - 1) * 60.0 * fs / span)
    return float(len(beats_in_win) * 60.0 / window_sec)


def compute_windowed_hr_metrics(
    ref_beats: np.ndarray,
    pred_beats: np.ndarray,
    n_samples: int,
    fs: int = 360,
    window_sec: float = 10.0,
    stride_sec: float = 5.0,
    start_sample: int = 0,
) -> dict[str, float]:
    """Compute per-window HR MAE (BPM) and consecutive matched RR-interval MAE (ms)."""
    win_len = int(round(window_sec * fs))
    stride = int(round(stride_sec * fs))
    ref = np.sort(np.asarray(ref_beats, dtype=np.int64))
    pred = np.sort(np.asarray(pred_beats, dtype=np.int64))

    hr_errors: list[float] = []
    for w_start in range(start_sample, n_samples - win_len + 1, stride):
        w_end = w_start + win_len
        r_w = ref[(ref >= w_start) & (ref < w_end)]
        if len(r_w) < 2:
            continue
        p_w = pred[(pred >= w_start) & (pred < w_end)]
        hr_true = _window_bpm(r_w, fs, window_sec)
        hr_pred = _window_bpm(p_w, fs, window_sec)
        hr_errors.append(abs(hr_pred - hr_true))

    # Consecutive matched RR interval error
    m = match_beats(ref, pred, fs=fs, tolerance_ms=75.0, start_sample=start_sample, end_sample=n_samples)
    ref_sub = ref[ref >= start_sample]
    pred_sub = pred[pred >= start_sample]
    rr_errors_ms: list[float] = []
    if len(m.matched_ref_indices) >= 2:
        for k in range(len(m.matched_ref_indices) - 1):
            r_idx0, r_idx1 = m.matched_ref_indices[k], m.matched_ref_indices[k + 1]
            if r_idx1 == r_idx0 + 1:
                p_idx0, p_idx1 = m.matched_pred_indices[k], m.matched_pred_indices[k + 1]
                rr_true = float(ref_sub[r_idx1] - ref_sub[r_idx0]) * 1000.0 / fs
                rr_pred = float(pred_sub[p_idx1] - pred_sub[p_idx0]) * 1000.0 / fs
                rr_errors_ms.append(abs(rr_pred - rr_true))

    return {
        "hr_mae_bpm": float(np.mean(hr_errors)) if hr_errors else float("nan"),
        "rr_mae_ms": float(np.mean(rr_errors_ms)) if rr_errors_ms else float("nan"),
        "n_windows": len(hr_errors),
    }


def evaluate_record_predictions(
    ref_beats: np.ndarray,
    pred_beats: np.ndarray,
    n_samples: int,
    fs: int = 360,
    tolerances_ms: list[float] | tuple[float, ...] = (50.0, 75.0),
    window_sec: float = 10.0,
    stride_sec: float = 5.0,
    warmup_samples: int = 720,
) -> dict[str, float]:
    """Compute complete beat-F1 and HR/RR metrics after warmup."""
    out: dict[str, float] = {}
    for tol in tolerances_ms:
        m = match_beats(
            ref_beats,
            pred_beats,
            fs=fs,
            tolerance_ms=float(tol),
            start_sample=warmup_samples,
            end_sample=n_samples,
        )
        tag = int(round(tol))
        out[f"f1_{tag}ms"] = m.f1
        out[f"precision_{tag}ms"] = m.precision
        out[f"recall_{tag}ms"] = m.recall
        out[f"abs_timing_err_{tag}ms"] = (
            float(np.mean(np.abs(m.timing_errors_ms))) if len(m.timing_errors_ms) > 0 else float("nan")
        )

    hr_stats = compute_windowed_hr_metrics(
        ref_beats,
        pred_beats,
        n_samples=n_samples,
        fs=fs,
        window_sec=window_sec,
        stride_sec=stride_sec,
        start_sample=warmup_samples,
    )
    out.update(hr_stats)
    return out


def bootstrap_ci(
    values: np.ndarray | list[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via nonparametric subject-level bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(arr) == 1:
        v = float(arr[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_resamples, len(arr)))
    means = np.mean(arr[idx], axis=1)
    alpha = 0.5 * (1.0 - ci)
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(np.mean(arr)), float(lo), float(hi)
