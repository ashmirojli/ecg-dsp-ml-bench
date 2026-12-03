"""Stage 2 Non-Circular OOF Quality Gate: training, rejection curves, and per-SNR eval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from eval.metrics import _window_bpm, match_beats


@dataclass
class WindowEvalRow:
    """Per-window evaluation record used for OOF Stage 2 training and System 5 gating."""

    record_id: str
    subject_group: str
    fold: int
    snr_db: float
    features: np.ndarray
    hr_true: float
    hr_pred: float
    hr_abs_err: float
    beat_f1: float
    is_bad: int  # 1 = bad window (reject), 0 = good window (accept)


def evaluate_windows_for_gate(
    stage1_output: np.ndarray,
    ref_beats: np.ndarray,
    pred_beats: np.ndarray,
    record_id: str,
    subject_group: str,
    fold: int,
    snr_db: float,
    feats: np.ndarray,
    bounds: list[tuple[int, int]],
    fs: int = 360,
    window_sec: float = 10.0,
    bad_hr_mae_gt: float = 5.0,
    bad_f1_lt: float = 0.90,
    tol_ms: float = 50.0,
) -> list[WindowEvalRow]:
    """Build non-circular window ground-truth quality labels from Stage 3 predictions."""
    ref = np.sort(np.asarray(ref_beats, dtype=np.int64))
    pred = np.sort(np.asarray(pred_beats, dtype=np.int64))
    rows: list[WindowEvalRow] = []

    for idx, (w_start, w_end) in enumerate(bounds):
        r_w = ref[(ref >= w_start) & (ref < w_end)]
        if len(r_w) < 2:
            continue
        p_w = pred[(pred >= w_start) & (pred < w_end)]
        hr_true = _window_bpm(r_w, fs, window_sec)
        hr_pred = _window_bpm(p_w, fs, window_sec)
        hr_err = abs(hr_pred - hr_true)

        m = match_beats(r_w, p_w, fs=fs, tolerance_ms=tol_ms, start_sample=w_start, end_sample=w_end)
        is_bad = int((hr_err > bad_hr_mae_gt) or (m.f1 < bad_f1_lt))

        rows.append(
            WindowEvalRow(
                record_id=record_id,
                subject_group=subject_group,
                fold=fold,
                snr_db=snr_db,
                features=feats[idx],
                hr_true=hr_true,
                hr_pred=hr_pred,
                hr_abs_err=hr_err,
                beat_f1=m.f1,
                is_bad=is_bad,
            )
        )
    return rows


def fit_sqi_classifier(X_train: np.ndarray, y_bad_train: np.ndarray, kind: str = "logreg", seed: int = 42) -> Any:
    """Train a lightweight classifier predicting P(bad window)."""
    if kind == "logreg":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ])
        clf.fit(X_train, y_bad_train)
        return clf
    if kind == "lightgbm":
        clf = lgb.LGBMClassifier(
            n_estimators=120,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
        )
        clf.fit(X_train, y_bad_train)
        return clf
    raise ValueError(f"Unknown Stage 2 classifier {kind!r}; expected 'logreg' or 'lightgbm'.")


def compute_rejection_curve(
    rows: list[WindowEvalRow],
    p_bad: np.ndarray,
    rejection_rates: tuple[float, ...] = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50),
) -> list[dict[str, float]]:
    """Compute Error vs. Rejection Rate (coverage-accuracy trade-off) for System 4 vs System 5."""
    hr_errs = np.array([r.hr_abs_err for r in rows], dtype=np.float64)
    f1s = np.array([r.beat_f1 for r in rows], dtype=np.float64)
    order = np.argsort(p_bad)  # Lowest P(bad) = highest trust first
    n = len(rows)

    curve: list[dict[str, float]] = []
    for rej in rejection_rates:
        keep_n = max(1, int(round((1.0 - rej) * n)))
        keep_idx = order[:keep_n]
        curve.append(
            {
                "rejection_rate": float(rej),
                "n_kept": int(keep_n),
                "hr_mae_bpm": float(np.mean(hr_errs[keep_idx])),
                "mean_window_f1": float(np.mean(f1s[keep_idx])),
            }
        )
    return curve


def evaluate_gate_per_snr(
    rows: list[WindowEvalRow],
    p_bad: np.ndarray,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    """Evaluate bad-window detection Precision, Recall, F1, and AUROC per SNR level."""
    snrs = sorted({r.snr_db for r in rows}, reverse=True)
    y_true_all = np.array([r.is_bad for r in rows], dtype=np.int64)

    out: list[dict[str, Any]] = []
    for snr in snrs:
        mask = np.array([r.snr_db == snr for r in rows], dtype=bool)
        yt = y_true_all[mask]
        pb = p_bad[mask]
        yp = (pb >= threshold).astype(np.int64)

        prec, rec, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0)
        auroc = float(roc_auc_score(yt, pb)) if len(np.unique(yt)) > 1 else float("nan")
        ap = float(average_precision_score(yt, pb)) if np.sum(yt) > 0 else float("nan")
        out.append(
            {
                "snr_db": float(snr),
                "n_windows": int(np.sum(mask)),
                "bad_rate": float(np.mean(yt)),
                "precision_bad": float(prec),
                "recall_bad": float(rec),
                "f1_bad": float(f1),
                "auroc": auroc,
                "pr_auc": ap,
            }
        )
    return out
