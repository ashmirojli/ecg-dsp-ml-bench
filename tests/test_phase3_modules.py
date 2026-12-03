"""Unit tests for Phase 3 modules: FIR/IIR filters, SQI features, and Stage 2 gate."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from dsp.filters import causal_iir_bandpass, linear_phase_fir_bandpass
from eval.dataset import load_config, load_mitdb_record
from sqi.features import SQI_FEATURE_NAMES, extract_record_window_features, extract_window_sqi_features
from sqi.gate import WindowEvalRow, compute_rejection_curve, evaluate_gate_per_snr, fit_sqi_classifier


DATA_DIR = Path("data/raw")
CFG = load_config("configs/benchmark.yaml")


def test_linear_phase_fir_latency_alignment_vs_causal_iir():
    # Impulse-like pulse at sample 1000: latency-compensated FIR peak must stay at 1000
    x = np.zeros(2500, dtype=np.float64)
    x[1000] = 1.0
    y_fir, delay = linear_phase_fir_bandpass(x, fs=360, low_hz=0.5, high_hz=40.0, numtaps=145)
    y_iir = causal_iir_bandpass(x, fs=360, low_hz=0.5, high_hz=40.0, order=4)

    assert delay == 72
    assert np.argmax(y_fir) == 1000
    # Causal IIR introduces positive group delay (> 1000)
    assert np.argmax(np.abs(y_iir)) > 1000


def test_sqi_features_distinguish_clean_ecg_from_noise():
    rec = load_mitdb_record(DATA_DIR, "100", CFG)
    clean_win = rec.signal_mv[3600:7200] - np.mean(rec.signal_mv[3600:7200])
    rng = np.random.default_rng(12)
    noise_win = rng.standard_normal(3600) * 0.5

    f_clean = extract_window_sqi_features(clean_win, fs=360)
    f_noise = extract_window_sqi_features(noise_win, fs=360)

    assert len(f_clean) == len(SQI_FEATURE_NAMES)
    assert np.all(np.isfinite(f_clean))
    assert np.all(np.isfinite(f_noise))
    # Clean ECG QRS spikes give far higher excess kurtosis and QRS bandpower ratio
    kurt_idx = SQI_FEATURE_NAMES.index("excess_kurtosis")
    qrs_idx = SQI_FEATURE_NAMES.index("qrs_bandpower_ratio")
    assert f_clean[kurt_idx] > f_noise[kurt_idx] + 5.0
    assert f_clean[qrs_idx] > f_noise[qrs_idx]


def test_extract_record_window_features_bounds():
    x = np.random.default_rng(0).standard_normal(360 * 30)
    feats, bounds = extract_record_window_features(x, fs=360, window_sec=10.0, stride_sec=5.0, warmup_samples=720)
    assert feats.shape == (len(bounds), len(SQI_FEATURE_NAMES))
    assert bounds[0] == (720, 4320)
    assert bounds[1] == (2520, 6120)


def test_sqi_gate_classifiers_and_rejection_curve():
    rng = np.random.default_rng(99)
    n = 120
    X = rng.standard_normal((n, len(SQI_FEATURE_NAMES)))
    y_bad = (np.arange(n) >= 80).astype(int)
    X[y_bad == 1, 0] += 3.0  # Separate bad windows cleanly in feature 0

    for kind in ("logreg", "lightgbm"):
        clf = fit_sqi_classifier(X[:90], y_bad[:90], kind=kind, seed=42)
        p_bad = clf.predict_proba(X)[:, 1]
        assert np.mean(p_bad[y_bad == 1]) > np.mean(p_bad[y_bad == 0])

    rows = [
        WindowEvalRow(
            record_id="100",
            subject_group="100",
            fold=0,
            snr_db=0.0 if i >= 80 else 12.0,
            features=X[i],
            hr_true=70.0,
            hr_pred=85.0 if y_bad[i] else 70.2,
            hr_abs_err=15.0 if y_bad[i] else 0.2,
            beat_f1=0.6 if y_bad[i] else 0.99,
            is_bad=int(y_bad[i]),
        )
        for i in range(n)
    ]
    p_bad_perfect = y_bad.astype(float) * 0.9 + 0.05
    curve = compute_rejection_curve(rows, p_bad_perfect, rejection_rates=(0.0, 0.2, 0.35))
    assert curve[-1]["hr_mae_bpm"] < curve[0]["hr_mae_bpm"]
    per_snr = evaluate_gate_per_snr(rows, p_bad_perfect)
    assert len(per_snr) == 2
