"""Unit tests for Stage 1 ANC, causal Pan-Tompkins, and beat/HR evaluation metrics."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from dsp.adaptive import compute_snr_gain_db, run_anc
from dsp.detectors import detect_r_peaks_pan_tompkins
from eval.dataset import load_config, load_mitdb_record
from eval.metrics import evaluate_record_predictions, match_beats
from eval.mixing import corrupt_record


DATA_DIR = Path("data/raw")
CFG = load_config("configs/benchmark.yaml")


@pytest.mark.parametrize("algo", ["lms", "nlms", "rls"])
def test_anc_cancels_correlated_em_noise_and_stays_causal(algo):
    rec = load_mitdb_record(DATA_DIR, "100", CFG)
    corrupted = corrupt_record(rec.signal_mv[:72000], DATA_DIR, "100", "test", 0.0, CFG, noise_mode="em")

    kwargs = {}
    if algo == "lms":
        kwargs = {"mu": CFG["stage1_anc"]["lms"]["mu"]}
    elif algo == "nlms":
        kwargs = {"mu": CFG["stage1_anc"]["nlms"]["mu"], "eps": CFG["stage1_anc"]["nlms"]["eps"]}
    else:
        kwargs = {
            "lam": CFG["stage1_anc"]["rls"]["lam"],
            "p_init_diag": CFG["stage1_anc"]["rls"]["p_init_diag"],
            "max_weight_norm": CFG["stage1_anc"]["rls"]["max_weight_norm"],
        }

    res = run_anc(corrupted.primary_d, corrupted.reference_ref, algorithm=algo, order=32, **kwargs)
    assert np.all(np.isfinite(res.cleaned_ecg))
    assert res.n_resets == 0
    snr_gain = compute_snr_gain_db(corrupted.clean_ecg, corrupted.primary_d, res.cleaned_ecg, warmup_samples=720)
    min_gain = 10.0 if algo == "rls" else 5.0
    assert snr_gain > min_gain, f"{algo} achieved insufficient SNR gain: {snr_gain:.2f} dB"

    # Causality check: perturbing future samples beyond t0 cannot alter output before t0
    t0 = 36000
    d_pert = corrupted.primary_d.copy()
    r_pert = corrupted.reference_ref.copy()
    d_pert[t0:] += 20.0
    r_pert[t0:] -= 15.0
    res_pert = run_anc(d_pert, r_pert, algorithm=algo, order=32, **kwargs)
    np.testing.assert_array_equal(res.cleaned_ecg[:t0], res_pert.cleaned_ecg[:t0])


@pytest.mark.parametrize("rec_id", ["100", "101", "106", "114"])
def test_pan_tompkins_clean_ecg_sanity(rec_id):
    rec = load_mitdb_record(DATA_DIR, rec_id, CFG)
    # Run on first 5 minutes for fast test
    n_sub = 5 * 60 * 360
    s_clean = rec.signal_mv[:n_sub] - np.mean(rec.signal_mv[:n_sub])
    ref_beats = rec.beat_samples[rec.beat_samples < n_sub]

    pred = detect_r_peaks_pan_tompkins(s_clean, fs=360)
    metrics = evaluate_record_predictions(ref_beats, pred, n_samples=n_sub, fs=360, warmup_samples=720)
    assert metrics["f1_75ms"] > 0.97, f"Clean Pan-Tompkins F1@75ms too low on {rec_id}: {metrics}"
    assert metrics["hr_mae_bpm"] < 2.0, f"Clean Pan-Tompkins HR MAE too high on {rec_id}: {metrics}"


def test_beat_matching_one_to_one_edge_cases():
    ref = np.array([1000, 1300, 1600])
    # Double detection near 1000 should count 1 TP and 1 FP
    pred = np.array([998, 1005, 1302, 1600])
    res = match_beats(ref, pred, fs=360, tolerance_ms=50.0)
    assert res.tp == 3
    assert res.fp == 1
    assert res.fn == 0
    assert np.isclose(res.precision, 0.75)
    assert np.isclose(res.recall, 1.0)
