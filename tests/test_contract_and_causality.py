"""Phase 1 contract, anti-leakage, lead-selection, and strict causality tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
import wfdb

from eval.dataset import (
    build_group_kfold_splits,
    causal_ema_normalize,
    get_subject_group,
    load_config,
    load_mitdb_record,
    load_nstdb_noise,
)
from eval.mixing import _ac_rms, corrupt_record
from models.cnn_baseline import CausalCNNBaseline
from models.tcn import CausalTCN, count_parameters


DATA_DIR = Path("data/raw")
CFG_PATH = Path("configs/benchmark.yaml")


@pytest.fixture(scope="module")
def cfg():
    return load_config(CFG_PATH)


def test_config_and_paced_exclusions(cfg):
    records = cfg["data"]["mitdb_records"]
    excluded = set(cfg["data"]["paced_excluded_records"])
    assert len(records) == 44
    assert len(set(records)) == 44
    assert excluded == {"102", "104", "107", "217"}
    assert excluded.isdisjoint(records)
    for paced_id in excluded:
        with pytest.raises(ValueError, match="paced"):
            load_mitdb_record(DATA_DIR, paced_id, cfg)


def test_group_kfold_no_subject_leakage_and_201_202_paired(cfg):
    folds = build_group_kfold_splits(cfg)
    assert len(folds) == 5

    all_test = []
    for f in folds:
        tr = set(f["train_records"])
        va = set(f["val_records"])
        te = set(f["test_records"])

        # Disjoint record partitions covering all 44 records
        assert tr.isdisjoint(va)
        assert tr.isdisjoint(te)
        assert va.isdisjoint(te)
        assert len(tr | va | te) == 44

        # Disjoint subject groups across train, val, test
        g_tr = {get_subject_group(r, cfg) for r in tr}
        g_va = {get_subject_group(r, cfg) for r in va}
        g_te = {get_subject_group(r, cfg) for r in te}
        assert g_tr.isdisjoint(g_va)
        assert g_tr.isdisjoint(g_te)
        assert g_va.isdisjoint(g_te)

        # 201 and 202 must always reside in the same split
        for subset in (tr, va, te):
            assert ("201" in subset) == ("202" in subset)

        all_test.extend(te)

    assert len(all_test) == 44
    assert set(all_test) == set(cfg["data"]["mitdb_records"])


def test_record_114_selects_mlii_not_ch0(cfg):
    loaded = load_mitdb_record(DATA_DIR, "114", cfg)
    raw = wfdb.rdrecord(str(DATA_DIR / "mitdb" / "114"))
    assert raw.sig_name == ["V5", "MLII"]
    np.testing.assert_allclose(loaded.signal_mv, raw.p_signal[:, 1])
    assert not np.allclose(loaded.signal_mv, raw.p_signal[:, 0])


def test_beat_symbol_filtering_excludes_non_beat_markers(cfg):
    valid = set(cfg["data"]["valid_beat_symbols"])
    non_beats = set(cfg["data"]["non_beat_markers"])
    assert valid.isdisjoint(non_beats)

    rec_207 = load_mitdb_record(DATA_DIR, "207", cfg)
    assert all(sym in valid for sym in rec_207.beat_symbols)
    assert "!" not in rec_207.beat_symbols
    assert "[" not in rec_207.beat_symbols


def test_nstdb_strict_20_min_time_split(cfg):
    em_train = load_nstdb_noise(DATA_DIR, "em", "train", cfg)
    em_val = load_nstdb_noise(DATA_DIR, "em", "val", cfg)
    em_test = load_nstdb_noise(DATA_DIR, "em", "test", cfg)

    raw_em = wfdb.rdrecord(str(DATA_DIR / "nstdb" / "em")).p_signal[:, 0]
    split_idx = 20 * 60 * 360

    assert len(em_train) == split_idx
    assert len(em_train) + len(em_test) == len(raw_em)
    np.testing.assert_array_equal(em_train, em_val)
    np.testing.assert_array_equal(em_train, raw_em[:split_idx])
    np.testing.assert_array_equal(em_test, raw_em[split_idx:])

    with pytest.raises(ValueError, match="Invalid noise split"):
        load_nstdb_noise(DATA_DIR, "em", "all", cfg)


@pytest.mark.parametrize("target_snr", [12.0, 6.0, 0.0, -6.0])
def test_snr_calibration_and_determinism(cfg, target_snr):
    rec = load_mitdb_record(DATA_DIR, "100", cfg)
    c1 = corrupt_record(rec.signal_mv, DATA_DIR, "100", "test", target_snr, cfg, noise_mode="em")
    c2 = corrupt_record(rec.signal_mv, DATA_DIR, "100", "test", target_snr, cfg, noise_mode="em")

    np.testing.assert_array_equal(c1.primary_d, c2.primary_d)
    np.testing.assert_array_equal(c1.reference_ref, c2.reference_ref)

    sig_rms = _ac_rms(c1.clean_ecg, fs=360, highpass_hz=0.5)
    noise_rms = float(np.sqrt(np.mean(c1.coupled_noise ** 2)))
    measured_snr = 20.0 * np.log10(sig_rms / noise_rms)
    assert abs(measured_snr - target_snr) < 0.05


def test_stress_conditions_modify_outputs(cfg):
    rec = load_mitdb_record(DATA_DIR, "100", cfg)
    base = corrupt_record(rec.signal_mv, DATA_DIR, "100", "test", 0.0, cfg)
    shifted = corrupt_record(
        rec.signal_mv, DATA_DIR, "100", "test", 0.0, cfg,
        stress_overrides={"path_shift": {"enabled": True}},
    )
    leaked = corrupt_record(
        rec.signal_mv, DATA_DIR, "100", "test", 0.0, cfg,
        stress_overrides={"ref_leakage": {"enabled": True, "alpha": 0.1}},
    )

    assert shifted.shift_sample == len(rec.signal_mv) // 2
    np.testing.assert_array_equal(base.coupled_noise[: shifted.shift_sample], shifted.coupled_noise[: shifted.shift_sample])
    assert not np.allclose(base.coupled_noise[shifted.shift_sample:], shifted.coupled_noise[shifted.shift_sample:])
    assert not np.allclose(base.reference_ref, leaked.reference_ref)


def test_causal_ema_normalize_no_future_leakage():
    rng = np.random.default_rng(7)
    x = rng.standard_normal(5000)
    x_perturbed = x.copy()
    t0 = 2500
    x_perturbed[t0:] += 500.0 * rng.standard_normal(len(x) - t0)

    y = causal_ema_normalize(x)
    y_pert = causal_ema_normalize(x_perturbed)
    np.testing.assert_array_equal(y[:t0], y_pert[:t0])


@pytest.mark.parametrize("in_ch", [1, 2])
@pytest.mark.parametrize("model_cls", [CausalTCN, CausalCNNBaseline])
def test_neural_models_strictly_causal(in_ch, model_cls, cfg):
    torch.manual_seed(0)
    if model_cls is CausalTCN:
        m_cfg = cfg["stage3_nn"]["tcn"]
        model = model_cls(
            in_channels=in_ch,
            channels=m_cfg["channels"],
            kernel_size=m_cfg["kernel_size"],
            dilations=m_cfg["dilations"],
            dropout=0.0,
        )
        assert count_parameters(model) < 200_000
    else:
        m_cfg = cfg["stage3_nn"]["cnn_baseline"]
        model = model_cls(
            in_channels=in_ch,
            channels=m_cfg["channels"],
            kernel_size=m_cfg["kernel_size"],
            dropout=0.0,
        )

    model.eval()
    x = torch.randn(2, in_ch, 1024)
    x_future_corrupt = x.clone()
    t0 = 512
    x_future_corrupt[:, :, t0:] = 1000.0 * torch.randn(2, in_ch, 1024 - t0)

    with torch.no_grad():
        y1 = model(x)
        y2 = model(x_future_corrupt)

    torch.testing.assert_close(y1[:, :t0], y2[:, :t0], rtol=0.0, atol=0.0)
    assert not torch.allclose(y1[:, t0:], y2[:, t0:])
