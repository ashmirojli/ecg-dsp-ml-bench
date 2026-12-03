"""Phase 3 Full 5-Fold Benchmark, Stage 2 OOF Gate, Stress Tests, and DSP Ablations."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dsp.adaptive import compute_snr_gain_db, run_anc
from dsp.detectors import detect_r_peaks_pan_tompkins, pick_peaks_from_probs
from dsp.filters import causal_iir_bandpass, linear_phase_fir_bandpass
from eval.dataset import (
    ECGBeatRecord,
    build_group_kfold_splits,
    causal_ema_normalize,
    get_subject_group,
    load_config,
    load_mitdb_record,
    make_beat_target,
)
from eval.metrics import bootstrap_ci, evaluate_record_predictions
from eval.mixing import corrupt_record
from eval.plots import (
    plot_compute_pareto,
    plot_error_vs_rejection,
    plot_snr_benchmark,
    plot_stress_comparison,
)
from models.tcn import CausalConv1d
from models.trainer import predict_record_probs, train_beat_model
from sqi.features import extract_record_window_features
from sqi.gate import (
    WindowEvalRow,
    compute_rejection_curve,
    evaluate_gate_per_snr,
    evaluate_windows_for_gate,
    fit_sqi_classifier,
)


def compute_model_macs_per_sample(model: nn.Module) -> int:
    """Analytical MACs per sample for 1D convolutional architectures."""
    macs = 0
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            # MACs per output step = in_channels * out_channels * kernel_size / groups
            macs += (mod.in_channels * mod.out_channels * mod.kernel_size[0]) // mod.groups
    return int(macs)


def _run_stage1(d: np.ndarray, ref: np.ndarray, algo: str, cfg: dict[str, Any]):
    anc_cfg = cfg["stage1_anc"]
    order = int(anc_cfg["filter_order"])
    if algo == "nlms":
        return run_anc(
            d, ref, algorithm="nlms", order=order,
            mu=float(anc_cfg["nlms"]["mu"]), eps=float(anc_cfg["nlms"]["eps"]),
        )
    if algo == "rls":
        r = anc_cfg["rls"]
        return run_anc(
            d, ref, algorithm="rls", order=order,
            lam=float(r["lam"]), p_init_diag=float(r["p_init_diag"]),
            max_weight_norm=float(r["max_weight_norm"]),
        )
    raise ValueError(f"Unsupported Stage 1 algorithm: {algo}")


def _prepare_corrupted_bundle(
    rec: ECGBeatRecord,
    split: str,
    snr_db: float,
    noise_mode: str,
    data_dir: Path,
    cfg: dict[str, Any],
    stress_overrides: dict[str, Any] | None = None,
    include_nlms: bool = False,
    keep_raw: bool = True,
) -> dict[str, Any]:
    fs = int(cfg["data"]["fs"])
    corr = corrupt_record(
        rec.signal_mv, data_dir, rec.record_id, split, snr_db, cfg,
        noise_mode=noise_mode, stress_overrides=stress_overrides,
    )
    anc_rls = _run_stage1(corr.primary_d, corr.reference_ref, "rls", cfg)
    anc_nlms = _run_stage1(corr.primary_d, corr.reference_ref, "nlms", cfg) if include_nlms else None

    bundle: dict[str, Any] = {
        "record": rec,
        "d_norm": causal_ema_normalize(corr.primary_d, fs=fs).astype(np.float32),
        "ref_norm": causal_ema_normalize(corr.reference_ref, fs=fs).astype(np.float32),
        "e_rls_norm": causal_ema_normalize(anc_rls.cleaned_ecg, fs=fs).astype(np.float32),
        "target": make_beat_target(
            len(rec.signal_mv), rec.beat_samples, fs=fs,
            sigma_ms=float(cfg["stage3_nn"]["target_sigma_ms"]),
        ),
    }
    if keep_raw:
        bundle["corrupted"] = corr
        bundle["anc_rls"] = anc_rls
        bundle["anc_nlms"] = anc_nlms
    return bundle


def _measure_recovery_time_sec(
    clean_s: np.ndarray,
    e_anc: np.ndarray,
    shift_sample: int,
    fs: int = 360,
) -> float:
    """Measure seconds after shift_sample for 1s-windowed MSE to drop back within 2x pre-shift MSE."""
    err_sq = (e_anc - clean_s) ** 2
    pre_mse = float(np.mean(err_sq[max(720, shift_sample - 30 * fs) : shift_sample]))
    thresh = 2.0 * max(pre_mse, 1e-8)

    win = fs  # 1s sliding step
    post_len = len(err_sq) - shift_sample
    for offset in range(0, post_len - win, fs // 2):
        seg_mse = float(np.mean(err_sq[shift_sample + offset : shift_sample + offset + win]))
        if seg_mse <= thresh:
            return float(offset / fs)
    return float(post_len / fs)


def run_fir_vs_iir_ablation(
    records_cache: dict[str, ECGBeatRecord],
    data_dir: Path,
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Compare latency-compensated linear-phase FIR vs causal IIR on R-peak timing error."""
    fs = int(cfg["data"]["fs"])
    win_sec = float(cfg["windowing"]["window_sec"])
    stride_sec = float(cfg["windowing"]["stride_sec"])
    warmup = int(round(float(cfg["windowing"]["anc_warmup_sec"]) * fs))
    tols = cfg["evaluation"]["tolerances_ms"]

    rows = []
    for snr in [12.0, 0.0]:
        for rid, rec in records_cache.items():
            corr = corrupt_record(rec.signal_mv, data_dir, rid, "test", snr, cfg, noise_mode="em")
            anc = _run_stage1(corr.primary_d, corr.reference_ref, "rls", cfg)

            e_iir = causal_iir_bandpass(anc.cleaned_ecg, fs=fs, low_hz=0.5, high_hz=40.0, order=4)
            e_fir, delay = linear_phase_fir_bandpass(anc.cleaned_ecg, fs=fs, low_hz=0.5, high_hz=40.0, numtaps=145)

            for variant, sig in [("raw_rls", anc.cleaned_ecg), ("causal_iir_0.5_40hz", e_iir), ("linear_fir_compensated", e_fir)]:
                pred = detect_r_peaks_pan_tompkins(sig, fs=fs)
                m = evaluate_record_predictions(
                    rec.beat_samples, pred, len(sig), fs=fs,
                    tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
                )
                rows.append({"variant": variant, "record_id": rid, "snr_db": snr, **m})
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase3_benchmark"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--noise-modes", nargs="+", default=["em", "combined"], choices=["em", "combined"])
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--skip-stress", action="store_true")
    parser.add_argument("--zip-out", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = args.out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    fs = int(cfg["data"]["fs"])
    win_sec = float(cfg["windowing"]["window_sec"])
    stride_sec = float(cfg["windowing"]["stride_sec"])
    warmup = int(round(float(cfg["windowing"]["anc_warmup_sec"]) * fs))
    tols = cfg["evaluation"]["tolerances_ms"]
    snrs = [float(s) for s in cfg["corruption"]["snr_db_levels"]]
    peak_thr = float(cfg["stage3_nn"]["peak_threshold"])
    min_dist_ms = float(cfg["stage3_nn"]["min_peak_distance_ms"])

    print("Loading all 44 MIT-BIH records into memory ...", flush=True)
    records_cache: dict[str, ECGBeatRecord] = {
        rid: load_mitdb_record(args.data_dir, rid, cfg) for rid in cfg["data"]["mitdb_records"]
    }
    folds = build_group_kfold_splits(cfg)

    all_record_rows: list[dict[str, Any]] = []
    compute_profile: dict[str, dict[str, Any]] = {}
    oof_windows_by_mode: dict[str, list[WindowEvalRow]] = {m: [] for m in args.noise_modes}
    stress_rows: list[dict[str, Any]] = []
    recovery_rows: list[dict[str, Any]] = []

    nn_specs = [
        ("System_3a_ML_1ch", "tcn", ["d_norm"]),
        ("System_3b_ML_2ch", "tcn", ["d_norm", "ref_norm"]),
        ("System_4_Hybrid_RLS_TCN", "tcn", ["e_rls_norm"]),
        ("Ablation_Hybrid_RLS_CNN", "cnn", ["e_rls_norm"]),
    ]

    for mode in args.noise_modes:
        print(f"\n==================== NOISE MODE: {mode.upper()} ====================", flush=True)
        for fold_spec in folds:
            f_idx = int(fold_spec["fold"])
            if f_idx not in args.folds:
                continue

            print(f"\n--- Fold {f_idx} (train={len(fold_spec['train_records'])}, val={len(fold_spec['val_records'])}, test={len(fold_spec['test_records'])}) ---", flush=True)
            t_f0 = time.perf_counter()

            # Build train, val, and test bundles (keep_raw=False on train/val saves ~3 GB RAM)
            train_bundles = [
                _prepare_corrupted_bundle(records_cache[rid], "train", snr, mode, args.data_dir, cfg, keep_raw=False)
                for rid in fold_spec["train_records"]
                for snr in snrs
            ]
            val_bundles = [
                _prepare_corrupted_bundle(records_cache[rid], "val", snr, mode, args.data_dir, cfg, keep_raw=False)
                for rid in fold_spec["val_records"]
                for snr in snrs
            ]
            test_bundles = [
                _prepare_corrupted_bundle(records_cache[rid], "test", snr, mode, args.data_dir, cfg, include_nlms=True, keep_raw=True)
                for rid in fold_spec["test_records"]
                for snr in snrs
            ]
            print(f"Fold {f_idx} data + Stage 1 ANC prepared in {time.perf_counter() - t_f0:.1f}s", flush=True)

            # Train all 4 neural systems on this fold
            fold_models: dict[str, tuple[nn.Module, list[str], str]] = {}
            for sys_name, arch, keys in nn_specs:
                tr_s = [(np.stack([b[k] for k in keys], axis=0), b["target"]) for b in train_bundles]
                va_s = [(np.stack([b[k] for k in keys], axis=0), b["target"]) for b in val_bundles]

                print(f"  Training {sys_name} (fold={f_idx}, mode={mode}) ...", flush=True)
                res = train_beat_model(
                    tr_s, va_s, in_channels=len(keys), cfg=cfg,
                    arch=arch, device_arg=args.device,
                    seed=int(cfg["seed"]) + f_idx,
                    epochs_override=args.epochs,
                )
                fold_models[sys_name] = (res.model, keys, res.device_used)

                ckpt_path = ckpt_dir / f"{mode}_fold{f_idx}_{sys_name}.pt"
                torch.save(res.model.state_dict(), ckpt_path)

                if sys_name not in compute_profile:
                    nn_macs = compute_model_macs_per_sample(res.model)
                    anc_macs = 0 if "System_3" in sys_name else (2 * 32 * 32 + 3 * 32)
                    tot_macs_sample = nn_macs + anc_macs
                    compute_profile[sys_name] = {
                        "n_params": res.n_params,
                        "nn_macs_per_sample": nn_macs,
                        "anc_macs_per_sample": anc_macs,
                        "total_macs_per_sample": tot_macs_sample,
                        "macs_per_sec": tot_macs_sample * fs,
                    }

            # Evaluate Systems 1, 2 (NLMS & RLS), 3a, 3b, 4, and CNN ablation on held-out test records
            test_pairs = [
                (rid, snr)
                for rid in fold_spec["test_records"]
                for snr in snrs
            ]
            for (rid, snr), b in zip(test_pairs, test_bundles):
                rec = b["record"]
                n_samp = len(rec.signal_mv)

                # Classical DSP systems
                dsp_preds = {
                    "System_1_DSP_Raw": (detect_r_peaks_pan_tompkins(b["corrupted"].primary_d, fs=fs), 0),
                    "System_2_DSP_NLMS": (detect_r_peaks_pan_tompkins(b["anc_nlms"].cleaned_ecg, fs=fs), b["anc_nlms"].macs_per_sample),
                    "System_2_DSP_RLS": (detect_r_peaks_pan_tompkins(b["anc_rls"].cleaned_ecg, fs=fs), b["anc_rls"].macs_per_sample),
                }
                for sys_name, (pred, macs_samp) in dsp_preds.items():
                    if sys_name not in compute_profile:
                        compute_profile[sys_name] = {
                            "n_params": 0,
                            "nn_macs_per_sample": 0,
                            "anc_macs_per_sample": macs_samp,
                            "total_macs_per_sample": max(macs_samp, 20),  # ~20 MACs/sample for Pan-Tompkins filter
                            "macs_per_sec": max(macs_samp, 20) * fs,
                        }
                    m = evaluate_record_predictions(
                        rec.beat_samples, pred, n_samp, fs=fs,
                        tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
                    )
                    all_record_rows.append({
                        "noise_mode": mode, "fold": f_idx, "system": sys_name,
                        "record_id": rid, "subject_group": rec.subject_group, "snr_db": snr, **m,
                    })

                # Neural systems
                for sys_name, (model, keys, dev) in fold_models.items():
                    x_in = np.stack([b[k] for k in keys], axis=0)
                    t_inf0 = time.perf_counter()
                    probs = predict_record_probs(model, x_in, device=dev)
                    inf_ms = (time.perf_counter() - t_inf0) * 1000.0
                    pred = pick_peaks_from_probs(probs, fs=fs, threshold=peak_thr, min_distance_ms=min_dist_ms)
                    m = evaluate_record_predictions(
                        rec.beat_samples, pred, n_samp, fs=fs,
                        tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
                    )
                    all_record_rows.append({
                        "noise_mode": mode, "fold": f_idx, "system": sys_name,
                        "record_id": rid, "subject_group": rec.subject_group, "snr_db": snr,
                        "inference_ms_per_30min": round(inf_ms, 2), **m,
                    })

                    # Collect OOF windows from System 4 for Stage 2 Quality Gate
                    if sys_name == "System_4_Hybrid_RLS_TCN":
                        feats, bounds = extract_record_window_features(
                            b["anc_rls"].cleaned_ecg, fs=fs, window_sec=win_sec,
                            stride_sec=stride_sec, warmup_samples=warmup,
                        )
                        win_rows = evaluate_windows_for_gate(
                            b["anc_rls"].cleaned_ecg, rec.beat_samples, pred,
                            record_id=rid, subject_group=rec.subject_group, fold=f_idx, snr_db=snr,
                            feats=feats, bounds=bounds, fs=fs, window_sec=win_sec,
                            bad_hr_mae_gt=float(cfg["stage2_sqi"]["bad_hr_mae_bpm_gt"]),
                            bad_f1_lt=float(cfg["stage2_sqi"]["bad_beat_f1_lt"]),
                            tol_ms=float(cfg["stage2_sqi"]["target_tolerance_ms"]),
                        )
                        oof_windows_by_mode[mode].extend(win_rows)

            # Stress tests on fold's test records (em mode, 0 dB & -6 dB)
            if mode == "em" and not args.skip_stress:
                stress_defs = {
                    "nominal": None,
                    "path_shift": {"path_shift": {"enabled": True}},
                    "nonlinearity": {"nonlinearity": {"enabled": True}},
                    "ref_leakage": {"ref_leakage": {"enabled": True}},
                }
                for cond_name, s_ovr in stress_defs.items():
                    for rid in fold_spec["test_records"]:
                        rec = records_cache[rid]
                        for snr in [0.0, -6.0]:
                            sb = _prepare_corrupted_bundle(
                                rec, "test", snr, "em", args.data_dir, cfg,
                                stress_overrides=s_ovr, include_nlms=(cond_name == "path_shift"),
                            )
                            if cond_name == "path_shift" and sb["corrupted"].shift_sample is not None:
                                recovery_rows.append({
                                    "record_id": rid,
                                    "snr_db": snr,
                                    "rls_recovery_sec": round(_measure_recovery_time_sec(
                                        sb["corrupted"].clean_ecg, sb["anc_rls"].cleaned_ecg,
                                        sb["corrupted"].shift_sample, fs=fs,
                                    ), 2),
                                    "nlms_recovery_sec": round(_measure_recovery_time_sec(
                                        sb["corrupted"].clean_ecg, sb["anc_nlms"].cleaned_ecg,
                                        sb["corrupted"].shift_sample, fs=fs,
                                    ), 2),
                                })

                            for sys_name, pred in [
                                ("System_1_DSP_Raw", detect_r_peaks_pan_tompkins(sb["corrupted"].primary_d, fs=fs)),
                                ("System_2_DSP_RLS", detect_r_peaks_pan_tompkins(sb["anc_rls"].cleaned_ecg, fs=fs)),
                            ]:
                                m = evaluate_record_predictions(
                                    rec.beat_samples, pred, len(rec.signal_mv), fs=fs,
                                    tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
                                )
                                stress_rows.append({
                                    "condition": cond_name, "fold": f_idx, "system": sys_name,
                                    "record_id": rid, "snr_db": snr, **m,
                                })

                            for sys_name in ("System_3a_ML_1ch", "System_3b_ML_2ch", "System_4_Hybrid_RLS_TCN"):
                                model, keys, dev = fold_models[sys_name]
                                probs = predict_record_probs(model, np.stack([sb[k] for k in keys], axis=0), device=dev)
                                pred = pick_peaks_from_probs(probs, fs=fs, threshold=peak_thr, min_distance_ms=min_dist_ms)
                                m = evaluate_record_predictions(
                                    rec.beat_samples, pred, len(rec.signal_mv), fs=fs,
                                    tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
                                )
                                stress_rows.append({
                                    "condition": cond_name, "fold": f_idx, "system": sys_name,
                                    "record_id": rid, "snr_db": snr, **m,
                                })

            # Incremental checkpoint save after every fold
            (args.out_dir / "partial_results.json").write_text(
                json.dumps({"record_rows": all_record_rows, "stress_rows": stress_rows}, indent=2),
                encoding="utf-8",
            )

    # Stage 2 OOF Quality Gate cross-validated across the exact same 5 subject folds
    sqi_results: dict[str, Any] = {}
    for mode, win_rows in oof_windows_by_mode.items():
        if not win_rows:
            continue
        X_all = np.vstack([r.features for r in win_rows])
        y_all = np.array([r.is_bad for r in win_rows], dtype=np.int64)
        folds_arr = np.array([r.fold for r in win_rows], dtype=np.int64)

        mode_sqi: dict[str, Any] = {"n_windows": len(win_rows), "overall_bad_rate": float(np.mean(y_all)), "classifiers": {}}
        rejection_curves: dict[str, list[dict[str, float]]] = {}

        for clf_kind in cfg["stage2_sqi"]["classifiers"]:
            oof_p_bad = np.zeros(len(win_rows), dtype=np.float64)
            for f_idx in sorted(set(folds_arr.tolist())):
                tr_mask = folds_arr != f_idx
                te_mask = folds_arr == f_idx
                clf = fit_sqi_classifier(X_all[tr_mask], y_all[tr_mask], kind=clf_kind, seed=int(cfg["seed"]) + f_idx)
                oof_p_bad[te_mask] = clf.predict_proba(X_all[te_mask])[:, 1]

            curve = compute_rejection_curve(win_rows, oof_p_bad)
            per_snr_gate = evaluate_gate_per_snr(win_rows, oof_p_bad)
            rejection_curves[clf_kind] = curve
            mode_sqi["classifiers"][clf_kind] = {
                "rejection_curve": curve,
                "per_snr": per_snr_gate,
            }

        sqi_results[mode] = mode_sqi
        plot_error_vs_rejection(rejection_curves, mode, args.out_dir / f"error_vs_rejection_{mode}.png")

    # FIR vs Causal IIR ablation
    print("\nRunning FIR vs. Causal IIR timing ablation ...", flush=True)
    fir_iir_rows = run_fir_vs_iir_ablation(records_cache, args.data_dir, cfg)

    # Generate plots
    for mode in args.noise_modes:
        plot_snr_benchmark(
            all_record_rows, mode, args.out_dir / f"benchmark_snr_curves_{mode}.png",
            n_bootstrap=int(cfg["evaluation"]["bootstrap_resamples"]),
        )
        plot_compute_pareto(all_record_rows, compute_profile, mode, args.out_dir / f"compute_pareto_{mode}.png")
    if stress_rows:
        plot_stress_comparison(stress_rows, args.out_dir / "stress_tests_em.png")

    # Save master JSON and markdown summary
    final_payload = {
        "compute_profile": compute_profile,
        "record_rows": all_record_rows,
        "sqi_results": sqi_results,
        "stress_rows": stress_rows,
        "recovery_rows": recovery_rows,
        "fir_iir_ablation": fir_iir_rows,
    }
    (args.out_dir / "phase3_results.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")

    # Aggregate summary markdown
    md = ["# Phase 3 Full 5-Fold Benchmark Summary", ""]
    for mode in args.noise_modes:
        md.append(f"## {mode.upper()} Noise — 44-Record 5-Fold Mean (95% Subject Bootstrap CI)")
        md.append("| System | SNR (dB) | F1 @50ms (95% CI) | F1 @75ms | HR MAE (BPM) | RR MAE (ms) |")
        md.append("|---|---:|---|---:|---:|---:|")
        sub_m = [r for r in all_record_rows if r["noise_mode"] == mode]
        systems_present = list(dict.fromkeys(r["system"] for r in sub_m))
        for snr in snrs:
            for sys_name in systems_present:
                rows_s = [r for r in sub_m if r["system"] == sys_name and float(r["snr_db"]) == snr]
                if not rows_s:
                    continue
                f50_m, f50_lo, f50_hi = bootstrap_ci([r["f1_50ms"] for r in rows_s], n_resamples=1000)
                f75_m = float(np.mean([r["f1_75ms"] for r in rows_s]))
                hr_m = float(np.mean([r["hr_mae_bpm"] for r in rows_s]))
                rr_m = float(np.nanmean([r["rr_mae_ms"] for r in rows_s]))
                md.append(
                    f"| `{sys_name}` | {snr:.0f} | {f50_m:.4f} [{f50_lo:.4f}, {f50_hi:.4f}] | "
                    f"{f75_m:.4f} | {hr_m:.2f} | {rr_m:.1f} |"
                )
        md.append("")

    # Compute profile, SQI, stress, and FIR-vs-IIR sections in summary markdown
    md.extend([
        "## Compute Profile",
        "| System | Params | MACs/sample | MACs/sec (360 Hz) |",
        "|---|---:|---:|---:|",
    ])
    for s_name, prof in compute_profile.items():
        md.append(
            f"| `{s_name}` | {prof['n_params']:,} | {prof['total_macs_per_sample']:,} | {prof['macs_per_sec']:,} |"
        )

    if sqi_results:
        md.extend(["", "## Stage 2 Quality Gate (System 5 OOF Evaluation)"])
        for mode, m_sqi in sqi_results.items():
            md.append(f"### {mode.upper()} (`n_windows={m_sqi['n_windows']:,}`, bad_rate={m_sqi['overall_bad_rate']:.3f})")
            for clf_kind, c_res in m_sqi["classifiers"].items():
                md.append(f"**{clf_kind}** rejection curve:")
                md.append("| Reject % | HR MAE (BPM) | Mean Window F1 |")
                md.append("|---:|---:|---:|")
                for pt in c_res["rejection_curve"]:
                    md.append(f"| {pt['rejection_rate']*100:.0f}% | {pt['hr_mae_bpm']:.2f} | {pt['mean_window_f1']:.4f} |")

    if stress_rows:
        md.extend(["", "## Stress Tests (`em`, mean across all 44 records)"])
        md.append("| Condition | SNR (dB) | System | F1 @50ms | HR MAE (BPM) |")
        md.append("|---|---:|---|---:|---:|")
        for cond in ("nominal", "path_shift", "nonlinearity", "ref_leakage"):
            for snr in (0.0, -6.0):
                for sys_name in ("System_1_DSP_Raw", "System_2_DSP_RLS", "System_3a_ML_1ch", "System_3b_ML_2ch", "System_4_Hybrid_RLS_TCN"):
                    sub = [r for r in stress_rows if r["condition"] == cond and float(r["snr_db"]) == snr and r["system"] == sys_name]
                    if sub:
                        md.append(
                            f"| `{cond}` | {snr:.0f} | `{sys_name}` | "
                            f"{np.mean([r['f1_50ms'] for r in sub]):.4f} | {np.mean([r['hr_mae_bpm'] for r in sub]):.2f} |"
                        )

    if fir_iir_rows:
        md.extend(["", "## DSP Preprocessing Ablation (FIR Latency-Compensated vs. Causal IIR)"])
        md.append("| Variant | SNR (dB) | F1 @50ms | Abs Timing Err @50ms (ms) |")
        md.append("|---|---:|---:|---:|")
        for snr in (12.0, 0.0):
            for var in ("raw_rls", "causal_iir_0.5_40hz", "linear_fir_compensated"):
                sub = [r for r in fir_iir_rows if r["variant"] == var and float(r["snr_db"]) == snr]
                if sub:
                    md.append(
                        f"| `{var}` | {snr:.0f} | {np.mean([r['f1_50ms'] for r in sub]):.4f} | "
                        f"{np.nanmean([r['abs_timing_err_50ms'] for r in sub]):.2f} |"
                    )

    (args.out_dir / "phase3_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    if args.zip_out is not None:
        args.zip_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.make_archive(str(args.zip_out).removesuffix(".zip"), "zip", root_dir=str(args.out_dir))

    print(f"\nPhase 3 complete! Outputs saved to {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
