"""Phase 2: 4-Subject Vertical Slice (em noise only) across Systems 1, 2, 3a, 3b, and 4."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dsp.adaptive import compute_snr_gain_db, run_anc
from dsp.detectors import detect_r_peaks_pan_tompkins, pick_peaks_from_probs
from eval.dataset import (
    causal_ema_normalize,
    load_config,
    load_mitdb_record,
    make_beat_target,
)
from eval.metrics import evaluate_record_predictions
from eval.mixing import corrupt_record
from models.trainer import predict_record_probs, train_beat_model


def _run_stage1(d: np.ndarray, ref: np.ndarray, algo: str, cfg: dict[str, Any]):
    anc_cfg = cfg["stage1_anc"]
    order = int(anc_cfg["filter_order"])
    if algo == "lms":
        return run_anc(d, ref, algorithm="lms", order=order, mu=float(anc_cfg["lms"]["mu"]))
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
    raise ValueError(f"Unsupported ANC algorithm: {algo}")


def _prepare_stream(
    rec_id: str,
    split: str,
    snr_db: float,
    data_dir: Path,
    cfg: dict[str, Any],
    anc_algo: str = "rls",
) -> dict[str, Any]:
    rec = load_mitdb_record(data_dir, rec_id, cfg)
    corr = corrupt_record(rec.signal_mv, data_dir, rec_id, split, snr_db, cfg, noise_mode="em")
    anc_nlms = _run_stage1(corr.primary_d, corr.reference_ref, "nlms", cfg)
    anc_rls = _run_stage1(corr.primary_d, corr.reference_ref, "rls", cfg)

    fs = int(cfg["data"]["fs"])
    warmup = int(round(float(cfg["windowing"]["anc_warmup_sec"]) * fs))

    d_norm = causal_ema_normalize(corr.primary_d, fs=fs)
    ref_norm = causal_ema_normalize(corr.reference_ref, fs=fs)
    e_nlms_norm = causal_ema_normalize(anc_nlms.cleaned_ecg, fs=fs)
    e_rls_norm = causal_ema_normalize(anc_rls.cleaned_ecg, fs=fs)

    target = make_beat_target(
        len(rec.signal_mv),
        rec.beat_samples,
        fs=fs,
        sigma_ms=float(cfg["stage3_nn"]["target_sigma_ms"]),
    )

    return {
        "record": rec,
        "corrupted": corr,
        "anc_nlms": anc_nlms,
        "anc_rls": anc_rls,
        "snr_gain_nlms_db": compute_snr_gain_db(corr.clean_ecg, corr.primary_d, anc_nlms.cleaned_ecg, warmup),
        "snr_gain_rls_db": compute_snr_gain_db(corr.clean_ecg, corr.primary_d, anc_rls.cleaned_ecg, warmup),
        "d_norm": d_norm,
        "ref_norm": ref_norm,
        "e_nlms_norm": e_nlms_norm,
        "e_rls_norm": e_rls_norm,
        "target": target,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase2_vertical_slice"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--dsp-only", action="store_true", help="Run Systems 1 and 2 (DSP-only) without training NNs.")
    parser.add_argument("--zip-out", type=Path, default=None, help="Optional path to zip results folder for Kaggle download.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    fs = int(cfg["data"]["fs"])
    win_sec = float(cfg["windowing"]["window_sec"])
    stride_sec = float(cfg["windowing"]["stride_sec"])
    warmup = int(round(float(cfg["windowing"]["anc_warmup_sec"]) * fs))
    tols = cfg["evaluation"]["tolerances_ms"]
    snrs = [float(s) for s in cfg["corruption"]["snr_db_levels"]]

    train_ids = list(cfg["splits"]["vertical_slice"]["train_records"])
    test_ids = list(cfg["splits"]["vertical_slice"]["test_records"])

    print(f"Phase 2 Vertical Slice | Train={train_ids} | Test={test_ids} | SNRs={snrs}")
    t_prep0 = time.perf_counter()

    # Prepare train/val (0-20 min noise) and test (20-30 min noise) streams
    train_bundles = []
    if not args.dsp_only:
        for rid in train_ids:
            for snr in snrs:
                train_bundles.append(_prepare_stream(rid, "train", snr, args.data_dir, cfg))

    test_bundles: dict[tuple[str, float], dict[str, Any]] = {}
    for rid in test_ids:
        for snr in snrs:
            test_bundles[(rid, snr)] = _prepare_stream(rid, "test", snr, args.data_dir, cfg)

    prep_sec = time.perf_counter() - t_prep0
    print(f"Prepared all Stage 1 ANC streams in {prep_sec:.1f}s")

    # Log Stage 1 ANC SNR gains on test set
    anc_diagnostics = []
    for (rid, snr), b in test_bundles.items():
        anc_diagnostics.append({
            "record_id": rid,
            "snr_db": snr,
            "nlms_snr_gain_db": round(b["snr_gain_nlms_db"], 2),
            "rls_snr_gain_db": round(b["snr_gain_rls_db"], 2),
            "rls_resets": b["anc_rls"].n_resets,
        })

    # Clean Pan-Tompkins sanity floor on test records
    clean_pt_metrics = {}
    for rid in test_ids:
        b = test_bundles[(rid, snrs[0])]
        rec = b["record"]
        s_clean = b["corrupted"].clean_ecg
        pred = detect_r_peaks_pan_tompkins(s_clean, fs=fs)
        clean_pt_metrics[rid] = evaluate_record_predictions(
            rec.beat_samples, pred, len(s_clean), fs=fs,
            tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
        )

    # Split each training stream 85/15 chronologically for early stopping without losing subjects
    def _split_streams(key_list: list[str]):
        tr_s, va_s = [], []
        for b in train_bundles:
            x = np.stack([b[k] for k in key_list], axis=0)
            y = b["target"]
            cut = int(0.85 * x.shape[1])
            tr_s.append((x[:, :cut], y[:cut]))
            va_s.append((x[:, cut:], y[cut:]))
        return tr_s, va_s

    # Train Systems 3a (1-ch), 3b (2-ch), 4-NLMS (1-ch), 4-RLS (1-ch) unless --dsp-only
    nn_specs = {
        "System_3a_ML_1ch": ["d_norm"],
        "System_3b_ML_2ch": ["d_norm", "ref_norm"],
        "System_4_Hybrid_NLMS_TCN": ["e_nlms_norm"],
        "System_4_Hybrid_RLS_TCN": ["e_rls_norm"],
    }

    trained_models = {}
    train_timings = {}
    if not args.dsp_only:
        for sys_name, keys in nn_specs.items():
            tr_s, va_s = _split_streams(keys)
            print(f"Training {sys_name} (in_ch={len(keys)}) ...", flush=True)
            res = train_beat_model(
                tr_s, va_s, in_channels=len(keys), cfg=cfg,
                arch="tcn", device_arg=args.device, epochs_override=args.epochs,
            )
            trained_models[sys_name] = (res.model, keys, res.device_used)
            train_timings[sys_name] = {
                "n_params": res.n_params,
                "train_time_sec": round(res.train_time_sec, 2),
                "epochs_ran": res.epochs_ran,
                "best_val_loss": round(res.best_val_loss, 4),
                "device": res.device_used,
            }
            print(f"  -> done in {res.train_time_sec:.1f}s (epochs={res.epochs_ran}, val_loss={res.best_val_loss:.4f})", flush=True)

    # Evaluate Systems 1, 2 (NLMS/RLS), 3a, 3b, 4 (NLMS/RLS) on test records
    peak_thr = float(cfg["stage3_nn"]["peak_threshold"])
    min_dist_ms = float(cfg["stage3_nn"]["min_peak_distance_ms"])

    rows: list[dict[str, Any]] = []
    for rid in test_ids:
        for snr in snrs:
            b = test_bundles[(rid, snr)]
            rec = b["record"]
            n_samp = len(rec.signal_mv)

            dsp_preds = {
                "System_1_DSP_Raw": detect_r_peaks_pan_tompkins(b["corrupted"].primary_d, fs=fs),
                "System_2_DSP_NLMS": detect_r_peaks_pan_tompkins(b["anc_nlms"].cleaned_ecg, fs=fs),
                "System_2_DSP_RLS": detect_r_peaks_pan_tompkins(b["anc_rls"].cleaned_ecg, fs=fs),
            }
            for sys_name, pred in dsp_preds.items():
                m = evaluate_record_predictions(
                    rec.beat_samples, pred, n_samp, fs=fs,
                    tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
                )
                rows.append({"system": sys_name, "record_id": rid, "snr_db": snr, **m})

            for sys_name, (model, keys, dev) in trained_models.items():
                x_in = np.stack([b[k] for k in keys], axis=0)
                probs = predict_record_probs(model, x_in, device=dev)
                pred = pick_peaks_from_probs(probs, fs=fs, threshold=peak_thr, min_distance_ms=min_dist_ms)
                m = evaluate_record_predictions(
                    rec.beat_samples, pred, n_samp, fs=fs,
                    tolerances_ms=tols, window_sec=win_sec, stride_sec=stride_sec, warmup_samples=warmup,
                )
                rows.append({"system": sys_name, "record_id": rid, "snr_db": snr, **m})

    # Plot F1@50ms and HR MAE vs SNR
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    systems_order = [
        "System_1_DSP_Raw",
        "System_2_DSP_NLMS",
        "System_2_DSP_RLS",
        "System_3a_ML_1ch",
        "System_3b_ML_2ch",
        "System_4_Hybrid_NLMS_TCN",
        "System_4_Hybrid_RLS_TCN",
    ]
    for sys_name in systems_order:
        sub = sorted([r for r in rows if r["system"] == sys_name], key=lambda r: r["snr_db"], reverse=True)
        xs = [r["snr_db"] for r in sub]
        axes[0].plot(xs, [r["f1_50ms"] for r in sub], marker="o", label=sys_name)
        axes[1].plot(xs, [r["hr_mae_bpm"] for r in sub], marker="o", label=sys_name)

    for ax, title, ylabel in [
        (axes[0], "Phase 2 Vertical Slice (Test=114, em): Beat F1 @ 50ms", "Beat F1 (±50 ms)"),
        (axes[1], "Phase 2 Vertical Slice (Test=114, em): HR MAE", "HR MAE (BPM)"),
    ]:
        ax.invert_xaxis()
        ax.set_title(title)
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.savefig(args.out_dir / "vertical_slice_snr_curves.png", dpi=150)
    plt.close(fig)

    summary = {
        "prep_time_sec": round(prep_sec, 2),
        "clean_pan_tompkins": clean_pt_metrics,
        "stage1_anc_diagnostics": anc_diagnostics,
        "train_timings": train_timings,
        "results": rows,
    }
    (args.out_dir / "vertical_slice_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Markdown table
    md_lines = [
        "# Phase 2 Vertical Slice Results (`train=[100, 101, 106]`, `test=[114]`, `em` noise)",
        "",
        f"- **Stage 1 ANC + data prep time:** {prep_sec:.2f}s",
        f"- **Clean Pan-Tompkins sanity (`114`):** F1@50ms={clean_pt_metrics['114']['f1_50ms']:.4f}, "
        f"F1@75ms={clean_pt_metrics['114']['f1_75ms']:.4f}, HR MAE={clean_pt_metrics['114']['hr_mae_bpm']:.2f} BPM",
        "",
        "## Stage 1 ANC SNR Gain on Test Record `114`",
        "| SNR (dB) | NLMS Gain (dB) | RLS Gain (dB) | RLS Resets |",
        "|---:|---:|---:|---:|",
    ]
    for d in anc_diagnostics:
        md_lines.append(
            f"| {d['snr_db']:.0f} | {d['nlms_snr_gain_db']:.2f} | {d['rls_snr_gain_db']:.2f} | {d['rls_resets']} |"
        )

    md_lines.extend([
        "",
        "## Neural Model Training Profile",
        "| System | Params | Epochs | Train Time (s) | Best Val Loss | Device |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for k, t in train_timings.items():
        md_lines.append(
            f"| `{k}` | {t['n_params']:,} | {t['epochs_ran']} | {t['train_time_sec']:.1f} | {t['best_val_loss']:.4f} | {t['device']} |"
        )

    md_lines.extend([
        "",
        "## Test Metrics on Subject `114`",
        "| System | SNR (dB) | F1 @50ms | Prec @50ms | Rec @50ms | F1 @75ms | HR MAE (BPM) | RR MAE (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in rows:
        md_lines.append(
            f"| `{r['system']}` | {r['snr_db']:.0f} | {r['f1_50ms']:.4f} | {r['precision_50ms']:.4f} | "
            f"{r['recall_50ms']:.4f} | {r['f1_75ms']:.4f} | {r['hr_mae_bpm']:.2f} | {r['rr_mae_ms']:.1f} |"
        )

    (args.out_dir / "vertical_slice_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    if args.zip_out is not None:
        import shutil
        args.zip_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.make_archive(str(args.zip_out).removesuffix(".zip"), "zip", root_dir=str(args.out_dir))
    print(f"Phase 2 complete! Summary saved to {args.out_dir / 'vertical_slice_summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
