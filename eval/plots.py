"""Publication-ready benchmark plots with bootstrap CIs and error-vs-rejection curves."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from eval.metrics import bootstrap_ci


SYSTEM_LABELS = {
    "System_1_DSP_Raw": "Sys 1: DSP Raw (PT)",
    "System_2_DSP_NLMS": "Sys 2: NLMS + PT",
    "System_2_DSP_RLS": "Sys 2: RLS + PT",
    "System_3a_ML_1ch": "Sys 3a: TCN 1-ch",
    "System_3b_ML_2ch": "Sys 3b: TCN 2-ch [d,ref]",
    "System_4_Hybrid_RLS_TCN": "Sys 4: RLS + TCN",
    "Ablation_Hybrid_RLS_CNN": "Ablation: RLS + CNN",
}


def plot_snr_benchmark(
    records_rows: list[dict[str, Any]],
    noise_mode: str,
    out_path: Path,
    n_bootstrap: int = 1000,
) -> None:
    """Plot Beat F1 (@50ms, @75ms), HR MAE, and RR MAE vs SNR with 95% subject bootstrap CIs."""
    sub = [r for r in records_rows if r.get("noise_mode") == noise_mode]
    if not sub:
        return

    systems = [s for s in SYSTEM_LABELS if any(r["system"] == s for r in sub)]
    snrs = sorted({float(r["snr_db"]) for r in sub}, reverse=True)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    panels = [
        (axes[0, 0], "f1_50ms", "Beat F1 (±50 ms)"),
        (axes[0, 1], "f1_75ms", "Beat F1 (±75 ms)"),
        (axes[1, 0], "hr_mae_bpm", "Heart Rate MAE (BPM)"),
        (axes[1, 1], "rr_mae_ms", "RR-Interval MAE (ms)"),
    ]

    for ax, metric, ylabel in panels:
        for sys_name in systems:
            means, lo_err, hi_err = [], [], []
            for snr in snrs:
                vals = [r[metric] for r in sub if r["system"] == sys_name and float(r["snr_db"]) == snr]
                m, lo, hi = bootstrap_ci(vals, n_resamples=n_bootstrap)
                means.append(m)
                lo_err.append(max(0.0, m - lo))
                hi_err.append(max(0.0, hi - m))
            ax.errorbar(
                snrs,
                means,
                yerr=[lo_err, hi_err],
                marker="o",
                capsize=3,
                lw=1.7,
                label=SYSTEM_LABELS.get(sys_name, sys_name),
            )
        ax.invert_xaxis()
        ax.set_xlabel("SNR (dB)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} — {noise_mode.upper()} Noise (95% Subject CI)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_error_vs_rejection(
    rejection_curves: dict[str, list[dict[str, float]]],
    noise_mode: str,
    out_path: Path,
) -> None:
    """Plot System 4 (0% rejection) vs System 5 Error vs. Rejection Rate curves."""
    if not rejection_curves:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    for gate_name, curve in rejection_curves.items():
        rejs = [pt["rejection_rate"] * 100.0 for pt in curve]
        hrs = [pt["hr_mae_bpm"] for pt in curve]
        f1s = [pt["mean_window_f1"] for pt in curve]
        axes[0].plot(rejs, hrs, marker="o", lw=1.8, label=f"Sys 5 ({gate_name})")
        axes[1].plot(rejs, f1s, marker="o", lw=1.8, label=f"Sys 5 ({gate_name})")

    # Mark System 4 (0% rejection baseline)
    first_curve = next(iter(rejection_curves.values()))
    axes[0].axhline(first_curve[0]["hr_mae_bpm"], color="gray", linestyle="--", label="Sys 4 (No Gate)")
    axes[1].axhline(first_curve[0]["mean_window_f1"], color="gray", linestyle="--", label="Sys 4 (No Gate)")

    axes[0].set_title(f"System 5 Error vs. Rejection Rate ({noise_mode.upper()})")
    axes[0].set_xlabel("Rejected Windows (%)")
    axes[0].set_ylabel("Accepted-Window HR MAE (BPM)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].set_title(f"System 5 Window F1 vs. Rejection Rate ({noise_mode.upper()})")
    axes[1].set_xlabel("Rejected Windows (%)")
    axes[1].set_ylabel("Accepted-Window Mean Beat F1 (±50 ms)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_stress_comparison(
    stress_rows: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Plot Beat F1 @50ms across nominal and stress conditions at 0 dB and -6 dB."""
    if not stress_rows:
        return

    conditions = ["nominal", "path_shift", "nonlinearity", "ref_leakage"]
    systems = ["System_1_DSP_Raw", "System_2_DSP_RLS", "System_3a_ML_1ch", "System_3b_ML_2ch", "System_4_Hybrid_RLS_TCN"]
    snrs = sorted({float(r["snr_db"]) for r in stress_rows}, reverse=True)

    fig, axes = plt.subplots(1, len(snrs), figsize=(6.4 * len(snrs), 5.4), constrained_layout=True)
    if len(snrs) == 1:
        axes = [axes]

    x = np.arange(len(conditions))
    width = 0.15

    for ax_i, (ax, snr) in enumerate(zip(axes, snrs)):
        for s_idx, sys_name in enumerate(systems):
            vals = []
            for cond in conditions:
                sub = [
                    r["f1_50ms"]
                    for r in stress_rows
                    if r["condition"] == cond and r["system"] == sys_name and float(r["snr_db"]) == snr
                ]
                vals.append(float(np.mean(sub)) if sub else np.nan)
            ax.bar(x + (s_idx - 2) * width, vals, width=width, label=SYSTEM_LABELS.get(sys_name, sys_name))

        ax.set_xticks(x)
        ax.set_xticklabels(conditions, rotation=15)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Beat F1 (±50 ms)")
        ax.set_title(f"Stress Tests at SNR = {snr:.0f} dB (em)")
        ax.grid(True, axis="y", alpha=0.3)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, fontsize=8.5, frameon=True)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_compute_pareto(
    records_rows: list[dict[str, Any]],
    compute_profile: dict[str, dict[str, Any]],
    noise_mode: str,
    out_path: Path,
) -> None:
    """Plot MACs/second vs Beat F1 @50ms at 0 dB and -6 dB."""
    sub = [r for r in records_rows if r.get("noise_mode") == noise_mode]
    if not sub or not compute_profile:
        return

    offsets = {
        "System_4_Hybrid_RLS_TCN": (-95, 6),
        "System_3b_ML_2ch": (-118, -6),
        "Ablation_Hybrid_RLS_CNN": (-115, -14),
        "System_3a_ML_1ch": (-95, -12),
    }
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0), constrained_layout=True)
    for ax, target_snr in zip(axes, [0.0, -6.0]):
        for sys_name, prof in compute_profile.items():
            vals = [r["f1_50ms"] for r in sub if r["system"] == sys_name and float(r["snr_db"]) == target_snr]
            if not vals:
                continue
            macs_s = prof["macs_per_sec"]
            mean_f1 = float(np.mean(vals))
            ax.scatter(macs_s, mean_f1, s=90)
            dx, dy = offsets.get(sys_name, (6, 4))
            ax.annotate(
                SYSTEM_LABELS.get(sys_name, sys_name),
                (macs_s, mean_f1),
                textcoords="offset points",
                xytext=(dx, dy),
                fontsize=7.5,
            )
        ax.set_xscale("log")
        ax.set_xlim(4e3, 6e7)
        ax.set_xlabel("Compute Cost (MACs / second at 360 Hz, log scale)")
        ax.set_ylabel("Mean Beat F1 (±50 ms)")
        ax.set_title(f"Compute vs. Accuracy Pareto ({noise_mode.upper()}, {target_snr:.0f} dB)")
        ax.grid(True, which="both", alpha=0.3)

    fig.savefig(out_path, dpi=160)
    plt.close(fig)
