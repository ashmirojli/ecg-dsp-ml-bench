"""Phase 0 Surgical Data Audit for mitdb and nstdb.

Verifies:
1. Channel names and exact MLII index across all 48 mitdb records, plus paced exclusions
   (102, 104, 107, 217) and duplicate subject pairing (201/202).
2. Complete inventory & counts of .atr annotation symbols (beat vs non-beat markers).
3. nstdb (bw, em, ma) sampling rate, channel-0 vs channel-1 correlation, Welch PSDs,
   and 0-20 min vs 20-30 min amplitude/bandpower comparison.
4. Sanity plots saved to results/phase0_audit/.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
import wfdb


PACED_RECORDS = {"102", "104", "107", "217"}
DUPLICATE_PAIR = {"201", "202"}

# Standard PhysioNet WFDB beat vs non-beat reference classification for audit reporting
WFDB_BEAT_SYMBOLS = {
    "N", "L", "R", "B", "A", "a", "J", "S", "V", "r", "F", "e", "j", "n", "E", "/", "f", "Q", "?"
}
AAMI_NON_PACED_BEAT_SYMBOLS = {"N", "L", "R", "e", "j", "A", "a", "J", "S", "V", "E", "F", "Q"}


def _highpass_ac_rms(x: np.ndarray, fs: float, cutoff_hz: float = 0.5) -> float:
    sos = signal.butter(2, cutoff_hz, btype="highpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, x)
    return float(np.sqrt(np.mean(y ** 2)))


def audit_mitdb(mitdb_dir: Path) -> tuple[dict, list[dict]]:
    records_file = mitdb_dir / "RECORDS"
    if records_file.exists():
        rec_ids = [line.strip() for line in records_file.read_text().splitlines() if line.strip()]
    else:
        rec_ids = sorted(p.stem for p in mitdb_dir.glob("*.hea"))

    records_info: list[dict] = []
    all_symbols = Counter()
    non_paced_symbols = Counter()
    channel_layouts = Counter()
    missing_mlii_non_paced: list[str] = []

    for rec_id in rec_ids:
        rec = wfdb.rdrecord(str(mitdb_dir / rec_id))
        ann = wfdb.rdann(str(mitdb_dir / rec_id), "atr")

        sig_names = list(rec.sig_name)
        channel_layouts[tuple(sig_names)] += 1
        mlii_idx = sig_names.index("MLII") if "MLII" in sig_names else None
        is_paced = rec_id in PACED_RECORDS

        if not is_paced and mlii_idx is None:
            missing_mlii_non_paced.append(rec_id)

        sym_counts = Counter(ann.symbol)
        all_symbols.update(sym_counts)
        if not is_paced:
            non_paced_symbols.update(sym_counts)

        sig_stats = {}
        if mlii_idx is not None:
            x = rec.p_signal[:, mlii_idx].astype(np.float64)
            sig_stats = {
                "mean_mv": round(float(np.mean(x)), 5),
                "std_mv": round(float(np.std(x)), 5),
                "ac_rms_gt05hz_mv": round(_highpass_ac_rms(x, rec.fs), 5),
                "min_mv": round(float(np.min(x)), 4),
                "max_mv": round(float(np.max(x)), 4),
            }

        records_info.append(
            {
                "record_id": rec_id,
                "subject_group": "201_202" if rec_id in DUPLICATE_PAIR else rec_id,
                "is_paced_excluded": is_paced,
                "fs": int(rec.fs),
                "n_samples": int(rec.sig_len),
                "duration_min": round(float(rec.sig_len) / float(rec.fs) / 60.0, 3),
                "sig_name": sig_names,
                "mlii_idx": mlii_idx,
                "mlii_stats": sig_stats,
                "n_annotations": len(ann.symbol),
                "symbol_counts": dict(sorted(sym_counts.items())),
            }
        )

    non_paced_records = [r for r in records_info if not r["is_paced_excluded"]]
    unique_subjects_non_paced = len({r["subject_group"] for r in non_paced_records})

    summary = {
        "total_records": len(records_info),
        "paced_excluded": sorted(r["record_id"] for r in records_info if r["is_paced_excluded"]),
        "non_paced_records": len(non_paced_records),
        "unique_subjects_non_paced": unique_subjects_non_paced,
        "missing_mlii_in_non_paced": missing_mlii_non_paced,
        "channel_layouts": {" | ".join(k): v for k, v in channel_layouts.items()},
        "swapped_mlii_non_paced": [
            r["record_id"] for r in non_paced_records if r["mlii_idx"] not in (0, None)
        ],
        "all_atr_symbols_48": dict(all_symbols.most_common()),
        "non_paced_atr_symbols_44": dict(non_paced_symbols.most_common()),
    }
    return summary, records_info


def _bandpower_fractions(freqs: np.ndarray, psd: np.ndarray) -> dict[str, float]:
    total = float(np.trapezoid(psd, freqs))
    if total <= 0:
        return {}
    bands = {
        "lt_0.5hz": (0.0, 0.5),
        "0.5_5hz": (0.5, 5.0),
        "5_15hz": (5.0, 15.0),
        "15_40hz": (15.0, 40.0),
        "gt_40hz": (40.0, float(freqs[-1])),
    }
    out = {}
    for name, (lo, hi) in bands.items():
        mask = (freqs >= lo) & (freqs < hi if hi < freqs[-1] else freqs <= hi)
        val = float(np.trapezoid(psd[mask], freqs[mask])) if np.any(mask) else 0.0
        out[name] = round(val / total, 4)
    return out


def audit_nstdb(nstdb_dir: Path, split_minutes: float = 20.0) -> tuple[dict, dict]:
    noise_records = ["bw", "em", "ma"]
    report = {}
    psd_data = {}

    for name in noise_records:
        rec = wfdb.rdrecord(str(nstdb_dir / name))
        fs = int(rec.fs)
        sig = rec.p_signal.astype(np.float64)
        split_idx = int(split_minutes * 60 * fs)

        corr_01 = float(np.corrcoef(sig[:, 0], sig[:, 1])[0, 1])

        ch_reports = {}
        psd_data[name] = {"fs": fs, "sig": sig, "split_idx": split_idx}
        for ch in range(sig.shape[1]):
            x = sig[:, ch]
            x_train = x[:split_idx]
            x_test = x[split_idx:]

            f_tr, p_tr = signal.welch(x_train, fs=fs, nperseg=4096)
            f_te, p_te = signal.welch(x_test, fs=fs, nperseg=4096)

            if ch == 0:
                psd_data[name]["freqs"] = f_tr
                psd_data[name]["psd_train_ch0"] = p_tr
                psd_data[name]["psd_test_ch0"] = p_te

            ch_reports[f"ch{ch}"] = {
                "full_rms_mv": round(float(np.sqrt(np.mean(x ** 2))), 5),
                "train_0_20m_rms_mv": round(float(np.sqrt(np.mean(x_train ** 2))), 5),
                "test_20_30m_rms_mv": round(float(np.sqrt(np.mean(x_test ** 2))), 5),
                "train_p95_abs_mv": round(float(np.percentile(np.abs(x_train), 95)), 5),
                "test_p95_abs_mv": round(float(np.percentile(np.abs(x_test), 95)), 5),
                "train_bandpower_frac": _bandpower_fractions(f_tr, p_tr),
                "test_bandpower_frac": _bandpower_fractions(f_te, p_te),
            }

        report[name] = {
            "fs": fs,
            "n_samples": int(rec.sig_len),
            "duration_min": round(float(rec.sig_len) / fs / 60.0, 3),
            "sig_name": list(rec.sig_name),
            "ch0_ch1_pearson_corr": round(corr_01, 4),
            "channels": ch_reports,
        }

    return report, psd_data


def make_plots(mitdb_dir: Path, psd_data: dict, out_dir: Path) -> None:
    # 1. NSTDB PSD & 30-min RMS envelope
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), constrained_layout=True)
    for col, name in enumerate(["bw", "em", "ma"]):
        d = psd_data[name]
        fs = d["fs"]
        freqs = d["freqs"]

        ax_psd = axes[0, col]
        ax_psd.semilogy(freqs, d["psd_train_ch0"] + 1e-12, label="0-20 min (train/val)")
        ax_psd.semilogy(freqs, d["psd_test_ch0"] + 1e-12, label="20-30 min (test)", alpha=0.85)
        ax_psd.set_xlim(0, 60)
        ax_psd.set_title(f"NSTDB '{name}' ch0 PSD (0-60 Hz)")
        ax_psd.set_xlabel("Frequency (Hz)")
        ax_psd.set_ylabel("PSD (mV^2/Hz)")
        ax_psd.grid(True, alpha=0.3)
        if col == 0:
            ax_psd.legend(fontsize=8)

        # 10s windowed RMS over full 30-min recording
        ax_env = axes[1, col]
        x0 = d["sig"][:, 0]
        win = 10 * fs
        n_win = len(x0) // win
        rms_10s = np.sqrt(np.mean(x0[: n_win * win].reshape(n_win, win) ** 2, axis=1))
        t_min = (np.arange(n_win) * 10.0 + 5.0) / 60.0
        ax_env.plot(t_min, rms_10s, lw=1.0)
        ax_env.axvline(20.0, color="red", linestyle="--", lw=1.2, label="20-min split")
        ax_env.set_title(f"'{name}' ch0 10s RMS Envelope")
        ax_env.set_xlabel("Time (min)")
        ax_env.set_ylabel("RMS (mV)")
        ax_env.grid(True, alpha=0.3)
        if col == 0:
            ax_env.legend(fontsize=8)

    fig.savefig(out_dir / "nstdb_psd_and_envelope.png", dpi=150)
    plt.close(fig)

    # 2. Sanity plot: 10s clean MLII + beats (record 114, swapped MLII on ch1) + em + 0 dB mix
    rec = wfdb.rdrecord(str(mitdb_dir / "114"))
    ann = wfdb.rdann(str(mitdb_dir / "114"), "atr")
    mlii_idx = rec.sig_name.index("MLII")
    fs = int(rec.fs)
    start = 60 * fs  # t=60s..70s
    stop = 70 * fs
    t = np.arange(start, stop) / fs
    s = rec.p_signal[start:stop, mlii_idx].astype(np.float64)
    s_ac = s - np.mean(s)

    em_seg = psd_data["em"]["sig"][start:stop, 0].astype(np.float64)
    em_ac = em_seg - np.mean(em_seg)
    scale_0db = np.sqrt(np.mean(s_ac ** 2)) / (np.sqrt(np.mean(em_ac ** 2)) + 1e-12)
    d_0db = s_ac + scale_0db * em_ac

    beat_mask = (ann.sample >= start) & (ann.sample < stop)
    beat_samples = ann.sample[beat_mask]
    beat_syms = [sym for sym, keep in zip(ann.symbol, beat_mask) if keep]

    fig, axes = plt.subplots(3, 1, figsize=(13, 7), sharex=True, constrained_layout=True)
    axes[0].plot(t, s_ac, lw=1.0, color="#1f77b4")
    for b_idx, b_sym in zip(beat_samples, beat_syms):
        axes[0].plot(b_idx / fs, s_ac[b_idx - start], "ro", ms=4)
        axes[0].text(b_idx / fs, s_ac[b_idx - start] + 0.08, b_sym, fontsize=8, ha="center", color="darkred")
    axes[0].set_title(f"MIT-BIH Record 114 (MLII on ch {mlii_idx}, sig_name={rec.sig_name}) + .atr beats")
    axes[0].set_ylabel("mV (zero-mean)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, scale_0db * em_ac, lw=0.9, color="#ff7f0e")
    axes[1].set_title("NSTDB 'em' ch0 scaled to 0 dB relative to clean MLII RMS")
    axes[1].set_ylabel("mV")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, d_0db, lw=0.9, color="#2ca02c")
    axes[2].set_title("Mixed Primary Input d[n] = s[n] + em_0dB[n]")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("mV")
    axes[2].grid(True, alpha=0.3)

    fig.savefig(out_dir / "sanity_ecg_and_em.png", dpi=150)
    plt.close(fig)


def write_markdown_summary(mitdb_summary: dict, records_info: list[dict], nstdb_report: dict, out_path: Path) -> None:
    lines = [
        "# Phase 0 Surgical Data Audit Summary",
        "",
        "## 1. MIT-BIH Arrhythmia Database (`mitdb`)",
        f"- **Total records:** {mitdb_summary['total_records']}",
        f"- **Excluded paced records:** `{', '.join(mitdb_summary['paced_excluded'])}`",
        f"- **Retained non-paced records:** {mitdb_summary['non_paced_records']} across **{mitdb_summary['unique_subjects_non_paced']} unique subjects** (`201` + `202` paired)",
        f"- **Non-paced records missing `MLII`:** `{mitdb_summary['missing_mlii_in_non_paced'] or 'None'}`",
        f"- **Non-paced records with `MLII` NOT on ch 0:** `{mitdb_summary['swapped_mlii_non_paced'] or 'None'}`",
        f"- **Channel layouts across 48 records:** `{mitdb_summary['channel_layouts']}`",
        "",
        "### `.atr` Annotation Symbols (44 Non-Paced Records)",
        "| Symbol | Count | Category (Reference) |",
        "|---|---:|---|",
    ]
    for sym, cnt in mitdb_summary["non_paced_atr_symbols_44"].items():
        if sym in AAMI_NON_PACED_BEAT_SYMBOLS:
            cat = "Beat (AAMI non-paced)"
        elif sym in WFDB_BEAT_SYMBOLS:
            cat = "Beat (other)"
        else:
            cat = "Non-beat marker"
        lines.append(f"| `{sym}` | {cnt:,} | {cat} |")

    lines.extend([
        "",
        "## 2. MIT-BIH Noise Stress Test Database (`nstdb`)",
        "| Noise | Duration (min) | ch0-ch1 Corr | ch0 RMS 0-20m (mV) | ch0 RMS 20-30m (mV) | Test/Train RMS Ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for name, info in nstdb_report.items():
        c0 = info["channels"]["ch0"]
        ratio = c0["test_20_30m_rms_mv"] / max(c0["train_0_20m_rms_mv"], 1e-12)
        lines.append(
            f"| `{name}` | {info['duration_min']:.2f} | {info['ch0_ch1_pearson_corr']:.4f} | "
            f"{c0['train_0_20m_rms_mv']:.4f} | {c0['test_20_30m_rms_mv']:.4f} | {ratio:.3f}x |"
        )

    lines.extend([
        "",
        "### `nstdb` ch0 Bandpower Distribution (`0-20 min` vs `20-30 min`)",
        "| Noise | Split | <0.5 Hz | 0.5-5 Hz | 5-15 Hz | 15-40 Hz | >40 Hz |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for name, info in nstdb_report.items():
        for split_label, key in [("0-20 min", "train_bandpower_frac"), ("20-30 min", "test_bandpower_frac")]:
            bp = info["channels"]["ch0"][key]
            lines.append(
                f"| `{name}` | {split_label} | {bp['lt_0.5hz']:.3f} | {bp['0.5_5hz']:.3f} | "
                f"{bp['5_15hz']:.3f} | {bp['15_40hz']:.3f} | {bp['gt_40hz']:.3f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase0_audit"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    mitdb_dir = args.data_dir / "mitdb"
    nstdb_dir = args.data_dir / "nstdb"

    print("Auditing mitdb ...")
    mitdb_summary, records_info = audit_mitdb(mitdb_dir)

    print("Auditing nstdb ...")
    nstdb_report, psd_data = audit_nstdb(nstdb_dir)

    print("Generating sanity plots ...")
    make_plots(mitdb_dir, psd_data, args.out_dir)

    report = {
        "mitdb_summary": mitdb_summary,
        "mitdb_records": records_info,
        "nstdb": nstdb_report,
    }
    (args.out_dir / "audit_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown_summary(mitdb_summary, records_info, nstdb_report, args.out_dir / "audit_summary.md")

    print(f"Phase 0 audit complete. Artifacts saved to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
