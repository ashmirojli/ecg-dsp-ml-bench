"""Regenerate benchmark figures and per-subject outlier report locally from phase3_results.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.plots import (
    plot_compute_pareto,
    plot_error_vs_rejection,
    plot_snr_benchmark,
    plot_stress_comparison,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-json", type=Path, default=Path("results/phase3_benchmark/phase3_results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/phase3_benchmark"))
    args = parser.parse_args()

    payload = json.loads(args.results_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    record_rows = payload.get("record_rows", [])
    compute_profile = payload.get("compute_profile", {})
    sqi_results = payload.get("sqi_results", {})
    stress_rows = payload.get("stress_rows", [])

    modes = sorted({r["noise_mode"] for r in record_rows})
    for mode in modes:
        plot_snr_benchmark(record_rows, mode, args.out_dir / f"benchmark_snr_curves_{mode}.png")
        plot_compute_pareto(record_rows, compute_profile, mode, args.out_dir / f"compute_pareto_{mode}.png")
        if mode in sqi_results:
            curves = {
                k: v["rejection_curve"]
                for k, v in sqi_results[mode].get("classifiers", {}).items()
            }
            plot_error_vs_rejection(curves, mode, args.out_dir / f"error_vs_rejection_{mode}.png")

    if stress_rows:
        plot_stress_comparison(stress_rows, args.out_dir / "stress_tests_em.png")

    # Per-subject 0 dB outlier check (including record 207)
    em_0db = [
        r for r in record_rows
        if r.get("noise_mode") == "em" and float(r.get("snr_db", 999)) == 0.0 and r.get("system") == "System_4_Hybrid_RLS_TCN"
    ]
    if em_0db:
        em_0db_sorted = sorted(em_0db, key=lambda r: r["f1_50ms"])
        lines = ["# Per-Subject Breakdown (`em`, 0 dB, System 4: RLS + TCN)", "", "| Record | F1 @50ms | F1 @75ms | HR MAE (BPM) |", "|---|---:|---:|---:|"]
        for r in em_0db_sorted:
            note = " *(VF flutter episodes)*" if r["record_id"] == "207" else ""
            lines.append(f"| `{r['record_id']}`{note} | {r['f1_50ms']:.4f} | {r['f1_75ms']:.4f} | {r['hr_mae_bpm']:.2f} |")
        (args.out_dir / "per_subject_0db_em.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Plots and subject breakdown written to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
