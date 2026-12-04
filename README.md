# ECG Adaptive Noise Cancellation, Quality Gating, and Causal Beat Estimation Benchmark

A reproducible, subject-independent DSP + ML benchmarking repository evaluating whether classical Adaptive Noise Cancellation (**Stage 1: LMS / NLMS / RLS**) paired with a lightweight statistical Signal Quality Gate (**Stage 2: PDF/Spectral SQI + LogReg/LightGBM**) and a small causal 1D-TCN (**Stage 3**) outperforms end-to-end neural networks alone—including a fair **2-channel `[d, ref]`** neural baseline—across unseen subjects, low SNRs (`12` to `-6 dB`), and non-stationary stress conditions.

> **Limitations Statement:** *This is a semi-synthetic benchmark: clean annotated ECG is combined with real recorded noise at controlled SNR, with noise reaching the signal through a simulated unknown coupling path. It supports controlled comparison of adaptive filters, quality gating, and learned estimators under subject-independent splits. It does not establish performance on real dual-channel corrupted recordings, and results should not be read as clinical validation.*

---

## 1. Pipeline & Experimental Contract

1. **Dataset & Anti-Leakage Hygiene ([`configs/benchmark.yaml`](configs/benchmark.yaml), [`eval/dataset.py`](eval/dataset.py)):**
   * **Clean ECG (`mitdb`, 360 Hz):** 44 non-paced records across **43 unique subjects** (`102, 104, 107, 217` paced records excluded per AAMI convention; duplicate-subject records `201` & `202` strictly grouped together in 5-fold `GroupKFold`).
   * **Explicit Lead Lookup:** `MLII` selected by `sig_name` metadata (correctly handling record `114`, where `MLII` is on channel `1`).
   * **Strict Beat Filtering:** Only the 13 verified AAMI non-paced beat symbols (`N, L, R, V, A, F, j, a, E, J, e, Q, S` — `100,733` beats) are scored; non-beat markers (`+, ~, !, ", x, |, [, ]`) are excluded.
   * **Real Noise (`nstdb`, 360 Hz):** `em` (electrode motion, primary stress noise) and `combined` (`0.50 em + 0.30 ma + 0.20 bw`) strictly split by time (`0–20 min` train/val only; `20–30 min` held-out test only).
   * **Controlled Corruption ([`eval/mixing.py`](eval/mixing.py)):** Causal 16-tap random FIR coupling `h` (`d[n] = s[n] + scaled(h * x)[n]`), imperfect reference (`ref[n] = x[n] + v[n]` at `20 dB`), and SNR calibrated using DC-removed `>0.5 Hz` ECG AC RMS.

2. **Evaluated Systems:**
   * **System 1 (`DSP Raw`):** Causal Pan-Tompkins R-peak detector on `d[n]`.
   * **System 2 (`DSP NLMS / RLS`):** Numba `@njit` 32-tap Stage 1 ANC → Causal Pan-Tompkins.
   * **System 3a (`ML 1-ch`):** Strictly causal 1D-TCN (`65,793` params, `RF = 373` samples / `1.04 s`) on `[d_norm]`.
   * **System 3b (`ML 2-ch — Fair Comparison`):** Strictly causal 1D-TCN (`66,049` params) on `[d_norm, ref_norm]`.
   * **System 4 (`Hybrid RLS + TCN`):** Stage 1 RLS → Causal 1D-TCN (`65,793` params).
   * **System 5 (`Gated Hybrid`):** Stage 1 RLS → Stage 2 OOF Quality Gate (`LogReg` / `LightGBM` over 9 PDF/spectral features) → Stage 3 TCN.
   * **Ablation (`Hybrid RLS + CNN`):** Non-dilated causal 1D-CNN (`29,409` params, `RF = 31` samples).

---

## 2. Main 5-Fold Benchmark Results (44 Records, 95% Subject Bootstrap CI)

### Electrode Motion (`em`) Noise
| System | 12 dB F1@50ms | 6 dB F1@50ms | 0 dB F1@50ms | -6 dB F1@50ms | -6 dB F1@75ms | -6 dB HR MAE (BPM) |
|---|---:|---:|---:|---:|---:|---:|
| `System_1_DSP_Raw` | 0.7633 | 0.7535 | 0.6920 | 0.5456 `[0.495, 0.594]` | 0.6879 | 40.63 |
| `System_2_DSP_NLMS` | 0.8238 | 0.8214 | 0.8176 | 0.7990 `[0.733, 0.854]` | 0.9322 | 6.86 |
| `System_2_DSP_RLS` | 0.7780 | 0.7784 | 0.7765 | 0.7711 `[0.691, 0.842]` | **0.9708** | **2.06** |
| `System_3a_ML_1ch` | 0.9715 | 0.9471 | 0.8992 | 0.8192 `[0.770, 0.862]` | 0.8329 | 18.45 |
| `System_3b_ML_2ch` | **0.9769** | 0.9700 | 0.9513 | 0.9127 `[0.880, 0.943]` | 0.9183 | 10.11 |
| **`System_4_Hybrid_RLS_TCN`** | 0.9747 | **0.9729** | **0.9628** | **0.9385 `[0.911, 0.961]`** | 0.9405 | 8.82 |
| `Ablation_Hybrid_RLS_CNN` | 0.9549 | 0.9490 | 0.9252 | 0.8957 `[0.873, 0.918]` | 0.8989 | 16.34 |

### Combined (`em + ma + bw`) Noise
| System | 12 dB F1@50ms | 6 dB F1@50ms | 0 dB F1@50ms | -6 dB F1@50ms | -6 dB F1@75ms | -6 dB HR MAE (BPM) |
|---|---:|---:|---:|---:|---:|---:|
| `System_1_DSP_Raw` | 0.7647 | 0.7574 | 0.7219 | 0.5739 `[0.516, 0.630]` | 0.7309 | 37.28 |
| `System_2_DSP_NLMS` | 0.8266 | 0.8275 | 0.8248 | 0.8164 `[0.749, 0.875]` | 0.9598 | 3.11 |
| `System_2_DSP_RLS` | 0.7767 | 0.7740 | 0.7709 | 0.7706 `[0.688, 0.843]` | **0.9766** | **1.14** |
| `System_3a_ML_1ch` | 0.9705 | 0.9493 | 0.9135 | 0.8279 `[0.789, 0.862]` | 0.8402 | 18.63 |
| `System_3b_ML_2ch` | **0.9778** | 0.9667 | 0.9553 | 0.9244 `[0.906, 0.943]` | 0.9299 | 8.75 |
| **`System_4_Hybrid_RLS_TCN`** | 0.9759 | **0.9732** | **0.9695** | **0.9524 `[0.935, 0.967]`** | 0.9551 | 6.20 |
| `Ablation_Hybrid_RLS_CNN` | 0.9590 | 0.9521 | 0.9397 | 0.9057 `[0.884, 0.926]` | 0.9090 | 14.92 |

![EM SNR Curves](results/phase3_benchmark/benchmark_snr_curves_em.png)
![Combined SNR Curves](results/phase3_benchmark/benchmark_snr_curves_combined.png)

---

## 3. Stage 2 Quality Gate (`System 5`, 63,088 OOF Windows per Regime)

Non-circularly labeled from out-of-fold Stage 3 errors (`bad` if `|HR_err| > 5 BPM` or `Beat F1@50ms < 0.90`) and cross-validated across the same 5 subject folds:

| Mode | Classifier | 0% Reject HR MAE (Sys 4) | 10% Reject | 20% Reject | 40% Reject | -6 dB Bad-Window AUROC / PR-AUC |
|---|---|---:|---:|---:|---:|---:|
| `EM` | `LogReg` | 4.85 BPM (`0.9637` F1) | 3.29 BPM | 2.81 BPM | 2.39 BPM | 0.732 / 0.735 (`R=0.695`) |
| `EM` | `LightGBM` | 4.85 BPM (`0.9637` F1) | 3.30 BPM | 2.83 BPM | **2.31 BPM** | 0.717 / 0.716 (`R=0.712`) |
| `COMBINED` | `LightGBM` | 3.90 BPM (`0.9687` F1) | 3.10 BPM | 2.63 BPM | **2.09 BPM** | — |

![Error vs Rejection EM](results/phase3_benchmark/error_vs_rejection_em.png)

---

## 4. Stress Tests, DSP Ablation & Compute Cost

### Stress Tests (`em`, 44-record mean F1 @50ms)
| Condition | 0 dB `Sys 1` | 0 dB `Sys 2 (RLS)` | 0 dB `Sys 3b (2ch)` | 0 dB `Sys 4 (Hybrid)` | -6 dB `Sys 3b (2ch)` | -6 dB `Sys 4 (Hybrid)` |
|---|---:|---:|---:|---:|---:|---:|
| `nominal` | 0.6920 | 0.7765 | 0.9513 | **0.9628** | 0.9127 | **0.9385** |
| `path_shift` *(mid-record `h` switch)* | 0.6633 | 0.7761 | 0.9393 | **0.9591** | 0.8901 | **0.9257** |
| `nonlinearity` *(`tanh` drive 1.5)* | 0.7295 | 0.7716 | 0.9515 | **0.9525** | **0.9089** | 0.9045 |
| `ref_leakage` *(`alpha = 0.05`)* | 0.6920 | 0.7428 | 0.9508 | **0.9559** | 0.9105 | **0.9326** |

* **Key Physics Takeaways:**
  * Under **`ref_leakage`**, `System_2_DSP_RLS` loses `-0.077` F1 at `-6 dB` (`0.7711 → 0.6942`) because RLS begins cancelling leaked QRS energy, whereas `System_4_Hybrid_RLS_TCN` drops only `-0.006` (`0.9385 → 0.9326`).
  * Under **`nonlinearity`**, linear RLS cannot cancel nonlinear harmonics, so the 2-ch neural net (`3b`) matches `System 4` at `-6 dB` (`0.9089` vs. `0.9045`).
  * Under **`path_shift`**, `NLMS` settles faster in MSE (`1.41 s` at `0 dB` vs. `24.1 s` for un-reset `RLS` with `lam=0.999` after 15 min of covariance shrinkage), yet `System 4` still holds `#1` Beat F1.

### FIR (Latency-Compensated) vs. Causal IIR Ablation & Compute Profile
* **Timing Ablation ([`dsp/filters.py`](dsp/filters.py)):** Adding a 4th-order causal `0.5–40 Hz` Butterworth IIR ahead of Pan-Tompkins pushes total causal group delay beyond `50 ms`, collapsing `F1@50ms` from `0.7765` (`raw_rls`) to **`0.0423`**, whereas latency-compensated symmetric linear-phase FIR preserves **`0.7747` F1@50ms** (`46.10 ms` abs timing error).
* **Compute Profile:** `System_2_DSP_RLS` runs at **`771,840 MACs/sec`** (`0` params), vs. **`24,099,840 MACs/sec`** (`65,793` params, `~84.8 ms` T4 GPU inference per 30-min record) for `System_4_Hybrid_RLS_TCN`.
* **Per-Subject Outliers (`0 dB em`, [`per_subject_0db_em.md`](results/phase3_benchmark/per_subject_0db_em.md)):** 36/44 records exceed `0.95` F1@50ms on `System 4`; lowest scores occur on `108` (`0.7582`), `207` (`0.7918`, contains ventricular flutter `!` segments), and `232` (`0.8146`, severe sinus bradycardia/pauses).

![Stress Tests EM](results/phase3_benchmark/stress_tests_em.png)
![Compute Pareto EM](results/phase3_benchmark/compute_pareto_em.png)

---

## 5. Repository Structure & Reproduction

```text
├── configs/benchmark.yaml          # Frozen splits, SNR, window, ANC, TCN, and SQI config
├── dsp/                            # Numba LMS/NLMS/RLS, causal Pan-Tompkins, FIR/IIR filters
├── sqi/                            # 9 PDF/spectral SQI features & OOF LogReg/LightGBM gate
├── models/                         # Strictly causal 1D-TCN, 1D-CNN baseline, AMP trainer
├── eval/                           # Leakage-free loader, corruption/stress mixer, metrics, plots
├── scripts/                        # download_data, audit_data, run_vertical_slice, train_benchmark
├── notebooks/ecg-dsp-ml-bench.ipynb# Kaggle GPU notebook used for Phase 2 & Phase 3 runs
├── results/                        # Phase 0 audit, Phase 2 vertical slice, Phase 3 benchmark
└── tests/                          # 27 pytest guards (splits, leakage, causality, ANC, SQI)
```

```bash
pip install -r requirements.txt
python scripts/download_data.py --data-dir data/raw
python scripts/audit_data.py
pytest -v
python scripts/run_vertical_slice.py --device cuda --epochs 10
python scripts/train_benchmark.py --device cuda --noise-modes em combined --zip-out phase3_results.zip
```
