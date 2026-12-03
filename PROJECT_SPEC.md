# ECG Noise Cancellation, Quality Gating, and Heart-Rate Estimation

> **Project Status:** Specification frozen prior to Phase 0 (Data Audit).  
> **Repo Goal:** Clean, reproducible DSP + ML benchmarking repository (no web app deployment).  
> **Author Context:** B.Tech. (Hons.) Instrumentation Engineering, IIT Kharagpur — extending classical adaptive filtering (`EE39205`) and statistical sensor-fault diagnostics (`IE31001`) into a subject-independent ML benchmark.

---

## 1. Summary & Central Question

This project takes clean annotated ECG, corrupts it with real recorded ambulatory noise under a controlled coupling model, and benchmarks a three-stage pipeline for heart-rate / beat-position recovery:

1. **Stage 1 — Adaptive Noise Cancellation (Pure DSP):** Removes correlated noise using a secondary reference channel (`LMS`, `NLMS`, `RLS`).
2. **Stage 2 — Signal Quality Gate (DSP Features + Lightweight Classifier):** Decides whether each output window from Stage 1 is reliable enough to trust rather than outputting a confident wrong number.
3. **Stage 3 — Neural Beat Estimator (Small Causal 1D-TCN):** Estimates per-sample R-peak probability (from which beat positions, RR intervals, and BPM are derived) from the cleaned waveform.

**Central Question:**  
Does classical adaptive filtering (`Stage 1`) paired with a small causal network (`Stage 3`) generalize better to **unseen subjects**, **changing noise coupling paths**, and **low SNR (`0` to `-6 dB`)** than an end-to-end neural network alone (given *both* 1-channel `[d]` and fair 2-channel `[d, ref]` inputs)—and at what compute cost?

---

## 2. Verified Dataset Specifications

### A. Clean ECG & Ground Truth: MIT-BIH Arrhythmia Database (`mitdb`, PhysioNet)
* **Sampling rate & resolution:** `360 Hz`, 11-bit resolution over a 10 mV range, **2 leads/channels** per record.
* **Scale:** 48 half-hour recordings from **47 unique subjects**.
* **Lead handling:** Most records have `MLII` on channel 0, **but some swap or omit leads** (e.g., record `114` has `V5` on ch 0 and `MLII` on ch 1). **Always select `MLII` explicitly by `sig_name` in `wfdb` header metadata**—never hardcode `signal[:, 0]`.
* **Duplicate subject:** Records **`201` and `202`** belong to the same male subject → **must always stay in the same fold**.
* **Paced records (Excluded per AAMI convention):** **`102`, `104`, `107`, `217`** contain artificial pacemaker beats → **exclude**, leaving **44 records across 43 unique subjects**.
* **Annotations (`.atr`):** Files contain both **beat annotations** (`N`, `L`, `R`, `A`, `V`, etc.) and **non-beat markers** (`+`, `~`, `|`, `x`, `[`, `!`, `]`). **Strictly filter to valid beat symbols** before computing targets or RR intervals.

### B. Real Noise Recordings: MIT-BIH Noise Stress Test Database (`nstdb`, PhysioNet)
* **Sampling rate:** `360 Hz`, three 30-minute noise-only recordings:
  * `bw` — baseline wander (`< 0.5 Hz` dominant)
  * `em` — electrode motion artifact (`1–15 Hz`, overlaps QRS and mimics ectopic beats; **primary stress noise**)
  * `ma` — muscle / EMG artifact (`> 20 Hz`)
* **Note on pre-mixed NSTDB files:** The 12 pre-mixed records (`118e*`, `119e*`) only cover records 118 and 119. **We do not use them**; we mix noise cleanly across all 43 non-paced subjects.
* **Anti-leakage noise split (Mandatory):** Split each 30-minute noise recording strictly by time:
  * **`0–20 min`:** Training / Validation folds only
  * **`20–30 min`:** Held-out Test evaluation only

---

## 3. Signal Corruption & Stress-Test Protocol

For each clean ECG `s[n]` and noise source `x[n]`:
1. **Coupling Path:** Pass `x[n]` through an unknown short random FIR filter `h` to model mechanical/electrode coupling (`(h * x)[n]`).
2. **SNR Scaling:** Scale `(h * x)[n]` to a target SNR (e.g., `{12, 6, 0, -6} dB` using one consistent power definition over active signal) and construct primary input:
   `d[n] = s[n] + scaled(h * x)[n]`
   * **Important `bw` vs `em` rule:** Because `bw` concentrates massive energy below `0.5 Hz`, evaluate **`em` alone** as the primary benchmark alongside a **combined (`em + ma + bw`)** mix so low-frequency wander does not mask high-SNR distortion.
3. **Imperfect Reference:** Give the adaptive filter (and 2-ch Raw Net) a noisy reference `ref[n] = x[n] + v[n]`, where `v[n]` is small independent noise.
4. **Stress Conditions (Frozen in config before tuning):**
   * Mid-record change of coupling filter `h` (tests tracking & recovery time)
   * Mild nonlinearity (`tanh`) on the coupled noise path
   * Reference signal leakage (`ref[n] = x[n] + v[n] + alpha * s_leaked[n]`) to test realistic non-ideal separation

---

## 4. Three-Stage Pipeline Architecture

### Stage 1: Adaptive Noise Cancellation (Pure DSP — Numba-Accelerated)
* **Algorithms:** `LMS`, `NLMS`, and `RLS` (implemented in `@njit` Numba / vectorized form so 44 × 30-min records at 360 Hz run in seconds instead of hours).
* **Tracked behaviors:** Step-size `mu` / forgetting-factor `lambda` trade-offs, RLS numerical regularization (`delta`, covariance reset/checks), SNR gain (dB), convergence time, recovery time after mid-record `h` change, and MACs/sample.

### Stage 2: Quality Gate (Statistical PDF Features + Lightweight Classifier)
* **Windowing:** Fixed window (`10 s` = 3,600 samples) with `5 s` causal stride (never crossing record/split boundaries).
* **Features (from Stage 1 output only):** Distribution & fault-diagnostic statistics (variance, skewness, kurtosis, bimodality coefficient, drift/nonstationarity ratio, clipping/saturation fraction, bandpower ratio).
* **Classifier:** Logistic Regression or LightGBM outputting a trust probability / binary gate.
* **Non-circular labeling rule:** Generate `good`/`bad` training labels using **out-of-fold** Stage 3 / reference-estimator error on training subjects only (e.g., `bad` if `|HR_pred - HR_true| > 5 BPM` or `Beat F1 < 0.90`). Evaluate with **Error vs. Rejection Rate curves** and **per-SNR Precision/Recall** (never raw accuracy, due to high-SNR class imbalance).

### Stage 3: Neural Beat-Position Estimator (Small Causal 1D-TCN)
* **Target:** Per-sample Gaussian-smoothed R-peak probability map (`sigma = 25–40 ms` around annotated beats) + peak-picking → eliminates window-boundary integer-HR jumps and allows direct beat-by-beat comparison against Pan-Tompkins.
* **Baselines & Ablations:**
  * Plain 1D-CNN vs. Causal 1D-TCN
  * **Optional DSP Ablation:** Linear-phase FIR (latency-compensated cleanly against annotations) vs. causal IIR preprocessing on R-peak timing error (ms)
  * **Stretch:** INT8 quantization + RAM/latency profiling

---

## 5. Fair Evaluation Systems & Metrics

Use **5-fold Subject-Grouped K-Fold (`GroupKFold` by subject, `201`+`202` grouped)** across identical splits for all 6 systems:

1. **System 1 (DSP-only Raw):** Classical Pan-Tompkins R-peak detector on `d[n]`
2. **System 2 (DSP-only Cleaned):** Classical Pan-Tompkins on Stage 1 (`NLMS/RLS`) output
3. **System 3a (ML-only 1-ch):** Causal 1D-TCN directly on `[d[n]]`
4. **System 3b (ML-only 2-ch — Fair Comparison):** Causal 1D-TCN directly on `[d[n], ref[n]]` *(gives the neural net the exact same two inputs as Stage 1 + Stage 3)*
5. **System 4 (Hybrid DSP+ML):** Stage 1 ANC → Causal 1D-TCN (`1-ch`)
6. **System 5 (Gated Hybrid):** Stage 1 → Stage 2 Quality Gate → Stage 3

**Reported Metrics (per SNR level, with per-subject distribution & bootstrap CIs):**
* Beat detection **F1 / Precision / Recall** at fixed tolerances **`±50 ms`** and **`±75 ms`** (frozen upfront per QRS literature)
* Derived **Heart Rate MAE (BPM)** and **RR-interval error (ms)**
* **Error vs. Rejection Rate curve** (System 4 vs. System 5)
* **Compute cost:** Parameter count, FLOPs/MACs per second of ECG, inference latency

---

## 6. Execution Plan (Audit → Contract → Vertical Slice → Full Scale)

### Phase 0: Surgical Data Audit (~30–45 min)
* Download `mitdb` and `nstdb` via `wfdb`.
* Write `scripts/audit_data.py` to verify:
  1. Exact channel names (`MLII` index) across all 48 `mitdb` records + confirm paced exclusions (`102, 104, 107, 217`) and `201/202`.
  2. Complete list & counts of `.atr` symbols (exact beat allowlist vs non-beat markers).
  3. `nstdb` (`bw`, `em`, `ma`) PSDs and channel-0 vs channel-1 correlation.
  4. Sanity plot of 10s `MLII` + annotated beats + `em` snippet.

### Phase 1: Freeze Experimental Contract (`configs/benchmark.yaml`)
* Lock folds, noise time-split (`0–20 min` / `20–30 min`), window (`10 s`, stride `5 s`), beat tolerances (`±50 ms`, `±75 ms`), SNR levels (`12, 6, 0, -6 dB`), coupling `h` & stress settings, and gate threshold.

### Phase 2: 4-Subject Vertical Slice (`em` Noise Only)
* Run Systems `1, 2, 3a, 3b, 4` end-to-end on 4 subjects (3 train, 1 test) first (`~1–2 min` per run).
* Verify Stage 1 Numba stability, confirm Pan-Tompkins degrades at `0 / -6 dB` `em`, and confirm `h` / `v` difficulty is neither trivial nor impossible before scaling.

### Phase 3: Full 5-Fold Benchmark, Stage 2 Gate & Ablations
* Scale across all 43 subjects (5 folds), train out-of-fold Stage 2 gate, run stress tests (path shift, `tanh`, reference bleed), FIR-vs-IIR timing ablation, and generate final tables + figures.

---

## 7. Suggested Repository Structure

```text
ecg-dsp-ml-benchmark/
├── PROJECT_SPEC.md
├── README.md                 # Includes explicit Limitations Statement
├── configs/
│   └── benchmark.yaml        # Frozen splits, SNR, window, stress params
├── scripts/
│   ├── download_data.py
│   └── audit_data.py         # Phase 0 verification
├── dsp/
│   ├── adaptive.py           # Numba LMS, NLMS, RLS
│   ├── detectors.py          # Causal Pan-Tompkins baseline
│   └── filters.py            # Linear-phase FIR vs causal IIR
├── sqi/
│   ├── features.py           # Histogram/PDF fault-diagnostic features
│   └── gate.py               # Non-circular OOF quality classifier
├── models/
│   ├── tcn.py                # Causal 1D-TCN (1-ch & 2-ch)
│   └── cnn_baseline.py       # Simple 1D-CNN baseline
├── eval/
│   ├── mixing.py             # Leakage-free noise mixing & stress tests
│   ├── metrics.py            # Beat F1 (±50/±75 ms), BPM MAE, RR error, CIs
│   └── plots.py              # SNR curves, error-vs-rejection, learning curves
└── tests/                    # Split/leakage & causality unit tests
```

---

## 8. Suggested README Limitations Statement

> *"This is a semi-synthetic benchmark: clean annotated ECG is combined with real recorded noise at controlled SNR, with noise reaching the signal through a simulated unknown coupling path. It supports controlled comparison of adaptive filters, quality gating, and learned estimators under subject-independent splits. It does not establish performance on real dual-channel corrupted recordings, and results should not be read as clinical validation."*
