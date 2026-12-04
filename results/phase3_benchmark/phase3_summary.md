# Phase 3 Full 5-Fold Benchmark Summary

## EM Noise — 44-Record 5-Fold Mean (95% Subject Bootstrap CI)
| System | SNR (dB) | F1 @50ms (95% CI) | F1 @75ms | HR MAE (BPM) | RR MAE (ms) |
|---|---:|---|---:|---:|---:|
| `System_1_DSP_Raw` | 12 | 0.7633 [0.6714, 0.8414] | 0.9711 | 1.59 | 3.8 |
| `System_2_DSP_NLMS` | 12 | 0.8238 [0.7580, 0.8821] | 0.9551 | 3.59 | 5.3 |
| `System_2_DSP_RLS` | 12 | 0.7780 [0.6930, 0.8506] | 0.9758 | 1.20 | 3.7 |
| `System_3a_ML_1ch` | 12 | 0.9715 [0.9504, 0.9857] | 0.9780 | 2.47 | 4.9 |
| `System_3b_ML_2ch` | 12 | 0.9769 [0.9593, 0.9884] | 0.9801 | 2.36 | 4.4 |
| `System_4_Hybrid_RLS_TCN` | 12 | 0.9747 [0.9616, 0.9842] | 0.9767 | 2.92 | 3.8 |
| `Ablation_Hybrid_RLS_CNN` | 12 | 0.9549 [0.9389, 0.9651] | 0.9587 | 5.98 | 4.0 |
| `System_1_DSP_Raw` | 6 | 0.7535 [0.6726, 0.8254] | 0.9609 | 2.96 | 5.3 |
| `System_2_DSP_NLMS` | 6 | 0.8214 [0.7559, 0.8793] | 0.9555 | 3.69 | 5.3 |
| `System_2_DSP_RLS` | 6 | 0.7784 [0.6936, 0.8505] | 0.9772 | 1.06 | 3.7 |
| `System_3a_ML_1ch` | 6 | 0.9471 [0.9239, 0.9672] | 0.9542 | 5.74 | 5.3 |
| `System_3b_ML_2ch` | 6 | 0.9700 [0.9517, 0.9834] | 0.9732 | 3.35 | 4.6 |
| `System_4_Hybrid_RLS_TCN` | 6 | 0.9729 [0.9589, 0.9831] | 0.9752 | 3.15 | 3.9 |
| `Ablation_Hybrid_RLS_CNN` | 6 | 0.9490 [0.9327, 0.9607] | 0.9526 | 6.98 | 4.0 |
| `System_1_DSP_Raw` | 0 | 0.6920 [0.6170, 0.7582] | 0.8750 | 14.85 | 12.0 |
| `System_2_DSP_NLMS` | 0 | 0.8176 [0.7527, 0.8750] | 0.9485 | 4.55 | 5.8 |
| `System_2_DSP_RLS` | 0 | 0.7765 [0.6946, 0.8471] | 0.9749 | 1.43 | 3.9 |
| `System_3a_ML_1ch` | 0 | 0.8992 [0.8587, 0.9319] | 0.9088 | 11.14 | 6.9 |
| `System_3b_ML_2ch` | 0 | 0.9513 [0.9277, 0.9726] | 0.9552 | 5.67 | 5.1 |
| `System_4_Hybrid_RLS_TCN` | 0 | 0.9628 [0.9456, 0.9775] | 0.9652 | 4.53 | 4.0 |
| `Ablation_Hybrid_RLS_CNN` | 0 | 0.9252 [0.9055, 0.9425] | 0.9289 | 10.70 | 4.3 |
| `System_1_DSP_Raw` | -6 | 0.5456 [0.4947, 0.5936] | 0.6879 | 40.63 | 23.4 |
| `System_2_DSP_NLMS` | -6 | 0.7990 [0.7325, 0.8540] | 0.9322 | 6.86 | 7.3 |
| `System_2_DSP_RLS` | -6 | 0.7711 [0.6910, 0.8423] | 0.9708 | 2.06 | 4.8 |
| `System_3a_ML_1ch` | -6 | 0.8192 [0.7695, 0.8618] | 0.8329 | 18.45 | 10.7 |
| `System_3b_ML_2ch` | -6 | 0.9127 [0.8796, 0.9427] | 0.9183 | 10.11 | 6.8 |
| `System_4_Hybrid_RLS_TCN` | -6 | 0.9385 [0.9111, 0.9614] | 0.9405 | 8.82 | 4.4 |
| `Ablation_Hybrid_RLS_CNN` | -6 | 0.8957 [0.8727, 0.9178] | 0.8989 | 16.34 | 4.6 |

## COMBINED Noise — 44-Record 5-Fold Mean (95% Subject Bootstrap CI)
| System | SNR (dB) | F1 @50ms (95% CI) | F1 @75ms | HR MAE (BPM) | RR MAE (ms) |
|---|---:|---|---:|---:|---:|
| `System_1_DSP_Raw` | 12 | 0.7647 [0.6743, 0.8418] | 0.9749 | 1.21 | 3.7 |
| `System_2_DSP_NLMS` | 12 | 0.8266 [0.7575, 0.8863] | 0.9655 | 2.38 | 4.6 |
| `System_2_DSP_RLS` | 12 | 0.7767 [0.6918, 0.8494] | 0.9787 | 0.97 | 3.6 |
| `System_3a_ML_1ch` | 12 | 0.9705 [0.9502, 0.9849] | 0.9745 | 3.06 | 4.6 |
| `System_3b_ML_2ch` | 12 | 0.9778 [0.9601, 0.9891] | 0.9799 | 2.31 | 4.2 |
| `System_4_Hybrid_RLS_TCN` | 12 | 0.9759 [0.9621, 0.9856] | 0.9784 | 2.69 | 3.7 |
| `Ablation_Hybrid_RLS_CNN` | 12 | 0.9590 [0.9454, 0.9683] | 0.9621 | 5.46 | 4.0 |
| `System_1_DSP_Raw` | 6 | 0.7574 [0.6718, 0.8327] | 0.9629 | 3.09 | 5.2 |
| `System_2_DSP_NLMS` | 6 | 0.8275 [0.7597, 0.8867] | 0.9663 | 2.33 | 4.6 |
| `System_2_DSP_RLS` | 6 | 0.7740 [0.6888, 0.8464] | 0.9764 | 1.10 | 3.7 |
| `System_3a_ML_1ch` | 6 | 0.9493 [0.9205, 0.9706] | 0.9540 | 5.62 | 5.2 |
| `System_3b_ML_2ch` | 6 | 0.9667 [0.9441, 0.9828] | 0.9691 | 3.76 | 4.4 |
| `System_4_Hybrid_RLS_TCN` | 6 | 0.9732 [0.9587, 0.9834] | 0.9754 | 3.13 | 3.8 |
| `Ablation_Hybrid_RLS_CNN` | 6 | 0.9521 [0.9365, 0.9639] | 0.9555 | 6.60 | 4.0 |
| `System_1_DSP_Raw` | 0 | 0.7219 [0.6409, 0.7922] | 0.9164 | 9.55 | 9.3 |
| `System_2_DSP_NLMS` | 0 | 0.8248 [0.7564, 0.8841] | 0.9647 | 2.57 | 4.9 |
| `System_2_DSP_RLS` | 0 | 0.7709 [0.6859, 0.8434] | 0.9757 | 1.19 | 3.8 |
| `System_3a_ML_1ch` | 0 | 0.9135 [0.8849, 0.9398] | 0.9210 | 10.39 | 6.5 |
| `System_3b_ML_2ch` | 0 | 0.9553 [0.9362, 0.9735] | 0.9583 | 5.47 | 5.1 |
| `System_4_Hybrid_RLS_TCN` | 0 | 0.9695 [0.9548, 0.9806] | 0.9723 | 3.56 | 4.0 |
| `Ablation_Hybrid_RLS_CNN` | 0 | 0.9397 [0.9245, 0.9527] | 0.9430 | 8.66 | 4.1 |
| `System_1_DSP_Raw` | -6 | 0.5739 [0.5155, 0.6295] | 0.7309 | 37.28 | 21.2 |
| `System_2_DSP_NLMS` | -6 | 0.8164 [0.7491, 0.8750] | 0.9598 | 3.11 | 5.4 |
| `System_2_DSP_RLS` | -6 | 0.7706 [0.6881, 0.8427] | 0.9766 | 1.14 | 4.2 |
| `System_3a_ML_1ch` | -6 | 0.8279 [0.7891, 0.8617] | 0.8402 | 18.63 | 10.1 |
| `System_3b_ML_2ch` | -6 | 0.9244 [0.9057, 0.9430] | 0.9299 | 8.75 | 6.4 |
| `System_4_Hybrid_RLS_TCN` | -6 | 0.9524 [0.9354, 0.9669] | 0.9551 | 6.20 | 4.3 |
| `Ablation_Hybrid_RLS_CNN` | -6 | 0.9057 [0.8835, 0.9259] | 0.9090 | 14.92 | 4.5 |

## Compute Profile
| System | Params | MACs/sample | MACs/sec (360 Hz) |
|---|---:|---:|---:|
| `System_3a_ML_1ch` | 65,793 | 64,800 | 23,328,000 |
| `System_3b_ML_2ch` | 66,049 | 65,056 | 23,420,160 |
| `System_4_Hybrid_RLS_TCN` | 65,793 | 66,944 | 24,099,840 |
| `Ablation_Hybrid_RLS_CNN` | 29,409 | 31,072 | 11,185,920 |
| `System_1_DSP_Raw` | 0 | 20 | 7,200 |
| `System_2_DSP_NLMS` | 0 | 96 | 34,560 |
| `System_2_DSP_RLS` | 0 | 2,144 | 771,840 |

## Stage 2 Quality Gate (System 5 OOF Evaluation)
### EM (`n_windows=63,088`, bad_rate=0.324)
**logreg** rejection curve:
| Reject % | HR MAE (BPM) | Mean Window F1 |
|---:|---:|---:|
| 0% | 4.85 | 0.9637 |
| 5% | 3.60 | 0.9720 |
| 10% | 3.29 | 0.9745 |
| 15% | 3.08 | 0.9761 |
| 20% | 2.81 | 0.9785 |
| 30% | 2.54 | 0.9810 |
| 40% | 2.39 | 0.9824 |
| 50% | 2.31 | 0.9833 |
**lightgbm** rejection curve:
| Reject % | HR MAE (BPM) | Mean Window F1 |
|---:|---:|---:|
| 0% | 4.85 | 0.9637 |
| 5% | 3.74 | 0.9715 |
| 10% | 3.30 | 0.9748 |
| 15% | 3.04 | 0.9769 |
| 20% | 2.83 | 0.9785 |
| 30% | 2.52 | 0.9812 |
| 40% | 2.31 | 0.9831 |
| 50% | 2.17 | 0.9843 |
### COMBINED (`n_windows=63,088`, bad_rate=0.316)
**logreg** rejection curve:
| Reject % | HR MAE (BPM) | Mean Window F1 |
|---:|---:|---:|
| 0% | 3.90 | 0.9687 |
| 5% | 3.53 | 0.9717 |
| 10% | 3.24 | 0.9743 |
| 15% | 2.97 | 0.9767 |
| 20% | 2.77 | 0.9783 |
| 30% | 2.53 | 0.9805 |
| 40% | 2.38 | 0.9822 |
| 50% | 2.32 | 0.9828 |
**lightgbm** rejection curve:
| Reject % | HR MAE (BPM) | Mean Window F1 |
|---:|---:|---:|
| 0% | 3.90 | 0.9687 |
| 5% | 3.52 | 0.9723 |
| 10% | 3.10 | 0.9758 |
| 15% | 2.83 | 0.9780 |
| 20% | 2.63 | 0.9797 |
| 30% | 2.31 | 0.9827 |
| 40% | 2.09 | 0.9846 |
| 50% | 1.99 | 0.9855 |

## Stress Tests (`em`, mean across all 44 records)
| Condition | SNR (dB) | System | F1 @50ms | HR MAE (BPM) |
|---|---:|---|---:|---:|
| `nominal` | 0 | `System_1_DSP_Raw` | 0.6920 | 14.85 |
| `nominal` | 0 | `System_2_DSP_RLS` | 0.7765 | 1.43 |
| `nominal` | 0 | `System_3a_ML_1ch` | 0.8992 | 11.14 |
| `nominal` | 0 | `System_3b_ML_2ch` | 0.9513 | 5.67 |
| `nominal` | 0 | `System_4_Hybrid_RLS_TCN` | 0.9628 | 4.53 |
| `nominal` | -6 | `System_1_DSP_Raw` | 0.5456 | 40.63 |
| `nominal` | -6 | `System_2_DSP_RLS` | 0.7711 | 2.06 |
| `nominal` | -6 | `System_3a_ML_1ch` | 0.8192 | 18.45 |
| `nominal` | -6 | `System_3b_ML_2ch` | 0.9127 | 10.11 |
| `nominal` | -6 | `System_4_Hybrid_RLS_TCN` | 0.9385 | 8.82 |
| `path_shift` | 0 | `System_1_DSP_Raw` | 0.6633 | 18.19 |
| `path_shift` | 0 | `System_2_DSP_RLS` | 0.7761 | 1.83 |
| `path_shift` | 0 | `System_3a_ML_1ch` | 0.8812 | 11.35 |
| `path_shift` | 0 | `System_3b_ML_2ch` | 0.9393 | 6.11 |
| `path_shift` | 0 | `System_4_Hybrid_RLS_TCN` | 0.9591 | 5.04 |
| `path_shift` | -6 | `System_1_DSP_Raw` | 0.5310 | 38.36 |
| `path_shift` | -6 | `System_2_DSP_RLS` | 0.7541 | 5.68 |
| `path_shift` | -6 | `System_3a_ML_1ch` | 0.7995 | 17.71 |
| `path_shift` | -6 | `System_3b_ML_2ch` | 0.8901 | 9.69 |
| `path_shift` | -6 | `System_4_Hybrid_RLS_TCN` | 0.9257 | 11.12 |
| `nonlinearity` | 0 | `System_1_DSP_Raw` | 0.7295 | 7.62 |
| `nonlinearity` | 0 | `System_2_DSP_RLS` | 0.7716 | 1.67 |
| `nonlinearity` | 0 | `System_3a_ML_1ch` | 0.9272 | 7.74 |
| `nonlinearity` | 0 | `System_3b_ML_2ch` | 0.9515 | 5.60 |
| `nonlinearity` | 0 | `System_4_Hybrid_RLS_TCN` | 0.9525 | 6.07 |
| `nonlinearity` | -6 | `System_1_DSP_Raw` | 0.6771 | 20.59 |
| `nonlinearity` | -6 | `System_2_DSP_RLS` | 0.7622 | 3.91 |
| `nonlinearity` | -6 | `System_3a_ML_1ch` | 0.8598 | 15.92 |
| `nonlinearity` | -6 | `System_3b_ML_2ch` | 0.9089 | 11.39 |
| `nonlinearity` | -6 | `System_4_Hybrid_RLS_TCN` | 0.9045 | 13.87 |
| `ref_leakage` | 0 | `System_1_DSP_Raw` | 0.6920 | 14.85 |
| `ref_leakage` | 0 | `System_2_DSP_RLS` | 0.7428 | 2.06 |
| `ref_leakage` | 0 | `System_3a_ML_1ch` | 0.8992 | 11.14 |
| `ref_leakage` | 0 | `System_3b_ML_2ch` | 0.9508 | 5.68 |
| `ref_leakage` | 0 | `System_4_Hybrid_RLS_TCN` | 0.9559 | 5.52 |
| `ref_leakage` | -6 | `System_1_DSP_Raw` | 0.5456 | 40.63 |
| `ref_leakage` | -6 | `System_2_DSP_RLS` | 0.6942 | 3.17 |
| `ref_leakage` | -6 | `System_3a_ML_1ch` | 0.8192 | 18.45 |
| `ref_leakage` | -6 | `System_3b_ML_2ch` | 0.9105 | 10.29 |
| `ref_leakage` | -6 | `System_4_Hybrid_RLS_TCN` | 0.9326 | 9.72 |

## DSP Preprocessing Ablation (FIR Latency-Compensated vs. Causal IIR)
| Variant | SNR (dB) | F1 @50ms | Abs Timing Err @50ms (ms) |
|---|---:|---:|---:|
| `raw_rls` | 12 | 0.7780 | 46.30 |
| `causal_iir_0.5_40hz` | 12 | 0.0422 | 26.12 |
| `linear_fir_compensated` | 12 | 0.7767 | 46.30 |
| `raw_rls` | 0 | 0.7765 | 46.14 |
| `causal_iir_0.5_40hz` | 0 | 0.0423 | 26.71 |
| `linear_fir_compensated` | 0 | 0.7747 | 46.10 |
