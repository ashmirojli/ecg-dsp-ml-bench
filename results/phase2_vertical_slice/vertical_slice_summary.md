# Phase 2 Vertical Slice Results (`train=[100, 101, 106]`, `test=[114]`, `em` noise)

- **Stage 1 ANC + data prep time:** 4.07s
- **Clean Pan-Tompkins sanity (`114`):** F1@50ms=0.9715, F1@75ms=0.9997, HR MAE=0.06 BPM

## Stage 1 ANC SNR Gain on Test Record `114`
| SNR (dB) | NLMS Gain (dB) | RLS Gain (dB) | RLS Resets |
|---:|---:|---:|---:|
| 12 | -7.50 | 2.74 | 0 |
| 6 | -1.58 | 8.69 | 0 |
| 0 | 3.68 | 12.00 | 0 |
| -6 | 5.93 | 8.45 | 0 |

## Neural Model Training Profile
| System | Params | Epochs | Train Time (s) | Best Val Loss | Device |
|---|---:|---:|---:|---:|---|

## Test Metrics on Subject `114`
| System | SNR (dB) | F1 @50ms | F1 @75ms | HR MAE (BPM) | RR MAE (ms) |
|---|---:|---:|---:|---:|---:|
| `System_1_DSP_Raw` | 12 | 0.9651 | 0.9997 | 0.06 | 1.4 |
| `System_2_DSP_NLMS` | 12 | 0.9603 | 0.9855 | 1.54 | 2.4 |
| `System_2_DSP_RLS` | 12 | 0.9611 | 0.9995 | 0.08 | 1.6 |
| `System_1_DSP_Raw` | 6 | 0.9688 | 0.9997 | 0.06 | 1.8 |
| `System_2_DSP_NLMS` | 6 | 0.9572 | 0.9921 | 1.03 | 2.3 |
| `System_2_DSP_RLS` | 6 | 0.9667 | 0.9997 | 0.06 | 1.7 |
| `System_1_DSP_Raw` | 0 | 0.7246 | 0.8316 | 20.56 | 8.5 |
| `System_2_DSP_NLMS` | 0 | 0.9608 | 0.9861 | 1.61 | 2.5 |
| `System_2_DSP_RLS` | 0 | 0.9513 | 0.9997 | 0.06 | 1.6 |
| `System_1_DSP_Raw` | -6 | 0.3759 | 0.5007 | 71.45 | 27.2 |
| `System_2_DSP_NLMS` | -6 | 0.7138 | 0.7999 | 24.97 | 10.7 |
| `System_2_DSP_RLS` | -6 | 0.8464 | 0.9821 | 1.70 | 3.9 |
