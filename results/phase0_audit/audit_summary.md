# Phase 0 Surgical Data Audit Summary

## 1. MIT-BIH Arrhythmia Database (`mitdb`)
- **Total records:** 48
- **Excluded paced records:** `102, 104, 107, 217`
- **Retained non-paced records:** 44 across **43 unique subjects** (`201` + `202` paired)
- **Non-paced records missing `MLII`:** `None`
- **Non-paced records with `MLII` NOT on ch 0:** `['114']`
- **Channel layouts across 48 records:** `{'MLII | V5': 2, 'MLII | V1': 40, 'V5 | V2': 2, 'MLII | V2': 2, 'V5 | MLII': 1, 'MLII | V4': 1}`

### `.atr` Annotation Symbols (44 Non-Paced Records)
| Symbol | Count | Category (Reference) |
|---|---:|---|
| `N` | 74,546 | Beat (AAMI non-paced) |
| `L` | 8,075 | Beat (AAMI non-paced) |
| `R` | 7,259 | Beat (AAMI non-paced) |
| `V` | 6,903 | Beat (AAMI non-paced) |
| `A` | 2,546 | Beat (AAMI non-paced) |
| `+` | 1,173 | Non-beat marker |
| `F` | 803 | Beat (AAMI non-paced) |
| `~` | 573 | Non-beat marker |
| `!` | 472 | Non-beat marker |
| `"` | 437 | Non-beat marker |
| `j` | 229 | Beat (AAMI non-paced) |
| `x` | 193 | Non-beat marker |
| `a` | 150 | Beat (AAMI non-paced) |
| `|` | 131 | Non-beat marker |
| `E` | 106 | Beat (AAMI non-paced) |
| `J` | 83 | Beat (AAMI non-paced) |
| `e` | 16 | Beat (AAMI non-paced) |
| `Q` | 15 | Beat (AAMI non-paced) |
| `[` | 6 | Non-beat marker |
| `]` | 6 | Non-beat marker |
| `S` | 2 | Beat (AAMI non-paced) |

## 2. MIT-BIH Noise Stress Test Database (`nstdb`)
| Noise | Duration (min) | ch0-ch1 Corr | ch0 RMS 0-20m (mV) | ch0 RMS 20-30m (mV) | Test/Train RMS Ratio |
|---|---:|---:|---:|---:|---:|
| `bw` | 30.09 | -0.6893 | 0.4733 | 0.4509 | 0.953x |
| `em` | 30.09 | -0.4360 | 0.7016 | 0.7837 | 1.117x |
| `ma` | 30.09 | 0.1124 | 0.1755 | 0.2229 | 1.270x |

### `nstdb` ch0 Bandpower Distribution (`0-20 min` vs `20-30 min`)
| Noise | Split | <0.5 Hz | 0.5-5 Hz | 5-15 Hz | 15-40 Hz | >40 Hz |
|---|---|---:|---:|---:|---:|---:|
| `bw` | 0-20 min | 0.979 | 0.012 | 0.000 | 0.001 | 0.001 |
| `bw` | 20-30 min | 0.973 | 0.015 | 0.000 | 0.001 | 0.001 |
| `em` | 0-20 min | 0.454 | 0.450 | 0.073 | 0.006 | 0.001 |
| `em` | 20-30 min | 0.361 | 0.534 | 0.084 | 0.006 | 0.001 |
| `ma` | 0-20 min | 0.744 | 0.096 | 0.015 | 0.090 | 0.020 |
| `ma` | 20-30 min | 0.723 | 0.159 | 0.008 | 0.050 | 0.010 |
