# Milestone 6.1 WP2 & WP3 — Official AutoHack 38-Feature Reproduction & Hierarchical Ablation

> Trained strictly on `6,922,600` official AutoHack train frames and evaluated on all **`2,711,497`** official held-out test frames · Peak RSS: `7923.95 MiB`.

## 1. Multi-Bus Architecture Comparison (Macro F1 Across C-CAN / P-CAN / B-CAN / Overall)

| Model Family | Architecture | C-CAN F1 | P-CAN F1 | B-CAN F1 | Overall Macro F1 | Overall Macro AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `XGB` | `Arch_B_Unified_Pooled` | 0.7549 | 0.7769 | 0.7276 | **0.7602** | 0.9867 |
| `XGB` | `Arch_A_PerBus_Specialists` | 0.8896 | 0.7997 | 0.7640 | **0.8243** | 0.9964 |
| `XGB` | `Arch_C_Hierarchical_Fusion` | 0.8635 | 0.5865 | 0.7605 | **0.7785** | 0.9949 |
| `RF` | `Arch_B_Unified_Pooled` | 0.7452 | 0.7767 | 0.6979 | **0.7483** | 0.9842 |
| `RF` | `Arch_A_PerBus_Specialists` | 0.7849 | 0.8930 | 0.8334 | **0.8519** | 0.9938 |

## 2. Per-Attack Class Breakdown (`XGB` Architecture B vs A vs C)

| Class | Support | B Pooled (P / R / F1) | A Per-Bus (P / R / F1) | C Hierarchical (P / R / F1) |
| --- | ---: | --- | --- | --- |
| `Normal` | 2,557,180 | 0.983/0.998/0.991 | 0.988/0.999/0.993 | 0.981/0.998/**0.990** |
| `DoS` | 35,629 | 1.000/1.000/1.000 | 1.000/1.000/1.000 | 0.997/1.000/**0.998** |
| `Fuzzing` | 53,164 | 0.996/0.999/0.998 | 0.987/0.999/0.993 | 0.998/0.806/**0.892** |
| `Replay` | 42,030 | 0.793/0.458/0.581 | 0.856/0.645/0.736 | 0.779/0.512/**0.618** |
| `Spoofing` | 22,270 | 0.167/0.003/0.006 | 0.915/0.184/0.306 | 0.937/0.134/**0.234** |
| `UDS_Spoofing` | 1,224 | 0.989/0.982/0.985 | 0.875/0.968/0.919 | 0.928/0.951/**0.940** |
