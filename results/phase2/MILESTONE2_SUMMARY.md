# EAVR Milestone 2 — Mandatory Experiments Report (E5–E9)

Generated: `2026-11-25T09:11:39+00:00`

## Experiment E5 — Existing Q-SIG (Single-Axis) vs Dual-Axis Q-SIG

- **Dual-Axis 4-Regime Quad Exact Accuracy:** `20/20` (`100.0%`)
- **Normal Operating Regimes Accepted:** Single-Axis `4/6` → Dual-Axis **`6/6`**
- **Genuine Corroborated Faults Preserved (NOT suppressed):** Single-Axis `3/6` → Dual-Axis **`6/6`**
- **Sensor Corruption / Ambiguous Abstained:** Single-Axis `8/8` → Dual-Axis **`8/8`**

## Experiment E6 — Earliest-Event Diagnosis vs Multi-Hypothesis Ranking

| Method | Top-1 | Top-3 | False Positives (on Sensor/Unknown) | Ambiguous/Abstained | Median Detection Delay |
|---|---|---|---|---:|---:|
| `earliest_event` | `3/18` (16.7%) | 3/18 (single-output) | 3 | 0 (no abstention) | N/A |
| **`multi_hypothesis_ranking`** | **`18/18` (100.0%)** | **`18/18` (100.0%)** | **0** | 1 | `240 s` |

## Experiment E7 — Without Contradictory Evidence vs With Contradictory Evidence

| Configuration | Top-1 | Top-3 | False Positives | Mean Top-1/Top-2 Margin |
|---|---|---|---:|---:|
| `without_contradictory` | `18/18` (100.0%) | `18/18` | 0 | `0.7638` |
| **`with_contradictory`** | **`18/18` (100.0%)** | **`18/18`** | **0** | **`0.8966`** |

## Experiment E8 — Fixed Evidence Retrieval vs Next-Best Evidence (EIG)

- **Initial partial-telemetry Top-1 (before retrieval):** `0/11`

| Retrieval Policy | Top-1 After 1 Extra Signal | Mean Step-1 Entropy Drop (bits) | Mean Extra Signals to Resolve |
|---|---:|---:|---:|
| `fixed_order` | `2/11` | `0.2261` | `3.27` |
| **`next_best_evidence_eig`** | **`3/11`** | **`0.5846`** | **`2.45`** |

## Experiment E9 — Cross-Dataset External Evaluation (Renumics vs TUM 7-EV vs Beihang Real Faults)

- **Renumics (10 sessions / 5 EV models, synthetic):** Natural Kelvin temp defect caught **`10/10`**, clean `soc_pct` accepted **`10/10`**.
- **TUM 7-EV UDS (2× VW ID.3 + 5× CUPRA Born, real):** Natural `soc_pct` accepted **`6/7`**, genuine corroborated thermal faults preserved **`5/7`**, Kelvin corruption caught **`7/7`**.
- **Beihang 515-EV Real Faults (VIN-level split: 5 cal normal `GIS/0..4`, 5 held-out normal `GIS/5..9`, 4 real disassembly-verified fault EVs `ISC`/`EA`/`TR`/`EL`):**
  - Held-out normal fleet VINs accepted (`HIGH_TRUST_NORMAL`): **`4/5`**
  - Real disassembly-verified safety faults detected & preserved (NOT suppressed): **`3/4`** (Top-3 diagnostic attribution: `4/4`)
  - Injected sensor corruption on held-out normal VINs abstained: **`10/10`**

### Beihang Per-Vehicle Results (Strict VIN-Level Held-Out Set)

| Vehicle ID | Group | Fault Code | Quad State | Trust $T$ | Abnormality $A$ | Max Spread (mV) | Max Temp (°C) |
|---|---|---|---|---:|---:|---:|---:|
| `gis_normal_5` | `held_out_normal` | `NORMAL` | `HIGH_TRUST_NORMAL` | 0.90 | 0.00 | 0.0 | 28.9 |
| `gis_normal_6` | `held_out_normal` | `NORMAL` | `HIGH_TRUST_NORMAL` | 0.90 | 0.00 | 0.0 | 31.8 |
| `gis_normal_7` | `held_out_normal` | `NORMAL` | `HIGH_TRUST_NORMAL` | 0.90 | 0.00 | 0.0 | 30.2 |
| `gis_normal_8` | `held_out_normal` | `NORMAL` | `LOW_TRUST_SENSOR_FAULT` | 0.25 | 0.00 | 0.0 | 29.9 |
| `gis_normal_9` | `held_out_normal` | `NORMAL` | `HIGH_TRUST_NORMAL` | 0.90 | 0.00 | 0.0 | 26.9 |
| `beihang_isc` | `real_disassembly_fault` | `ISC` | `HIGH_TRUST_FAULT` | 0.85 | 0.92 | 1613.0 | 39.0 |
| `beihang_ea` | `real_disassembly_fault` | `EA` | `HIGH_TRUST_FAULT` | 0.85 | 0.65 | 98.0 | 38.0 |
| `beihang_tr` | `real_disassembly_fault` | `TR` | `HIGH_TRUST_FAULT` | 1.00 | 0.92 | 1170.0 | 61.0 |
| `beihang_el` | `real_disassembly_fault` | `EL` | `LOW_TRUST_INVESTIGATE` | 0.25 | 0.92 | 263.0 | 36.0 |
