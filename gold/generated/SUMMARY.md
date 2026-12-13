# EAVR-Gold-200 — Automated Gold Benchmark Factory Report

## 1. Benchmark Overview & Statistical Scope

`EAVR-Gold-200` (`eavr-gold-factory-v1`) is a 200-question evaluation suite generated deterministically from real and synthetic telemetry without using an LLM to invent ground-truth labels.

> **Statistical Scope Distinction:** Question count (`200`) $\neq$ unique physical vehicle count $\neq$ independent real fault vehicle count. Multiple questions over the same vehicle do not create additional independent fault vehicles.

| Metric / Source | Count | Details |
| --- | ---: | --- |
| Total generated questions | **200** | 7 categories (`35+40+35+35+25+20+10`) |
| Independent real disassembly-verified fault EVs | **4** | Beihang `ISC`, `EA`, `TR`, `EL` (Nature Comm 2025) |
| Held-out real normal fleet EVs (Beihang) | **5** | `gis_normal_5..9` (`gis_normal_0..4` calibration strictly excluded) |
| Production EVs (TUM UDS) | **7** | `CUP1..CUP5` (CUPRA Born), `ID1..ID2` (VW ID.3) |
| Multi-vehicle EV models (Renumics) | **5** | `Hyundai_Ioniq_5`, `Kia_EV6`, `MB_EQS_350`, `Tesla_S`, `Tesla_Y` |
| VehicleGPT SQLite vehicles | **3** | `ev_diag`, `mach_e`, `synthetic` |
| Controlled physics / fault / multi-hyp / NBE / open-set scenarios | **71** | Synthetic controlled diagnostic & escalation testbeds |

## 2. Leakage Audit & Blind Integrity

- **Prompt leakage against existing benchmarks** (`queries.jsonl`, `stress_100.jsonl`, `gold/template_round2.csv`): **`0`**
- **Beihang calibration VIN leakage** (`gis_normal_0..4`): **`0`**
- **Blind benchmark purity** (`benchmark_v1.jsonl` contains zero oracle fields): **Passed (`true`)**
- **Answer-key protection:** `answer_key_v1.jsonl` is stored strictly outside Git (`private_gold/answer_key_v1.jsonl`) and `.gitignore`d (`gold/generated/answer_key*.jsonl`).

## 3. Baseline Model Comparison (`MiniCPM5-1B-Q4_K_M` Pi 5 vs `Q8_0` Reference)

Both runs executed with `--qsig --cel` enabled after fixing the sub-day `_span()` rendering bug in `demo/render.py` (which previously subtracted 1 day from non-midnight sub-day endpoints like `"this morning"`, caught by CEL Check 1 without relaxing `cel/verifier.py`).

| Metric | `MiniCPM5-1B-Q4_K_M` (Pi 5 Deployment) | `MiniCPM5-1B-Q8_0` (Laptop Reference) |
| --- | --- | --- |
| Hardware / Budget | Raspberry Pi 5, 2 ARM64 cores, 2 GiB zero-swap cgroup | x86_64 laptop CPU |
| Live SQLite NL + Abstention | **52 / 53 (98.11%)** | **53 / 53 (100.0%)** |
| NumberAudit (zero invented numbers) | **53 / 53 (100.0%)** | **53 / 53 (100.0%)** |
| CEL Verification (strict verifier) | **53 / 53 (100.0%)** | **53 / 53 (100.0%)** |
| Deterministic EAVR scenarios | **147 / 147 (100.0%)** | **147 / 147 (100.0%)** |
| Latency (p50) | **934.9 ms** | **410.8 ms** |
| Peak cgroup memory (`memory.peak`) | **848.1 MiB** (`889,290,752 B`, `oom_kill=0`) | — |
| Thermal / Throttling | Max **69.95 °C**, `pauses=0`, `throttled=0x0` | Max **48.1 °C** |

### Quantization Failure Analysis (`Q4_K_M`)

- **`EAVR-GOLD-011`** (*"Compute mean driving speed over the last 2 hours."* on `ev_diag`, ref `2026-10-15T14:30:00Z`): `MiniCPM5-1B-Q4_K_M` routed correctly to `signal_daily_mean` with exact sub-day timestamps (`15 Oct 12:30 to 15 Oct 14:30`), passing both NumberAudit and CEL, but selected `range_km` instead of `speed_kmh`. `Q8_0` selected `speed_kmh` cleanly. `EAVR-Gold-200` remains frozen as a held-out benchmark; no prompt tuning or training examples are derived from it.

## 4. Stratified Human Audit Sheets

Blinded reviewer CSVs (`reviewer_1_audit_70.csv` & `reviewer_2_audit_70.csv`, 10 items per category = 70 questions; plus full 200-question sheets) are populated with actual Raspberry Pi 5 **`MiniCPM5-1B-Q4_K_M`** system responses and contain zero oracle fields. Once graded by two independent reviewers, score agreement and Cohen's $\kappa$ via:

```bash
python3 gold/validate_benchmark.py score-reviewers \
  --r1 gold/generated/reviewer_1_audit_70.csv \
  --r2 gold/generated/reviewer_2_audit_70.csv \
  --out gold/generated/adjudication_audit_70.csv
```
