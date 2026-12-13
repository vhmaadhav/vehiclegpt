# Competitive Model Audit: `MiniCPM5-1B` vs `EdgeCar-0.5B` (Phase 2 Step 1)

**Protocol:** Identical blind queries (`data/queries.jsonl` 200q, `data/stress_100.jsonl` 100q, BFCL `VehicleControlAPI` 50q + `Irrelevance` 100q, AbstentionBench 200q), identical Semantic-Alias GBNF tool schema (Arm G v2), identical deterministic SQLite execution, Q-SIG, and CEL verification.

## Head-to-Head Results (Under VehicleGPT Arm G v2 Schema)

| Model | Size (GGUF) | Bench 200q (Arm G v2) | Unseen `stress_100` | Pre-Gen Safety Gate + Pipeline Abstention (BFCL 150 + AbstentionBench 200) | Laptop Model p50 | Pi 5 Model p50 (2G / 2-core) | Full Pi 5 Offline Voice Co-Residency |
|---|---:|---:|---:|---:|---:|---:|---|
| **`MiniCPM5-1B-Q8_0`** (Accuracy Ref) | 1,100 MB | **200 / 200 (100.0%)** | **100 / 100 (100.0%)** | 350 / 350 (100.0%) | `614.4 ms` | `1399.2 ms` | Does not fit in 2 GiB |
| **`MiniCPM5-1B-Q4_K_M`** (**Primary Deployment**) | 656 MB | **199 / 200 (99.5%)** | **100 / 100 (100.0%)** | 350 / 350 (100.0%) | — | `1979.3 ms` | **PASS** (`1993.2 MiB` cold / `1369.4 MiB` warm `unshare -r -n`) |
| **`meettttttttttt/edgecar-0.5b-q4_k_m`** (Competitor) | 380 MB | **157 / 200 (78.5%)** | **91 / 100 (91.0%)** (`71/80` ans) | 350 / 350 (100.0%) | `434.6 ms` | — | Smaller (`380 MB`), but −21.0 pp on 200q & −9.0 pp on `stress_100` under our schema |

## Failure Taxonomy of `EdgeCar-0.5B-Q4_K_M`'s 43 Misses on Bench 200q

Of the 43 incorrect answers (`157/200`), 38 disagreed with the Arm-F reference and 5 shared the same reference error (`soc_pct -> battery_temp_c`). Breakdown of the 38 disagreement failures:

- **By tool family:** `signal_before_event` (**23**), `signal_daily_mean` (**6**), `compare_modes` (**5**), `largest_daily_drop` (**4**).
- **Dominant failure mode 1 — Event-context bleed (`20/38`):** On `signal_before_event` queries mentioning `"overheating alert"`, the model selected `battery_temp_c` instead of the requested target signal (`range_km -> battery_temp_c` × 9, `speed_kmh -> battery_temp_c` × 7, `soc_pct -> battery_temp_c` × 2, `energy_kwh_100km -> battery_temp_c` × 1; plus `battery_temp_c -> speed_kmh` × 1).
- **Dominant failure mode 2 — `range_km` confusion (`23/38` total across families):** Confused `range_km` with `battery_temp_c` (16) or `speed_kmh` (7). The same pattern recurred on `stress_100` (5 of 9 misses were `range_km`, 4 of 9 were `signal_before_event` event-bleed to `battery_temp_c`).

## Scientific Interpretation & Scope Limits

1. **Deployment decision:** Keep `MiniCPM5-1B-Q4_K_M` as primary deployment model (`199/200`, `100/100`). Note carefully that these results establish that `EdgeCar-0.5B-Q4_K_M` performs worse **under our current command schema and zero-shot Arm G v2 evaluation setup** (likely reflecting specialization to EdgeCar's own fine-tuned command syntax), not that the model is generally inferior under its native schema.
2. **Pre-generation safety gate vs LLM abstention:** The identical **350 / 350 (100.0%)** refusal rates on BFCL `VehicleControlAPI` (50/50), BFCL v3 Irrelevance (100/100), and AbstentionBench-200 (200/200) are evidence that **VehicleGPT's pre-generation safety gate works deterministically** across different backing SLMs — they are **not** evidence that `EdgeCar-0.5B` and `MiniCPM5-1B` possess equivalent LLM abstention intelligence.

## Raw Artifacts
- `results/competitive/edgecar_0.5b_laptop/agreement_200q_edgecar_05b_q4km.json`
- `results/competitive/edgecar_0.5b_laptop/stress_100_edgecar_05b_q4km.json`
- `results/competitive/edgecar_0.5b_laptop/bfcl_edgecar_05b_q4km.json`
- `results/competitive/edgecar_0.5b_laptop/abstention_edgecar_05b_q4km.json`
