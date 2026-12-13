# Proposal: On-device natural-language vehicle information assistant

Tata Elxsi Case Study 5 (Natural Language Vehicle Information using On-Device SLM/LLM).
Evidence from a reproducible benchmark run on 2026-10-22. Full tables: [`results/summary.md`](../results/summary.md).

## 1. Recommendation

Build the assistant as a **hybrid**:

1. A **rule router** picks the query family (five tools).
2. A **small instruct model** fills that tool's arguments under a **per-tool flat JSON schema** (llama.cpp constrained decoding). The model never sees or writes raw data.
3. **Deterministic code** runs the query against a local store, validates the result, and only then the model writes the explanation.

This is arm **C** in the benchmark. It was the most reliable arm for every model tested: 100% of outputs were schema-valid, and its p95 latency stayed under 2 s on the GPU for every model. Free generation (arm A) is more accurate for the 2B and 4B models on the GPU (96% and 99.5%), but it is slower, its tail latency reaches several seconds on two threads, and it is not guaranteed valid. Full per-question and per-family results are in [`results/METRICS.md`](../results/METRICS.md).

**Model choice is a trade-off, not a single winner.** No tested configuration gave both at least 80% correct answers and p50 under 2 s on the 2-thread CPU proxy. The options are:

| Target | Model (arm C) | Correct answer (GPU, 200 q) | Correct answer (CPU proxy, 50 q) | p50 latency, 2 threads |
|---|---|---|---|---|
| Speed first | MiniCPM5-1B Q4_K_M | 77.5% | 74% | 1.34 s |
| Speed first (alt) | Bonsai 1.7B Q1_0 | 72.0% | 74% | 1.73 s |
| Balanced | Bonsai 2B Q2_0 (ternary) | 87.5% | 86% | 2.65 s |
| Quality first | MiniCPM5-2B Q4_K_M | 94.5% | 92% | 3.06 s |
| Quality first (alt) | Bonsai 4B PQ2_0 | 95.5% | 92% | 6.90 s |

Recommended next step: measure these same configurations on the actual target board (ARM, 2 cores) and with 4 threads. The 2-thread x86 numbers are a proxy only.

## 2. What was tested

- **Data:** synthetic 21-day vehicle store (speed, state of charge, battery temperature, energy use, range, ADAS disengagements, overheating warnings). A battery-degradation trend starts on day 7 and overheating is injected on three days. 200 questions across five families (trend, largest drop, event list, signal before event, city vs highway), with gold answers computed by the same tool code that answers them.
- **Models:** MiniCPM5-1B Q4_K_M and Q8_0, MiniCPM5-2B Q4_K_M, Bonsai 1.7B Q1_0, Bonsai 2B PQ2_0 and Q2_0, Bonsai 4B PQ2_0. Seven candidates, from the PDF's reference set and the Bonsai and MiniCPM families.
- **Arms:** A free JSON with one retry; B one flat union schema for all tools; C router plus per-tool schema; R rules only (no LLM).
- **Hardware:** predator (Linux, i7-13700HX, 24 threads, RTX 4060 Laptop 8 GiB). GPU runs on all 200 questions. A 2-thread CPU pass on the first 50 questions, as a proxy for the 2-core target.
- **Settings:** temperature 0 (deterministic), thinking disabled for all models.

## 3. Results

### 3.1 Answer correctness, GPU, 200 questions

| Model | A free+retry | B union schema | C router+schema | R rules only |
|---|---|---|---|---|
| MiniCPM5-1B Q4_K_M | 25.0 | 55.5 | 77.5 | 29.5 |
| MiniCPM5-1B Q8_0 | 64.5 | 64.5 | 83.5 | 29.5 |
| MiniCPM5-2B Q4_K_M | 96.0 | 80.0 | 94.5 | 29.5 |
| Bonsai 1.7B Q1_0 | 55.0 | 51.5 | 72.0 | 29.5 |
| Bonsai 2B PQ2_0 | 73.5 | 57.5 | 87.5 | 29.5 |
| Bonsai 2B Q2_0 | 73.0 | 57.5 | 87.5 | 29.5 |
| Bonsai 4B PQ2_0 | 99.5 | 79.5 | 95.5 | 29.5 |

### 3.2 Validity and latency, arm C (GPU)

| Model | Valid | p50 s | p95 s |
|---|---|---|---|
| MiniCPM5-1B Q4_K_M | 100% | 0.19 | 0.23 |
| MiniCPM5-1B Q8_0 | 100% | 0.24 | 0.29 |
| MiniCPM5-2B Q4_K_M | 100% | 0.36 | 0.41 |
| Bonsai 1.7B Q1_0 | 100% | 0.17 | 0.19 |
| Bonsai 2B PQ2_0 | 100% | 0.28 | 0.32 |
| Bonsai 2B Q2_0 | 100% | 0.31 | 0.35 |
| Bonsai 4B PQ2_0 | 100% | 0.52 | 0.55 |

### 3.3 Two-thread CPU proxy, first 50 questions

| Model | A correct / p50 s | B correct / p50 s | C correct / p50 s | C p95 s |
|---|---|---|---|---|
| MiniCPM5-1B Q4_K_M | 16% / 4.02 | 56% / 1.35 | 74% / 1.34 | 1.57 |
| MiniCPM5-1B Q8_0 | 64% / 2.06 | 64% / 1.90 | 82% / 2.12 | 3.07 |
| MiniCPM5-2B Q4_K_M | 92% / 3.22 | 82% / 3.08 | 92% / 3.06 | 3.48 |
| Bonsai 1.7B Q1_0 | 58% / 1.86 | 54% / 1.73 | 74% / 1.73 | 1.88 |
| Bonsai 2B Q2_0 | 78% / 5.08 | 62% / 2.48 | 86% / 2.65 | 3.01 |
| Bonsai 4B PQ2_0 | 98% / 6.29 | 84% / 6.36 | 92% / 6.90 | 7.45 |
| Bonsai 2B PQ2_0 | not measured (runtime crash, see §5) | | | |

The CPU answers match the GPU answers on the same 50 questions, so decoding is deterministic. Threads change latency, not quality.

## 4. Hypothesis verdicts

- **H1 (≤2B model, arm C, ≥90% valid, ≥80% correct, p50 < 2 s): partly supported.** Validity is 100%. Correctness is ≥80% only for models that exceed 2 s on two threads, and the models under 2 s are at 72–77%. **Not met simultaneously on this proxy.**
- **H2 (parameter count matters more than quantisation):** partly supported. Bonsai 2B ternary (0.52 GB) matches MiniCPM 1B Q8 (1.15 GB) on accuracy (87.5% vs 83.5% GPU) at similar latency. Size still matters: the 2B and 4B models are clearly ahead of the 1B models at a given quantisation.
- **H3 (decision logic plus a small model beats either alone):** supported. Rules alone reach 29.5%. The hybrid reaches 72–95%.
- **H0-b (sub-2B models cannot produce valid tool calls):** rejected for constrained decoding. Under arm C every model was 100% valid. Without constraints (arm A), 1B models were valid only 45–78% of the time.

## 5. Failures and risks found

- **PrismML fork CPU crash (Bonsai 2B PQ2_0):** the CPU path aborts with `GGML_ASSERT(ggml_is_padded_1d(a))`. The GPU path works, and so does the 4B PQ2_0 on CPU. This needs a vendor fix or a different packing before CPU deployment.
- **Router is the ceiling for tool choice.** Arm C's tool accuracy is 95.5% for every model. The rule router misroutes exactly nine questions, all "driver takeovers from ADAS" or "List every…" phrasings. An LLM or a classifier trained on paraphrases should close this.
- **Signal selection is the main argument error.** For MiniCPM5-1B Q4, 45 of 200 arm C outputs have the wrong signal. Stronger models make far fewer of these errors.
- **Free-form generation is unsafe for this task.** Arm A produces prose before the JSON and wrong key names, and it has a p95 latency of up to 26 s on CPU.
- **Memory numbers are not usable yet.** Peak host RSS includes the CUDA runtime, and GPU runs keep weights in VRAM. The 2 GB budget must be measured on the target board with CPU-only inference.
- **Dataset is synthetic.** Results measure decoding and routing behaviour, not accuracy on real vehicle logs.
- **Single run per configuration.** Temperature 0 makes runs repeatable, but no seed variance was measured.

## 6. Architecture for the target

```
sensors/buses (CAN/CAN-FD, SOME/IP, VHAL, QNX logs, ADAS)  -- read-only tap, no write path to safety ECUs
        |
ingest + normalise  ->  raw ring buffer (1-3 days)  +  1-minute rollups (weeks; ~0.6 GB for 300 signals, est.)
        |
deterministic events (thresholds, z-score, CUSUM)
        |
query layer (parameterised tools over SQLite/DuckDB)
        ^
rule router (family)  ->  SLM with per-tool JSON schema (constrained)  ->  validate  ->  query
        |
explanation (short free decode over returned rows)  ->  UI (local network only)
```

Storage sizing is an estimate from stated assumptions (300 signals, 10 Hz, 3 bytes per sample): about 0.78 GB/day raw, so raw data is kept for only 1–3 days, and rollups cover several weeks.

## 7. Next steps

1. Measure the chosen two or three configurations on the target ARM board, CPU only, with 2 and 4 threads, on all 200 questions. Measure resident memory there.
2. Replace the rule router with a small classifier trained on paraphrases, or with a constrained LLM router. Keep the rule router as the fallback.
3. Test signal-slot improvements: the schema enum plus per-signal descriptions, and a retrieval step that lists only the signals present in the store.
4. Get the PrismML CPU crash fixed upstream, or drop PQ2_0 for CPU builds.
5. Run a second dataset built from simulator output (CARLA or recorded logs), since the current data is synthetic.

## 8. Limits

Synthetic data. Two-thread x86 proxy rather than ARM. Single deterministic run per configuration. Router and extractor written by us, so the baseline and the hybrid share the same keyword logic. The Elxsi/Tata Elxsi challenge brief is taken from the PDF; the public Tata Elxsi site did not list it.
