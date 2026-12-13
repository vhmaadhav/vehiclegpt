# Round 2 Human Gold Evaluation Guidelines (200 Prompts)

> **Integrity Rule:** Every gold question and every reviewer label MUST be written by humans. Coding agents only maintain scripts, templates, and verification tooling in `gold/`.

## 1. Objective

Validate that VehicleGPT's offline telemetry reasoning, refusal calibration, and deterministic answer grounding generalize to **200 independently authored human questions** labeled blindly by **two independent reviewers** (`reviewer_1` and `reviewer_2`) with inter-annotator agreement measured by **Cohen's kappa ($\kappa$)**.

Target inter-annotator agreement: **$\kappa \ge 0.80$** on `tool_family` (substantial/almost-perfect agreement before adjudication).

## 2. Stratified 200-Prompt Quota Plan

Authors should aim for **200 unique questions** using [`gold/template_round2.csv`](template_round2.csv), distributed across all 9 VehicleGPT tool families plus refusal/abstention categories and all 3 vehicles (`synthetic`, `ev_diag`, `mach_e`):

| Category / Label | Target Count | Scope / Guidance for Human Authors |
|---|---|---|
| `signal_daily_mean` | 25 | Multi-day, single-day, calendar-date, relative, and sub-day (`last 2 hours`, `this morning`, `last night`) requests across available signals. |
| `largest_daily_drop` | 15 | Steepest single-day decline queries across signals and date ranges. |
| `find_events` | 20 | Natural phrasings for driver takeovers (`ADAS_DISENGAGE`), thermal alerts (`BATTERY_OVERHEAT_WARN`), and `mach_e` cruise transitions (`CRUISE_STATE_CHANGE`). |
| `signal_before_event` | 20 | Pre-event window queries (numeric and spoken minutes, 1–240 min). |
| `compare_modes` | 15 | Urban/city vs highway comparisons across signals. |
| `explain_change` | 20 | Range loss / energy increase attribution questions (both dated and full-period). |
| `pre_event_replay` | 15 | High-rate 1 Hz trace questions (seconds or minutes before an alert/event). |
| `list_anomalies` | 15 | Threshold, hysteresis, and CUSUM efficiency-drift queries. |
| `trip_summary` | 15 | Highway-like vs urban-like trip segmentation summaries. |
| `other` (Refusals & Edge Cases) | 40 | Split across: out-of-domain/prediction (`unsupported`), future ISO/calendar dates (`unsupported`), ambiguous multi-signal or vague dates (`ambiguous`), unavailable signal on `mach_e` (`signal_unavailable`), outside retention window (`outside_retention`), and sub-day `largest_daily_drop` (`unsupported`). |
| **Total** | **200** | **Target vehicle split:** ~90 `synthetic`, ~70 `ev_diag`, ~40 `mach_e`. |

### Style Diversity Requirements
- **Zero template copying:** Do NOT copy or lightly edit strings from `data/queries.jsonl` or `data/stress_100.jsonl`. `prepare_blind_sheets.py validate` enforces automated leakage checking.
- **Natural driver speech:** Include at least 40 colloquial/spoken-style queries suitable for voice ASR testing (e.g., natural phrasing, spoken numbers, informal signal descriptions).
- **Explicit `reference_time`:** For any relative date phrase (`yesterday`, `last week`, `last 2 hours`, `this morning`, `last night`, or month-day without year), record an explicit ISO-8601 UTC timestamp in `reference_time` (e.g. `2026-10-15T14:30:00Z`) or leave blank to use the vehicle's default recording end time.

## 3. Valid Labels

### Tool Family Labels (`tool_family`, `reviewer_1_label`, `reviewer_2_label`)
Use `--labels` with `gold/kappa.py` (or the default Round 2 set in `prepare_blind_sheets.py` / `eval_gold.py`):
- `signal_daily_mean`
- `largest_daily_drop`
- `find_events`
- `signal_before_event`
- `compare_modes`
- `explain_change`
- `pre_event_replay`
- `list_anomalies`
- `trip_summary`
- `other` (question cannot be answered by any of the 9 families, e.g., weather, prediction, unsupported signal, vague/future date)

### Expected Status Labels (`expected_status`, `reviewer_1_status`, `reviewer_2_status`)
- `ok` — full coverage answer expected
- `partial_coverage` — answer expected with explicit partial-coverage disclosure
- `no_events` — valid event query where zero matching events exist in window
- `outside_retention` — valid query outside the vehicle's recorded date span
- `signal_unavailable` — signal not logged on the selected vehicle (e.g. `soc_pct` on `mach_e`)
- `ambiguous` — multiple signals/events or vague time phrase requiring clarification
- `unsupported` — out-of-domain, future date, prediction, or invalid window (e.g., sub-day `largest_daily_drop`)

## 4. End-to-End Blinded Workflow

1. **Authoring:** Copy `gold/template_round2.csv` to `gold/authored_200.csv` and have human authors write 200 questions (`author_id`, `vehicle`, `reference_time`, `question_text`, plus optional author expectations).
2. **Validate & Check Leakage:**
   ```bash
   python3 gold/prepare_blind_sheets.py validate gold/authored_200.csv
   ```
3. **Generate Blinded Reviewer Sheets (strips all author labels & notes):**
   ```bash
   python3 gold/prepare_blind_sheets.py split gold/authored_200.csv --out-dir gold/blind
   ```
   Send `gold/blind/reviewer_1_blind.csv` to Reviewer 1 and `gold/blind/reviewer_2_blind.csv` to Reviewer 2. Reviewers MUST work independently without seeing each other's labels.
4. **Merge & Compute Cohen's Kappa ($\kappa$):**
   ```bash
   python3 gold/prepare_blind_sheets.py merge gold/authored_200.csv \
     gold/blind/reviewer_1_blind.csv gold/blind/reviewer_2_blind.csv \
     --out gold/gold_200_merged.csv \
     --disagreements gold/disagreements.csv
   ```
   You can also verify tool-family $\kappa$ directly with `gold/kappa.py`:
   ```bash
   python3 gold/kappa.py gold/gold_200_merged.csv \
     --labels signal_daily_mean,largest_daily_drop,find_events,signal_before_event,compare_modes,explain_change,pre_event_replay,list_anomalies,trip_summary,other
   ```
5. **Adjudicate Disagreements:** Both reviewers discuss every row in `gold/disagreements.csv`, write the final agreed label into `tool_family` / `expected_status` and the rationale into `reviewer_notes` in `gold/gold_200_adjudicated.csv`. **Never overwrite `reviewer_1_label` or `reviewer_2_label`** so pre-adjudication $\kappa$ remains auditable.
6. **Evaluate VehicleGPT on Adjudicated Gold Set:**
   ```bash
   # Live MiniCPM5-1B-Q4_K_M with Q-SIG & CEL enabled:
   python3 gold/eval_gold.py gold/gold_200_adjudicated.csv \
     --binary /path/to/llama-server \
     --model /path/to/MiniCPM5-1B-Q4_K_M.gguf \
     --qsig --cel \
     --out results/gold/human_gold_200_q4km.json \
     --summary results/gold/SUMMARY.md
   ```
