# VehicleGPT Canonical Pi 5 Runbook (8 Dec 2026)

This runbook specifies the exact command sequence, wall-clock budget, and pass/fail gates for the **final canonical 8 Dec Pi 5 evaluation** on the integrated `r2/integrate` tip (after PR #34 and PR #35 merge).

> [!IMPORTANT]
> **Sealed `ood_v2` discipline:** `bench/ood_r2/ood_v2.jsonl` is **never opened before 8 Dec** and is **scored ONCE** on the frozen shipping configuration after verifying its SHA-256 against `bench/ood_r2/ood_v2.sha256`. All headline accuracy numbers come strictly from that single 8 Dec run.

---

## 1. Dry-Run Verification & Harness Bugs Fixed (4 Dec 2026)

A full end-to-end dry run (with `--dry-run --skip-ood-v2`, `ood_v2` excluded) was executed on the Pi 5 inside `MemoryMax=2G / MemorySwapMax=0 / AllowedCPUs=2-3` ([canonical_dryrun.json](../../results/pi5/canonical_dryrun/canonical_dryrun.json) + `.run-manifest.json`, explicitly tagged `"dry_run": true, "headline_eligible": false` — **not headline numbers**):

- **Harness bugs caught and fixed before 8 Dec:**
  1. `AttributeError: 'SystemTelemetrySampler' object has no attribute 'sample'` — fixed to use the `with run_manifest.SystemTelemetrySampler(...) as sampler:` context manager and `_soak_snapshot()`.
  2. `AttributeError: module 'privacy.tiered_rollups' has no attribute 'build_four_week_fixture'` — fixed to use `init_tiered_db`, `apply_tiered_retention`, and `query_chart_series` (matching `bench/bench_analytics_a5.py`).
  3. `write_manifest(...)` omitted `binary_path` and `telemetry=tel`, risking divergent cap flags between JSON and manifest — fixed so both report `canonical_cap_verified: true`.
  4. `ok_counts` checked `"no_data"` instead of `"no_data_in_window"` / `"partial_coverage"` — fixed.
- **Measured dry-run stage durations (Pi 5, `1,500.0 MHz`, `peak = 771.2 MiB`, `throttled = 0x0`, `canonical_cap_verified = true` in both JSON & manifest):**
  - 4-week tiered rollups (`40` queries, `9/9` spikes retained): **`0.68 s`**
  - `llama-server` boot + `--slot-save-path` prefix warm: **`22.56 s`**
  - Shuffled `R1 (n=50) + R3 (n=100)` (`150` queries total): **`148.67 s`** (`~0.99 s/query` wall including cache warm)
  - 2-minute thermal/memory soak (`40` queries, `8` snapshots): **`121.54 s`**
  - Total dry-run wall clock: **`302.75 s` (`5.0 min`)**

---

## 2. Expected 8 Dec Wall-Clock Budget

| Step | Workload | Estimated Duration |
|---|---|---:|
| 1. Pre-flight + SHA-256 verification (`ood_v2`, GGUFs, binary) | `sha256sum -c` + thermal check | `0.5 min` |
| 2. Canonical `v2` run (`eval_canonical_pi5.py`): 4w rollups + `R1 (50)` + `R3 (100)` + **sealed `ood_v2` (once)** + **30-min soak** | Adopted flags (`-c 512 ... -ctk q8_0 -ctv q8_0 --slot-save-path`) | `~35 min` |
| 3. Same-session `v1` vs `v2` comparison on `ood_v2` (optional paired `v1` check at identical clock) | `MiniCPM5-1B-fastcall-Q4_0.gguf` (`n = len(ood_v2)`) | `~2 min` |
| 4. Integrated PR #34 copilot backtest + what-if eval + PR #35 encrypted-store overhead (capped) | Capped `2 GiB / 0 swap / 2 cores` | `~3 min` |
| 5. Pull JSONs to laptop, rebuild deck + traceability CSV, run `check_never_claims.py` + fresh-clone test suites | Offline laptop | `~3 min` |
| **Total end-to-end budget** | | **`~44 min`** |

---

## 3. Exact 8 Dec Pi 5 Command Sequence

SSH to Pi 5 (`no sudo`, zero background `llama-server` processes):

```bash
ssh -i ~/.ssh/pi5 -o BatchMode=yes -o IdentitiesOnly=yes hermoine@192.168.29.39
```

### Step 3.1 — Pre-flight checks on Pi 5

```bash
cd ~/vehiclegpt-v2
pgrep -a llama-server && { echo "ABORT: llama-server already running"; exit 1; } || true
vcgencmd measure_temp && vcgencmd measure_clock arm && vcgencmd get_throttled
# Verify sealed ood_v2 hash BEFORE opening it
sha256sum -c bench/ood_r2/ood_v2.sha256
# Confirm shipped v2 model hash (306fed4e52d14714a513a3307d06dad60bd5d8754322708c519b6e37a6ce9bc0)
sha256sum models/MiniCPM5-1B-fastcall-v2-Q4_0.gguf
```

### Step 3.2 — Canonical `v2` Run (4w rollups + R1 `n=50` + R3 `n=100` + sealed `ood_v2` ONCE + 30-min soak)

```bash
BIN=$(readlink -f ~/vehiclegpt-r2perf/llama-server)
MODEL_V2=$(readlink -f ~/vehiclegpt-v2/models/MiniCPM5-1B-fastcall-v2-Q4_0.gguf)
mkdir -p results/pi5/canonical_8dec /tmp/vgpt-8dec-slots

systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
  python3 -u -m bench.eval_canonical_pi5 \
    --binary "$BIN" \
    --model "$MODEL_V2" \
    --db demo/data/vehicle_demo.sqlite \
    --threads 2 \
    --n-r1 50 \
    --n-r3 100 \
    --soak-minutes 30 \
    --ood-v2-path bench/ood_r2/ood_v2.jsonl \
    --ood-v2-sha256 bench/ood_r2/ood_v2.sha256 \
    --slot-save-dir /tmp/vgpt-8dec-slots \
    --out results/pi5/canonical_8dec/canonical_summary.json
```

> **Adopted `llama-server` flags** (automatically applied by `eval_canonical_pi5.py`, verified `537/537` byte-identical across `dev_v2` 300 + `aug_dev_v2` 177 + `robust` 60):
> `-c 512 -ngl 0 -t 2 --jinja -np 1 -lm dio -fa on --poll 100 --cache-reuse 32 -b 64 -ub 64 -ctk q8_0 -ctv q8_0 --slot-save-path /tmp/vgpt-8dec-slots`
> with `VGPT_MODE=model VGPT_FAST_CALL=1 VGPT_CALL_GUARD=off VGPT_CALL_CONSTRAINT=free VGPT_CALL_TOPK=0 VGPT_FAST_EARLY_STOP=1 VGPT_RULES_FIRST=0`.

### Step 3.3 — Same-Session `v1` Baseline on `ood_v2` (Paired Comparison)

Run immediately after Step 3.2 at the same thermal steady-state clock (`1,500 MHz`):

```bash
MODEL_V1=$(readlink -f ~/vehiclegpt-v2/models/MiniCPM5-1B-fastcall-Q4_0.gguf)
systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3 \
  python3 -u bench/eval_fast_call_accuracy.py \
    --binary "$BIN" \
    --model "$MODEL_V1" \
    --items bench/ood_r2/ood_v2.jsonl \
    --threads 2 \
    --unaided \
    --out results/pi5/canonical_8dec/ood_v2_v1_baseline.json
```

### Step 3.4 — Post-Merge Feature Evals (PR #34 Copilot/What-If + PR #35 Resilience + PR #36 Triage/Preferences)

PRs #34, #35, and #36 are merged into `r2/integrate` and wired end-to-end (`bench/eval_merged_smoke_pi5.py`, `results/pi5/phase_b/merged_smoke_capped.json`: `1,247.6 MiB` co-resident cgroup peak `< 2 GiB`). On 8 Dec, re-run `bench/eval_merged_smoke_pi5.py` alongside `canonical_summary.json` inside `systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3` under `results/pi5/canonical_8dec/`.

### Step 3.5 — Pull Artifacts, Rebuild Deck, and Verify on Laptop

```bash
rsync -avz -e "ssh -i ~/.ssh/pi5 -o BatchMode=yes -o IdentitiesOnly=yes" \
  hermoine@192.168.29.39:~/vehiclegpt-v2/results/pi5/canonical_8dec/ \
  results/pi5/canonical_8dec/

/tmp/vgpt-deck-venv/bin/python docs/r2/build_deck.py
libreoffice --headless --convert-to pdf docs/r2/VehicleGPT_TELIPORT_S4_Deck.pptx --outdir docs/r2/
python3 bench/check_never_claims.py docs/r2/ README.md demo/README.md scripts/ bench/a55_phone/
```

---

## 4. Pass / Fail Checklist (8 Dec Gate)

- [ ] **Cap verified everywhere:** Every JSON and companion `*.run-manifest.json` under `results/pi5/canonical_8dec/` has `canonical_cap_verified == true`, `memory_max_bytes == 2147483648`, `memory_swap_max_bytes == 0`, and `memory_peak_mib < 2048.0`.
- [ ] **Thermal & clock honesty:** Every manifest logs `clock_mhz` (`start/min/median/max/end`), `temp_c_max`, and `throttled_flags` (expect `["0x0"]`).
- [ ] **Sealed `ood_v2` integrity:** `ood_v2.sha256_verified == true`, `ood_v2` scored **once** with `v2` (and once with `v1` for paired comparison), zero tuning afterward.
- [ ] **Latency target:** `r1_warm.p95_ms < 2000.0` and `rollups_4w_capped.p95_ms < 50.0` at `1.5 GHz` cap.
- [ ] **30-min soak stability:** `soak.requested_minutes == 30.0`, zero crashes/OOMs, stable latency and RSS across snapshots.
- [ ] **Claim & test hygiene:** `python3 bench/check_never_claims.py` reports **0 violations**; both full unittest suites (`tests` and `demo/tests`) pass on a fresh clone.
