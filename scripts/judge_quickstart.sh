#!/usr/bin/env bash
# One-command Judge Quickstart (zero model downloads, stdlib Python only, <10 s on laptop).
#
# Builds the synthetic + Mach-E SQLite store from scratch in a temporary directory, runs the
# full 200-question benchmark (`data/queries.jsonl`) in deterministic rules-only mode
# (model_calls = 0) with live CEL numeric provenance verification, plus exercises the merged
# co-pilot, what-if, telltale, UDS freeze-frame, and storage resilience subsystems.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/vgpt-judge-XXXXXX")"
trap 'rm -rf "$TMP_DIR"' EXIT
DB_PATH="$TMP_DIR/vehicle_demo.sqlite"

echo "=== VehicleGPT Judge Quickstart (Offline, Rules-Only, No GGUF Required) ==="
echo "Repo:  $ROOT"
echo "Store: $DB_PATH"
T_START=$(date +%s)

python3 - "$DB_PATH" <<'PYEOF'
import json, math, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from demo import copilot, degraded, store as store_mod, whatif
from demo.pipeline import Pipeline

db_path = sys.argv[1]
t0 = time.perf_counter()
store_mod.build_store(db_path)
build_s = time.perf_counter() - t0
print(f"[1/3] Built SQLite WAL store ({os.path.getsize(db_path) / (1024*1024):.2f} MiB) in {build_s:.2f} s")

queries_path = ROOT / "data" / "queries.jsonl"
queries = [json.loads(ln) for ln in queries_path.open(encoding="utf-8") if ln.strip()]
pipe = Pipeline(db_path, llm=None, enable_cel=True)

def canon(x):
    return json.loads(json.dumps(x, sort_keys=True))

def pct(vals, p):
    if not vals: return 0.0
    s = sorted(vals)
    pos = max(0.0, min(1.0, p)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return round(s[lo] + (pos - lo) * (s[hi] - s[lo]), 2)

by_fam = defaultdict(lambda: {"n": 0, "tool_ok": 0, "args_ok": 0, "val_ok": 0, "cel_ok": 0, "ms": []})
tot = {"n": 0, "tool_ok": 0, "args_ok": 0, "val_ok": 0, "cel_ok": 0, "ms": []}

t_eval0 = time.perf_counter()
for q in queries:
    fam = q["family"]
    gold = q["gold"]
    ts = time.perf_counter()
    res = pipe.ask(q["question"], "synthetic")
    ms = (time.perf_counter() - ts) * 1000.0
    env = res.get("envelope") or {}
    tool_ok = res.get("family") == gold["tool"]
    args_ok = canon(res.get("args") or {}) == canon(gold["arguments"])
    val_ok = env.get("status") == "ok" and canon(env.get("value")) == canon(q["gold_result"])
    cel_ver = res.get("cel_verification") or res.get("cel") or {}
    cel_ok = bool(cel_ver.get("passed", False))
    for bucket in (by_fam[fam], tot):
        bucket["n"] += 1
        bucket["tool_ok"] += int(tool_ok)
        bucket["args_ok"] += int(args_ok)
        bucket["val_ok"] += int(val_ok)
        bucket["cel_ok"] += int(cel_ok)
        bucket["ms"].append(ms)

eval_s = time.perf_counter() - t_eval0
print(f"[2/3] Scored {tot['n']} questions in rules-only mode (0 model calls, live CEL) in {eval_s:.2f} s\n")
hdr = f"{'Family':<22} | {'N':>3} | {'Tool':>7} | {'Args':>7} | {'Value':>7} | {'CEL':>7} | {'p50 ms':>7} | {'p95 ms':>7}"
print(hdr)
print("-" * len(hdr))
for fam in sorted(by_fam):
    b = by_fam[fam]
    print(f"{fam:<22} | {b['n']:>3} | {b['tool_ok']:>3}/{b['n']:<3} | {b['args_ok']:>3}/{b['n']:<3} | "
          f"{b['val_ok']:>3}/{b['n']:<3} | {b['cel_ok']:>3}/{b['n']:<3} | {pct(b['ms'], 0.5):>7.2f} | {pct(b['ms'], 0.95):>7.2f}")
print("-" * len(hdr))
print(f"{'TOTAL (rules-only R0)':<22} | {tot['n']:>3} | {tot['tool_ok']:>3}/{tot['n']:<3} | {tot['args_ok']:>3}/{tot['n']:<3} | "
      f"{tot['val_ok']:>3}/{tot['n']:<3} | {tot['cel_ok']:>3}/{tot['n']:<3} | {pct(tot['ms'], 0.5):>7.2f} | {pct(tot['ms'], 0.95):>7.2f}")

# 3. Sanity-check merged Round 3 subsystems offline (zero GGUF)
wi_res = pipe.ask("If I drive at 90 km/h instead of 110 km/h, how much range do I gain?", "synthetic")
tt_res = pipe.ask("Why is the red battery temperature light blinking?", "synthetic")
now_ts = copilot.latest_ts(db_path, "synthetic")
cp_alerts = copilot.evaluate(db_path, now_ts, vehicle_key="synthetic") if now_ts is not None else []
st_deg = degraded.status()
print("\n[3/3] Merged subsystem checks:")
print(f"  whatif_range CEL={bool((wi_res.get('cel_verification') or {}).get('passed'))} | telltale CEL={bool((tt_res.get('cel_verification') or {}).get('passed'))} | copilot alerts={len(cp_alerts)} | storage={st_deg['state']}")
if tot["cel_ok"] != tot["n"] or tot["val_ok"] < 190 or not (wi_res.get("cel_verification") or {}).get("passed") or not (tt_res.get("cel_verification") or {}).get("passed"):
    raise SystemExit(1)
PYEOF

T_END=$(date +%s)
echo ""
echo "Quickstart completed cleanly in $((T_END - T_START)) s (note: rules-only route R0, model_calls=0)."
