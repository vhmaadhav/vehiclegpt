#!/usr/bin/env bash
# Capped v1/v2 fast_call evaluation on the Pi 5 (Step 2, MODEL_SHIP_DECISION_v2.md §4/§7).
#
# Every run executes inside a user-scope cgroup: MemoryMax=2G, MemorySwapMax=0,
# AllowedCPUs=2-3 (the run manifest records the cgroup and refuses canonical status
# otherwise). Governor and ARM clock are logged before/after each run (no root steps).
# Unaided only (VGPT_CALL_GUARD=off, VGPT_CALL_CONSTRAINT=free, VGPT_CALL_TOPK=0),
# grammar ON, fast_call — the frozen ship policy of MODEL_SHIP_DECISION.md/.v2.
#
# Usage (from the repo root, on the Pi):
#   bash bench/pi5_v2_eval.sh <llama-server-bin> <model.gguf> <tag> <out-dir> \
#       <dev-items.jsonl> <aug-dev-items.jsonl> <ood-items.jsonl>
# Example:
#   bash bench/pi5_v2_eval.sh ~/vehiclegpt-r2perf/llama-server \
#       ~/models/MiniCPM5-1B-fastcall-Q4_0.gguf v1 results/pi5/v2_eval \
#       /data/dev_items_v1.jsonl /data/aug_dev_items.jsonl bench/ood_r2/ood_v1.jsonl
set -euo pipefail

BIN=$1; MODEL=$2; TAG=$3; OUT=$4; DEV=$5; AUGDEV=$6; OOD=$7
# absolute paths: the eval harness stores dataset paths relative to the repo root
BIN=$(readlink -f "$BIN"); MODEL=$(readlink -f "$MODEL")
OUT=$(readlink -f "$OUT"); DEV=$(readlink -f "$DEV"); AUGDEV=$(readlink -f "$AUGDEV"); OOD=$(readlink -f "$OOD")
SCOPE=(systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 -p AllowedCPUs=2-3)
mkdir -p "$OUT"

snap() {  # governor, clocks, temp, throttle — logged to the run dir, outside the cap read
  { date -u +"%Y-%m-%dT%H:%M:%SZ"
    cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
    for c in 2 3; do cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq 2>/dev/null; done
    vcgencmd measure_temp 2>/dev/null; vcgencmd get_throttled 2>/dev/null; } >> "$OUT/${TAG}_env.log"
}

run_eval() {  # name, items-arg...
  local name=$1; shift
  snap
  "${SCOPE[@]}" python3 -m bench.eval_fast_call_accuracy \
    --binary "$BIN" --model "$MODEL" --unaided-only \
    --out "$OUT/${name}_${TAG}.json" "$@"
  snap
}

echo "[$TAG] dev";     run_eval dev     --items "$DEV"
echo "[$TAG] aug_dev"; run_eval aug_dev --items "$AUGDEV"
echo "[$TAG] robust";  run_eval robust
echo "[$TAG] ood_v1";  run_eval ood_v1  --items "$OOD"
echo "[$TAG] DONE"; ls -la "$OUT"
