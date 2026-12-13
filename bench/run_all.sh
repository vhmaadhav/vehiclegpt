#!/usr/bin/env bash
# Full evaluation: every candidate model, GPU quality run (200 queries, arms A,B,C,R)
# and a 2-thread CPU latency proxy (first 50 queries, arms A,B,C). Run on predator.
# Progress and failures are appended to results/logs/run_all.log.
set -u
cd "$(dirname "$0")/.."
LOG=results/logs/run_all.log
echo "start $(date -Iseconds)" >> "$LOG"

# Cooling: raise fan speed to maximum for the run (Acer predator_sense: "cpu,gpu" percent;
# 0,0 = automatic). Restored to automatic on exit. Skipped quietly if the node is not writable.
FAN=/sys/devices/platform/acer-wmi/predator_sense/fan_speed
restore_fans() { [[ -w "$FAN" ]] && echo "0,0" > "$FAN" 2>/dev/null; echo "fans restored to auto $(date -Iseconds)" >> "$LOG"; }
if [[ -w "$FAN" ]]; then echo "100,100" > "$FAN" && echo "fans max $(date -Iseconds)" >> "$LOG"; fi
trap restore_fans EXIT

# stem  binary-folder   (upstream = llama.cpp b11819; prism = PrismML fork b10787)
MODELS=(
  "MiniCPM5-1B-Q4_K_M upstream"
  "MiniCPM5-1B-Q8_0 upstream"
  "MiniCPM5-2B-Q4_K_M upstream"
  "Bonsai-1.7B-Q1_0 prism"
  "Ternary-Bonsai-2-2B-PQ2_0 prism"
  "Ternary-Bonsai-2-2B-Q2_0 upstream"
  "Ternary-Bonsai-2-4B-PQ2_0 prism"
)

# Thermal guard: the test box is a laptop. Wait until the CPU package is below THERM_MAX C
# before starting each job, so the machine does not sit at its throttling limit.
THERM_MAX="${THERM_MAX:-78}"
cool_down() {
  while true; do
    t=$(sensors 2>/dev/null | awk '/Package id 0/ {gsub(/[+°C]/,"",$4); print int($4); exit}')
    t=${t:-0}
    if [[ "$t" -lt "$THERM_MAX" ]]; then return 0; fi
    echo "cooling: package ${t}C >= ${THERM_MAX}C, waiting $(date -Iseconds)" >> "$LOG"
    sleep 60
  done
}

port=8100
for entry in "${MODELS[@]}"; do
  read -r stem bin <<< "$entry"
  binary="bin/$bin/llama-server"
  # Skip a model only if both passes already finished with a summary (safe to re-run).
  if grep -q _summary "results/raw/${stem}__gpu.jsonl" 2>/dev/null && \
     grep -q _summary "results/raw/${stem}__cpu2.jsonl" 2>/dev/null; then
    echo "skip done $stem" >> "$LOG"; port=$((port + 2)); continue
  fi

  cool_down
  nice -n 15 python3 bench/run_eval.py --model "models/$stem.gguf" --binary "$binary" \
    --label "$stem" --config gpu --ngl 99 --threads 8 --arms A,B,C,R --port "$port" \
    --out "results/raw/${stem}__gpu.jsonl" \
    > "results/logs/${stem}__gpu.stdout" 2> "results/logs/${stem}__gpu.stderr" \
    && echo "ok gpu $stem $(date -Iseconds)" >> "$LOG" \
    || echo "FAILED gpu $stem $(date -Iseconds)" >> "$LOG"
  port=$((port + 1))

  cool_down
  nice -n 15 python3 bench/run_eval.py --model "models/$stem.gguf" --binary "$binary" \
    --label "$stem" --config cpu2 --ngl 0 --threads 2 --arms A,B,C --limit 50 --port "$port" \
    --out "results/raw/${stem}__cpu2.jsonl" \
    > "results/logs/${stem}__cpu2.stdout" 2> "results/logs/${stem}__cpu2.stderr" \
    && echo "ok cpu2 $stem $(date -Iseconds)" >> "$LOG" \
    || echo "FAILED cpu2 $stem $(date -Iseconds)" >> "$LOG"
  port=$((port + 1))
done
echo "DONE $(date -Iseconds)" >> "$LOG"
