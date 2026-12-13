#!/bin/bash
# Freeform (30 q) product latency for Q4_K_M baseline and quant candidates, one at a time.
# usage (detached on the Pi): run_latency_ff.sh
set -u
W=$HOME/vehiclegpt-q40
OUT=$W/results/latency_ff; mkdir -p "$OUT"
LOG=$OUT/driver.log
Q=$W/models
M=$HOME/vehiclegpt/models
wait_idle() {
  while pgrep -f 'llama-server|llama-bench|llama-cli' >/dev/null; do echo "$(date -Is) other llama process, waiting 120 s" >> "$LOG"; sleep 120; done
}
for spec in "Q4_K_M:$M/MiniCPM5-1B-Q4_K_M.gguf" "Q4_0_imat:$Q/q4_0_imat.gguf" "Q4_0:$Q/q4_0.gguf"; do
  name=${spec%%:*}; path=${spec#*:}
  wait_idle
  echo "== $name $(date -Is) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled)" >> "$LOG"
  "$HOME/r2lat_run.sh" "$OUT/$name" "$HOME/vehiclegpt-r2lat" --model "$path" --queries "$W/freeform30.jsonl" --warmup 1 --label "$name"
  echo "EXIT $name $(date -Is) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled)" >> "$LOG"
done
echo LATENCY_DONE >> "$LOG"
