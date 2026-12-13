#!/bin/bash
# llama-bench on the Pi for the quant candidates. Waits for any other llama process and cools below 60 C.
# usage (detached on the Pi): run_bench.sh OUTDIR
set -u
OUT=$1; mkdir -p "$OUT"
BIN=$HOME/vehiclegpt/llama.cpp/build-ref/bin/llama-bench
M=$HOME/vehiclegpt/models
Q=$HOME/vehiclegpt-q40/models
LOG=$OUT/bench.log
state() { echo "$(date -Is) temp=$(vcgencmd measure_temp) clock=$(vcgencmd measure_clock arm) throttled=$(vcgencmd get_throttled)"; }
wait_idle() {
  while pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null || pgrep -f 'llama-server|llama-cli' >/dev/null; do
    echo "$(date -Is) other llama process running, waiting 120 s" >> "$LOG"; sleep 120
  done
}
cool() {
  local t; t=$(vcgencmd measure_temp | sed "s/temp=//; s/'C//" | cut -d. -f1)
  while [ "$t" -ge 78 ]; do echo "$(date -Is) THERMAL PAUSE at ${t} C" >> "$LOG"; sleep 60; t=$(vcgencmd measure_temp | sed "s/temp=//; s/'C//" | cut -d. -f1); done
}
for spec in "Q4_K_M:$M/MiniCPM5-1B-Q4_K_M.gguf" "Q8_0:$M/MiniCPM5-1B-Q8_0.gguf" "Q4_0:$Q/q4_0.gguf" "Q4_0_imat:$Q/q4_0_imat.gguf" "IQ4_NL:$Q/iq4_nl.gguf"; do
  name=${spec%%:*}; path=${spec#*:}
  wait_idle; cool
  echo "== $name $(state)" >> "$LOG"
  LD_LIBRARY_PATH=$(dirname "$BIN") taskset -c 2,3 "$BIN" -m "$path" -t 2 -p 64,128,512 -n 16 -r 5 -o md > "$OUT/$name.md" 2>> "$LOG"
  echo "EXIT $? $name $(state)" >> "$LOG"
done
echo BENCH_DONE >> "$LOG"
