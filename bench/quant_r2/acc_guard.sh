#!/bin/bash
# One accuracy guard run on the Pi for one candidate: held-out v2.2, then Gold-200 pipeline-live.
# usage (detached on the Pi): acc_guard.sh MODEL_PATH NAME
set -u
MODEL=$1; NAME=$2
T=$HOME/vehiclegpt-r2lat
R=$HOME/vehiclegpt-q40/results/accuracy; mkdir -p "$R"
BIN=$HOME/vehiclegpt/llama.cpp/build-ref/bin/llama-server
scope() { systemd-run --user --scope --quiet -p MemoryMax=2G -p MemorySwapMax=0 taskset -c 2,3 "$@"; }
while pgrep -f 'llama-server|llama-bench|llama-cli' >/dev/null; do echo "$(date -Is) other llama process, waiting 120 s" >> "$R/driver.log"; sleep 120; done
echo "START $NAME $(date -Is) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled)" >> "$R/driver.log"
cd "$T" && scope python3 bench/heldout_r2/run_on_pi.py --db "$T/bench/heldout_r2/data/private/heldout_store.sqlite" --model "$MODEL" --binary "$BIN" --threads 2 --out "$R/heldout_$NAME.jsonl" > "$R/heldout_$NAME.stdout" 2>&1
echo "HELDOUT_EXIT $? $(date -Is)" >> "$R/driver.log"
cd "$T" && scope python3 gold/run_factory_eval.py --model "$MODEL" --binary "$BIN" --answer-key "$HOME/vehiclegpt/private_gold/answer_key_v1.jsonl" --threads 2 --qsig --cel --out "$R/gold_$NAME.json" > "$R/gold_$NAME.stdout" 2>&1
echo "GOLD_EXIT $? $(date -Is)" >> "$R/driver.log"
echo ACC_DONE >> "$R/driver.log"
