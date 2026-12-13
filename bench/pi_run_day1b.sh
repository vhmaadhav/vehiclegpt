#!/bin/sh
# Pi-side driver for the day-1b request-path run (arms from $ARMS, default C,D; one model per call).
# usage: pi_run_day1b.sh <model-label e.g. MiniCPM5-1B-Q8_0> <out-dir> [limit]
# Gate: stops before the run if temp >= 75 C or throttled != 0x0. The run itself goes through
# rakshak-pi/thermal_run.py (pause 75, kill 80) under a 2 GiB no-swap scope pinned to cores 2,3.
set -u
Q=$1; OUT=$2; LIM=${3:-0}
REPO=$HOME/vehiclegpt/repo
M=$HOME/vehiclegpt/models/$Q.gguf
BIN=$HOME/vehiclegpt/llama.cpp/build-kai/bin/llama-server
TEMP=$(vcgencmd measure_temp | sed 's/[^0-9.]//g')
THR=$(vcgencmd get_throttled | sed 's/.*=//')
CLK=$(vcgencmd measure_clock arm)
echo "pre: temp=${TEMP}C throttled=${THR} ${CLK}"
if awk "BEGIN{exit !($TEMP>=75)}" || [ "$THR" != "0x0" ]; then
  echo "GATE FAILED: not starting (temp ${TEMP} C, throttled ${THR})"; exit 4
fi
mkdir -p "$OUT/logs"
EXTRA=""; [ "$LIM" -gt 0 ] && EXTRA="--limit $LIM"
cd "$REPO" || exit 1
python3 "$HOME/rakshak-pi/thermal_run.py" --name "day1b-$Q" --run-dir "$HOME/vehiclegpt/results/thermal" -- \
  systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 \
  sh -c "taskset -c 2,3 python3 bench/run_eval.py --model $M --binary $BIN --label $Q --config pi5-cpu2 --ngl 0 --threads 2 --ctx 2048 --port 8090 --arms ${ARMS:-C,D} --out $OUT/$Q.jsonl --logdir $OUT/logs $EXTRA; RC=\$?; echo SCOPE_RC=\$RC; echo MEMORY_PEAK_BYTES=\$(cat /sys/fs/cgroup\$(cut -d: -f3 /proc/self/cgroup)/memory.peak); exit \$RC"
RC=$?
echo "post: temp=$(vcgencmd measure_temp | sed 's/[^0-9.]//g')C throttled=$(vcgencmd get_throttled | sed 's/.*=//') $(vcgencmd measure_clock arm)"
echo "driver_rc=$RC"
exit $RC
