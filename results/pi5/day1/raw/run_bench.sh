#!/bin/sh
# usage: run_bench.sh <build-dir> <quant>
B=$1; Q=$2
R=$HOME/vehiclegpt/results
M=$HOME/vehiclegpt/models/MiniCPM5-1B-$Q.gguf
LOG=$R/${B}_${Q}.stderr.log
echo "pre: $(vcgencmd measure_temp) | $(vcgencmd get_throttled) | $(vcgencmd measure_clock arm)" > $LOG
systemd-run --user --scope -p MemoryMax=2G -p MemorySwapMax=0 sh -c "taskset -c 2,3 $HOME/vehiclegpt/llama.cpp/$B/bin/llama-bench -m $M -t 2 -p 45 -n 47 -pg 45,47 -r 5 -o json > $R/${B}_${Q}.json 2>> $LOG; echo SCOPE_RC \$?; echo PEAK \$(cat /sys/fs/cgroup\$(cut -d: -f3 /proc/self/cgroup)/memory.peak); cat /sys/fs/cgroup\$(cut -d: -f3 /proc/self/cgroup)/memory.events" >> $LOG 2>&1
echo "post: $(vcgencmd measure_temp) | $(vcgencmd get_throttled) | $(vcgencmd measure_clock arm)" >> $LOG
