#!/bin/bash
# usage: run_one.sh LABEL RUN_N [LIMIT]   (LIMIT 0 = full run)
set -u
L=$1; N=$2; LIM=${3:-0}
T=$HOME/r2_profile/$L
if [ "$LIM" = 0 ]; then OUT=$HOME/r2_profile/runs/${L}_r${N}; else OUT=$HOME/r2_profile/runs/smoke_${L}; fi
rm -rf "$OUT"; mkdir -p "$OUT"
M=$HOME/r2_profile/models/MiniCPM5-1B-Q8_0.gguf
DB=$T/demo/data/vehicle_demo.sqlite
evict() { python3 -c 'import os,sys
for p in sys.argv[1:]:
    fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$M" "$DB"; }
export PYTHONDONTWRITEBYTECODE=1
echo "pre: $(vcgencmd measure_temp) | $(vcgencmd get_throttled) | $(vcgencmd measure_clock arm)" > "$OUT/pre.txt"
find "$T" -name __pycache__ -type d -prune -exec rm -rf {} +
evict
(cd "$T" && python3 -X importtime -c "import sys; sys.path[0:0]=['$T','$T/bench']; import demo.pipeline, cyber_physical.product" 2> "$OUT/importtime.txt")
find "$T" -name __pycache__ -type d -prune -exec rm -rf {} +
evict
LAUNCH_T=$(date +%s.%N)
systemd-run --user --scope --quiet --unit=r2prof-${L}-${N}-$$ -p MemoryMax=2G -p MemorySwapMax=0 \
  --setenv=LAUNCH_T=$LAUNCH_T --setenv=PYTHONDONTWRITEBYTECODE=1 \
  taskset -c 2,3 python3 $HOME/r2_profile/driver.py --tree "$T" --label "$L" --out "$OUT" \
  --binary $HOME/r2_profile/llama-server --model "$M" --threads 2 --ctx 2048 --port 8091 --limit "$LIM" \
  > "$OUT/driver.stdout" 2>&1
RC=$?
echo "EXIT $RC" >> "$OUT/driver.stdout"
echo "post: $(vcgencmd measure_temp) | $(vcgencmd get_throttled) | $(vcgencmd measure_clock arm)" > "$OUT/post.txt"
exit $RC
