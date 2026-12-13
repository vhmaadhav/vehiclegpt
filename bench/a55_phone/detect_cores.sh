#!/usr/bin/env bash
# Detect ARM Cortex-A55 cores on an Android / Linux ARM64 device via /proc/cpuinfo
# (CPU part 0xd05 = ARM Cortex-A55) or /sys/devices/system/cpu/cpu*/cpu_capacity fallback.
#
# Usage:
#   bash bench/a55_phone/detect_cores.sh           # human-readable + machine export lines
#   bash bench/a55_phone/detect_cores.sh --pair    # prints exactly two comma-separated core IDs (e.g. 0,1)
set -euo pipefail

PAIR_ONLY=0
if [[ "${1:-}" == "--pair" ]]; then
  PAIR_ONLY=1
fi

python3 - "$PAIR_ONLY" <<'PYEOF'
import glob, os, re, sys

pair_only = int(sys.argv[1]) == 1

a55_cores = []
all_parts = {}
cur_proc = None
try:
    with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m_p = re.match(r"^processor\s*:\s*(\d+)", line)
            if m_p:
                cur_proc = int(m_p.group(1))
                continue
            m_part = re.match(r"^CPU part\s*:\s*(0x[0-9a-fA-F]+)", line)
            if m_part and cur_proc is not None:
                part = m_part.group(1).lower()
                all_parts[cur_proc] = part
                if part == "0xd05":
                    a55_cores.append(cur_proc)
except OSError:
    pass

method = "cpuinfo_part_0xd05"
capacities = {}
for path in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpu_capacity")):
    m = re.search(r"cpu(\d+)", path)
    if not m:
        continue
    cid = int(m.group(1))
    try:
        capacities[cid] = int(open(path, encoding="utf-8").read().strip())
    except OSError:
        pass

if len(a55_cores) < 2 and capacities:
    min_cap = min(capacities.values())
    little_cores = sorted(cid for cid, cap in capacities.items() if cap == min_cap)
    if len(little_cores) >= 2:
        a55_cores = little_cores
        method = f"cpu_capacity_min_{min_cap}_fallback"

if len(a55_cores) < 2:
    # Last resort: check scaling_max_freq for lowest-frequency cluster
    freqs = {}
    for path in sorted(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/cpuinfo_max_freq")):
        m = re.search(r"cpu(\d+)", path)
        if not m:
            continue
        cid = int(m.group(1))
        try:
            freqs[cid] = int(open(path, encoding="utf-8").read().strip())
        except OSError:
            pass
    if freqs:
        min_f = min(freqs.values())
        a55_cores = sorted(cid for cid, f in freqs.items() if f == min_f)
        method = f"cpufreq_min_{min_f}_fallback"

a55_cores = sorted(set(a55_cores))
if len(a55_cores) < 2:
    sys.stderr.write(f"ERROR: fewer than 2 Cortex-A55 / LITTLE cores detected (found={a55_cores}, parts={all_parts})\n")
    sys.exit(2)

pair = f"{a55_cores[0]},{a55_cores[1]}"
if pair_only:
    print(pair)
else:
    print(f"DETECTION_METHOD={method}")
    print(f"ALL_A55_CORES={','.join(str(c) for c in a55_cores)}")
    print(f"A55_PAIR={pair}")
    print(f"CPU_PARTS={all_parts}")
    if capacities:
        print(f"CPU_CAPACITIES={capacities}")
PYEOF
