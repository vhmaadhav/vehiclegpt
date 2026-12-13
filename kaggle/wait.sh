#!/usr/bin/env bash
# Usage: kaggle/wait.sh JOB   (one blocking wait; no polling, no retries)
# Blocks on the job's own completion notice (job name + SHA of the launch record). Writes kaggle/state/JOB.event.json.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JOB="${1:?usage: wait.sh JOB}"
LAUNCH="$HERE/state/$JOB.launch"
[ -f "$LAUNCH" ] || { echo "wait: no launch record for $JOB; run kaggle/run_job.sh $JOB first" >&2; exit 2; }
SHA="$(sed -n 's/^label=//p' "$LAUNCH" | cut -c1-7)"
[ -n "$SHA" ] || SHA="$(sed -n 's/^sha=//p' "$LAUNCH" | cut -c1-7)"
SINCE="$(sed -n 's/^launch_unix=//p' "$LAUNCH")"
exec python3 "$HERE/wait_job.py" "$JOB" "$SHA" "$SINCE" "$HERE/state/$JOB.event.json"
