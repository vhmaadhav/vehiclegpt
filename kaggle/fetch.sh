#!/usr/bin/env bash
# Usage: kaggle/fetch.sh JOB   (ONE download of the finished kernel's out/; run once after the notice)
# Writes results/agent_r2/kaggle/JOB/ (summary JSON, per-question JSONL, job_status.json, job.log).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
JOB="${1:?usage: fetch.sh JOB}"
KERNEL="maadhavvh/vgpt-$JOB"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/vgpt-fetch.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
if ! kaggle kernels output "$KERNEL" -p "$TMP" -q --file-pattern '(^|/)out/'; then
  echo "fetch: $KERNEL has no outputs yet (not finished, or no such kernel); nothing fetched" >&2
  exit 1
fi
DEST="$ROOT/results/agent_r2/kaggle/$JOB"
mkdir -p "$DEST"
OUTDIR="$(find "$TMP" -name job_status.json -printf '%h\n' | head -1)"
[ -n "$OUTDIR" ] || { echo "fetch: no job_status.json; the kernel failed before writing its status" >&2; exit 1; }
cp -r "$OUTDIR/." "$DEST/"
echo "fetch: outputs in $DEST"
cat "$DEST/job_status.json"
tail -n 40 "$DEST/job.log" 2>/dev/null || true
