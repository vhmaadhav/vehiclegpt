#!/usr/bin/env bash
# Usage: [VGPT_GGUF=<file>.gguf] kaggle/run_job.sh JOB
#        JOB = agent-eval-guard-on | agent-eval-guard-off   (kaggle/jobs.py)
#        VGPT_GGUF = the GGUF file name in the private model dataset maadhavvh/vgpt-models
#        (default MiniCPM5-1B-Q8_0.gguf). This is the only knob for a new model.
#
# 1. Stages the allow-listed code bundle (build_bundle.py: no held-out data, keys or notify file).
# 2. Creates or versions the PRIVATE dataset maadhavvh/vgpt-src (asks Kaggle first; the CLI can exit 0
#    on errors, so its output is checked too).
# 3. Renders kernel/run.py with the job's steps and pushes the PRIVATE kernel maadhavvh/vgpt-JOB.
# It then EXITS. No polling: the kernel sends one completion notice; block once with the printed
# wait_event command, then fetch once with kaggle/fetch.sh JOB.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
JOB="${1:?usage: run_job.sh agent-eval-guard-on|agent-eval-guard-off|agent-eval-k0-off|agent-eval-k3-off}"
GGUF="${VGPT_GGUF:-MiniCPM5-1B-Q8_0.gguf}"
# VGPT_TAG names a run of the same job on another model (e.g. VGPT_TAG=ft), so kernels and records do not clash.
KEY="$JOB${VGPT_TAG:+-$VGPT_TAG}"
DATASET="maadhavvh/vgpt-src"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/vgpt-kaggle.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

cd "$ROOT"
python3 "$HERE/build_bundle.py" --out "$STAGE/bundle"
SHA="$(sed -n 's/^sha=//p' "$STAGE/bundle/COMMIT")"
# LABEL = the first 7 hex digits of the bundle's content hash. It keys the completion notice, so a run
# of older code (same git SHA, different files) can never satisfy this launch's wait.
LABEL="$(sha256sum "$STAGE/bundle/src.tar.gz" | cut -c1-7)"
# The tarball is renamed: Kaggle unpacks uploaded .tar.gz files, which hid it from the kernel.
mv "$STAGE/bundle/src.tar.gz" "$STAGE/bundle/payload.bin"
cat > "$STAGE/bundle/dataset-metadata.json" <<JSON
{"id": "$DATASET", "title": "vgpt-src", "licenses": [{"name": "other"}]}
JSON
if kaggle datasets status "$DATASET" >/dev/null 2>&1; then
  OUT="$(kaggle datasets version -p "$STAGE/bundle" -m "sha:${SHA:0:12}" --dir-mode tar 2>&1)" || true
else
  OUT="$(kaggle datasets create -p "$STAGE/bundle" --dir-mode tar 2>&1)" || true
fi
if grep -qi 'error' <<<"$OUT"; then echo "run_job: code dataset upload FAILED" >&2; echo "$OUT" >&2; exit 1; fi
echo "run_job: dataset version: $(grep -o 'Dataset version[^.]*' <<<"$OUT" | head -1)"
echo "run_job: $DATASET holds sha ${SHA:0:7} (Kaggle processes it asynchronously)"

KDIR="$STAGE/kernel"
python3 "$HERE/render_kernel.py" --job "$JOB" --key "$KEY" --sha "$SHA" --label "$LABEL" --out "$KDIR" --gguf "$GGUF"
kaggle kernels push -p "$KDIR" -t "${DTG_TIMEOUT_S:-21600}" 2>&1 | tee "$STAGE/push.log"
if grep -qi 'error' "$STAGE/push.log"; then echo "run_job: kernel push FAILED" >&2; exit 1; fi
STATE="$HERE/state"; mkdir -p "$STATE"
printf 'sha=%s\nlabel=%s\nlaunch_unix=%s\ngguf=%s\n' "$SHA" "$LABEL" "$(date +%s)" "$GGUF" > "$STATE/$KEY.launch"
echo "run_job: pushed maadhavvh/vgpt-$KEY (sha ${SHA:0:7}, gguf $GGUF). Not waiting."
echo "run_job: block once when the completion notice arrives: kaggle/wait.sh $KEY"
echo "run_job: then fetch once: kaggle/fetch.sh $KEY"
