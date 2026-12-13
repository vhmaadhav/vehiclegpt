#!/bin/bash
# Brief 5 live demo: rebuild the demo vehicle through the protocol path, start the server, ask the
# eight questions through /api/ask, judge each against the oracle, and write results/brief5/run_<ts>.json.
#
#   demo/run_brief5.sh               laptop: rules-only unless BRIEF5_LLAMA and BRIEF5_MODEL are set
#   demo/run_brief5.sh --dry         a fake llama-server (demo/brief5/fake_llama.py), for plumbing checks
#   demo/run_brief5.sh --pi          on the Pi: cores 2 and 3, 2 GiB cgroup, no network (unshare -rn),
#                                    real llama-server (BRIEF5_LLAMA, BRIEF5_MODEL), temperature gate
#
# Environment: BRIEF5_LLAMA (llama-server binary), BRIEF5_MODEL (gguf), BRIEF5_PORT (server, default 8770),
# BRIEF5_LLAMA_PORT (default 8081), BRIEF5_TEMP_PAUSE (degC, default 78).
set -u
MODE=laptop
for arg in "$@"; do
  case "$arg" in
    --dry) MODE=dry ;;
    --pi) MODE=pi ;;
    --inner) MODE=inner ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT" || exit 1
PORT="${BRIEF5_PORT:-8770}"
LLAMA_PORT="${BRIEF5_LLAMA_PORT:-8081}"
DB="$ROOT/demo/data/brief5_demo.sqlite"
TS="$(date -u +%Y%m%dT%H%M%SZ)"
OUT_DIR="$ROOT/results/brief5"
export PYTHONDONTWRITEBYTECODE=1

if [ "$MODE" = pi ]; then
  # Re-exec under the Pi's resource scope: 2 GiB memory cap, no swap, cores 2 and 3, no network.
  exec systemd-run --user --scope --quiet -p MemoryMax=2G -p MemorySwapMax=0 \
    taskset -c 2,3 unshare -rn sh -c 'ip link set lo up && exec "$0" --inner "$@"' "$0" \
    "$@" --inner
fi

log() { echo "[brief5 $(date -u +%H:%M:%S)] $*"; }
temp_gate() {
  # Pause while the SoC is at or above the pause temperature (vcgencmd only exists on the Pi).
  command -v vcgencmd >/dev/null 2>&1 || return 0
  local limit="${BRIEF5_TEMP_PAUSE:-78}" t
  while :; do
    t=$(vcgencmd measure_temp 2>/dev/null | grep -o '[0-9.]*' | head -1)
    [ -z "$t" ] && return 0
    if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) >= float(sys.argv[2]) else 1)" "$t" "$limit"; then
      log "paused: $t C at or above $limit C"; sleep 30
    else
      return 0
    fi
  done
}

# 1. reset and replay the store (also regenerates the timeline and oracle)
log "rebuilding the store through the protocol path"
python3 -m demo.brief5.replay --db "$DB" --equality "$OUT_DIR/equality.json" > "$OUT_DIR/replay_$TS.log" 2>&1 || {
  cat "$OUT_DIR/replay_$TS.log"; exit 1; }
log "replay ok ($(python3 -c "import json;d=json.load(open('$OUT_DIR/equality.json'));print(d['tables']['samples'])" 2>/dev/null) sample rows)"

# 2. optional model server
LLM_URL=""
LLAMA_PID=""; FAKE_PID=""
cleanup() {
  [ -n "$LLAMA_PID" ] && kill "$LLAMA_PID" 2>/dev/null
  [ -n "$FAKE_PID" ] && kill "$FAKE_PID" 2>/dev/null
  [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null
}
trap cleanup EXIT

if [ "$MODE" = dry ]; then
  python3 -m demo.brief5.fake_llama --port "$LLAMA_PORT" >/dev/null 2>&1 &
  FAKE_PID=$!
  LLM_URL="http://127.0.0.1:$LLAMA_PORT"
elif [ "$MODE" = pi ] || [ "$MODE" = inner ]; then
  if [ -n "${BRIEF5_LLAMA:-}" ] && [ -n "${BRIEF5_MODEL:-}" ]; then
    # another agent's llama-server on the Pi: wait for it to finish, one blocking wait
    if pgrep -x llama-server >/dev/null 2>&1; then
      log "another llama-server is running; waiting (sleep 120 loop)"
      while pgrep -x llama-server >/dev/null 2>&1; do sleep 120; done
    fi
    temp_gate
    mkdir -p "$OUT_DIR/slots"
    "$BRIEF5_LLAMA" -m "$BRIEF5_MODEL" --host 127.0.0.1 --port "$LLAMA_PORT" \
      -c 512 -ngl 0 -t 2 --jinja -np 1 -lm dio -fa on --poll 100 --cache-reuse 32 \
      -b 64 -ub 64 -ctk q8_0 -ctv q8_0 --slot-save-path "$OUT_DIR/slots" \
      > "$OUT_DIR/llama_$TS.log" 2>&1 &
    LLAMA_PID=$!
    LLM_URL="http://127.0.0.1:$LLAMA_PORT"
    for _ in $(seq 1 120); do
      curl -sf "$LLM_URL/health" >/dev/null 2>&1 && break
      sleep 1
    done
  else
    log "BRIEF5_LLAMA or BRIEF5_MODEL not set: rules-only route"
  fi
elif [ -n "${BRIEF5_LLAMA:-}" ] && [ -n "${BRIEF5_MODEL:-}" ]; then
  mkdir -p "$OUT_DIR/slots"
  "$BRIEF5_LLAMA" -m "$BRIEF5_MODEL" --host 127.0.0.1 --port "$LLAMA_PORT" \
    -c 512 -ngl 0 -t 2 --jinja -np 1 -lm dio -fa on --poll 100 --cache-reuse 32 \
    -b 64 -ub 64 -ctk q8_0 -ctv q8_0 --slot-save-path "$OUT_DIR/slots" \
    > "$OUT_DIR/llama_$TS.log" 2>&1 &
  LLAMA_PID=$!
  LLM_URL="http://127.0.0.1:$LLAMA_PORT"
  for _ in $(seq 1 120); do curl -sf "$LLM_URL/health" >/dev/null 2>&1 && break; sleep 1; done
fi

# 3. server
if [ -n "$LLM_URL" ]; then LLM_ARGS=(--llm "$LLM_URL"); else LLM_ARGS=(--no-llm); fi
python3 -m demo.server --db "$DB" "${LLM_ARGS[@]}" --no-voice --no-live --port "$PORT" \
  > "$OUT_DIR/server_$TS.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 60); do curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/api/health" >/dev/null 2>&1 || { log "server did not start"; cat "$OUT_DIR/server_$TS.log"; exit 1; }

# 4. ask, judge, write
LABEL="mode=$MODE host=$(hostname) llm=${LLM_URL:-none}"
PRE="$(vcgencmd measure_temp 2>/dev/null)|$(vcgencmd measure_clock arm 2>/dev/null)|$(vcgencmd get_throttled 2>/dev/null)"
python3 -m demo.brief5.run --base "http://127.0.0.1:$PORT" --out "$OUT_DIR/run_$TS.json" --label "$LABEL" || exit 1
POST="$(vcgencmd measure_temp 2>/dev/null)|$(vcgencmd measure_clock arm 2>/dev/null)|$(vcgencmd get_throttled 2>/dev/null)"
echo "thermal before: $PRE" >> "$OUT_DIR/run_$TS.thermal.txt"
echo "thermal after:  $POST" >> "$OUT_DIR/run_$TS.thermal.txt"
log "done: $OUT_DIR/run_$TS.json"
