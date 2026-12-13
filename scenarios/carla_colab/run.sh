#!/bin/bash
# Starts CARLA, records the scenarios, converts each timeline for ingest. Detached; logs in /content/logs.
set -u
mkdir -p /content/out /content/logs
step() { echo "=== STEP $1 $(date -u +%H:%M:%S)"; }
step server
bash /content/server.sh
for i in $(seq 1 36); do
  if (exec 3<>/dev/tcp/127.0.0.1/2000) 2>/dev/null; then echo "port 2000 open after $((i*5)) s"; break; fi
  sleep 5
done
sleep 20
step maps
/content/venv310/bin/python -c "import carla; c=carla.Client('127.0.0.1',2000); c.set_timeout(120); print(c.get_server_version(), c.get_available_maps())" 2>&1 | tail -3
cd /content/vsl
for sc in lane_departure hard_brake mixed_drive; do
  step record_$sc
  if [ "$sc" = mixed_drive ]; then SEC="--seconds 600"; else SEC=""; fi
  /content/venv310/bin/python -m scenarios.carla_bridge --host 127.0.0.1 --port 2000 --scenario $sc --out /content/out/carla_$sc.jsonl $SEC > /content/logs/rec_$sc.log 2>&1
  echo "record exit $?"; tail -n 5 /content/logs/rec_$sc.log
  if [ -f /content/out/carla_$sc.jsonl ]; then
    /content/venv310/bin/python -m scenarios.to_ingest --timeline /content/out/carla_$sc.jsonl --out /content/out/carla_$sc.ingest.jsonl > /content/logs/ingest_$sc.log 2>&1
    echo "to_ingest exit $?"; tail -n 3 /content/logs/ingest_$sc.log
  fi
done
step done
