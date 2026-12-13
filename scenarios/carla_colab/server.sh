#!/bin/bash
# Starts the CARLA server as the non-root user carla, detached.
mkdir -p /content/logs && chmod 777 /content/logs
su carla -s /bin/bash -c "cd /content/carla && exec setsid nohup ./CarlaUE4.sh -RenderOffScreen -quality-level=Low -nosound -carla-rpc-port=2000 > /content/logs/carla_server.log 2>&1 < /dev/null" &
echo "server launched"
