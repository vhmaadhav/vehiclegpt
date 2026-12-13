#!/bin/bash
# Installs CARLA 0.9.15 (official release tarball) and the Python 3.10 client inside the VM.
set -u
step() { echo "=== STEP $1 $(date -u +%H:%M:%S)"; }
step apt
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/content/logs/apt.log 2>&1
apt-get install -y -qq libvulkan1 vulkan-tools xdg-user-dirs libomp5 libsdl2-2.0-0 libjpeg-turbo8 libtiff6 mesa-vulkan-drivers >>/content/logs/apt.log 2>&1 || echo "apt exit $? (see apt.log)"
step vulkan
vulkaninfo --summary 2>&1 | grep -E "deviceName|driverName|apiVersion" | head -5 || true
step carla_url
URL="https://downloads.carlasim.com/Linux/CARLA_0.9.15.tar.gz"
echo "URL=$URL"
step download_extract
mkdir -p /content/carla && cd /content/carla
curl -sL --retry 3 --retry-delay 5 "$URL" | tar -xz -C /content/carla
echo "tar exit ${PIPESTATUS[1]}"
du -sh /content/carla
ls /content/carla | head -20
step user
id carla >/dev/null 2>&1 || useradd -m carla
chown -R carla:carla /content/carla
step uv_py310
pip install -q uv 2>&1 | tail -2
uv python install 3.10 2>&1 | tail -2
uv venv -p 3.10 /content/venv310 2>&1 | tail -2
uv pip install -p /content/venv310/bin/python carla==0.9.15 numpy pyyaml 2>&1 | tail -3
/content/venv310/bin/python -c "import carla; print('carla client ok', carla.__version__)"
step done
