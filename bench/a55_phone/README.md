# Real Cortex-A55 Benchmark Kit (Android Phone via Termux)

Closes the Cortex-A5x hardware constraint asterisk with real on-device ARM Cortex-A55 silicon measurements (never QEMU).

## Hardware & Provenance Rules
- Runs on Maadhav's Android phone pinned strictly to **2 Cortex-A55 efficiency cores** (detected via `/proc/cpuinfo` CPU part `0xd05` or `cpu_capacity`).
- Uses the **exact same pinned `llama.cpp` commit** as the Raspberry Pi 5 build:
  `184862801a8747ca9fc0a84501419581aa9d37aa`
- Supports both the shipped model **`MiniCPM5-1B-fastcall-v2-Q4_0.gguf`** (SHA-256 `306fed4e52d14714a513a3307d06dad60bd5d8754322708c519b6e37a6ce9bc0`) and the **A55-tier candidate `qwen3_06b_v3-Q4_0.gguf`** (`--kv q8_0` default, `--kv f16` optional).
- `run.sh` mirrors the adopted Pi 5 Task 1 optimizations: `-c 512 --poll 100 --cache-reuse 32 -b 64 -ub 64 -ctk q8_0 -ctv q8_0`, keep-alive HTTP, static ChatML prefix caching, `enable_thinking: false`, and native C++ 17 stop-strings (`FAST_CALL_STOP_STRINGS`).
- **RAM cap caveat:** Android Termux runs without root cgroup v2 `MemoryMax=2G`, so the output JSON explicitly labels `ram_capped: false` and records measured **peak RSS (MiB)** alongside device model, Android version, ARM clocks, and thermals.
- **Deck / doc wording:** report as *"measured on Cortex-A55 (Android phone), not automotive silicon"*.

---

## Step-by-Step Termux Setup (on the Android Phone)

1. **Install Termux** (from F-Droid or GitHub releases, not the deprecated Play Store build) and install build + Python tools:
   ```bash
   pkg update -y && pkg upgrade -y
   pkg install -y git cmake clang make ninja python coreutils util-linux procps
   ```

2. **Build `llama.cpp` at the exact Pi 5 pinned commit (`184862801a8747ca9fc0a84501419581aa9d37aa`):**
   ```bash
   mkdir -p ~/vgpt-a55 && cd ~/vgpt-a55
   git clone https://github.com/ggml-org/llama.cpp.git
   cd llama.cpp
   git checkout 184862801a8747ca9fc0a84501419581aa9d37aa
   cmake -B build-a55 -G Ninja \
     -DCMAKE_BUILD_TYPE=Release \
     -DGGML_OPENMP=OFF \
     -DLLAMA_BUILD_TESTS=OFF
   cmake --build build-a55 --target llama-bench llama-server -j4
   ```

3. **Copy the model, dev replay set, and this kit from the laptop (via `adb push` or `scp`):**
   ```bash
   # On laptop (with USB debugging / adb, or via termux sshd):
   adb push /path/to/MiniCPM5-1B-fastcall-v2-Q4_0.gguf /sdcard/Download/
   adb push bench/dev_items_v1.jsonl /sdcard/Download/
   adb push bench/a55_phone /sdcard/Download/a55_phone

   # Inside Termux (after `termux-setup-storage`):
   mkdir -p ~/vgpt-a55/models ~/vgpt-a55/data
   cp /sdcard/Download/MiniCPM5-1B-fastcall-v2-Q4_0.gguf ~/vgpt-a55/models/
   cp /sdcard/Download/dev_items_v1.jsonl ~/vgpt-a55/data/
   cp -r /sdcard/Download/a55_phone ~/vgpt-a55/
   chmod +x ~/vgpt-a55/a55_phone/*.sh
   ```

4. **Verify Cortex-A55 core detection:**
   ```bash
   bash ~/vgpt-a55/a55_phone/detect_cores.sh
   ```
   Confirm it prints at least two `0xd05` (Cortex-A55) CPU indices (e.g., `A55_CORES=0,1`).

5. **Run the benchmark (`llama-bench` pp/tg + 100-item `fast_call` replay pinned to 2× A55 cores):**
   ```bash
   bash ~/vgpt-a55/a55_phone/run.sh \
     --llama-dir ~/vgpt-a55/llama.cpp/build-a55/bin \
     --model ~/vgpt-a55/models/MiniCPM5-1B-fastcall-v2-Q4_0.gguf \
     --items ~/vgpt-a55/data/dev_items_v1.jsonl \
     --out ~/vgpt-a55/a55_phone_results.json
   ```

6. **Copy the outputs back to the repo (`results/a55_phone/`):**
   ```bash
   cp ~/vgpt-a55/a55_phone_results.json ~/vgpt-a55/a55_phone_results.run-manifest.json /sdcard/Download/
   # On laptop:
   adb pull /sdcard/Download/a55_phone_results.json results/a55_phone/
   adb pull /sdcard/Download/a55_phone_results.run-manifest.json results/a55_phone/
   ```
