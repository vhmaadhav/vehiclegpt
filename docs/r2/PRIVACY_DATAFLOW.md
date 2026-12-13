# VehicleGPT Round 2 — Privacy & Data-Flow Specification

> **Regulatory framing:** Designed to align with **India DPDP Rules** (phased implementation from ~May 2027, secondary source) data-minimisation and purpose-limitation principles. Engineering alignment only — **no legal compliance certification is claimed**.

## 1. End-to-End Local Data Flow (Zero Cloud Runtime)

```mermaid
flowchart LR
    A["Vehicle Buses (CAN-FD, SOME/IP, UDS, VHAL, QNX, ADAS, Camera Metadata)"] --> B["Capture Netns (vgpt_cap, RX-only)"]
    B -->|"One-way Unix Socket"| C["Normaliser & Privacy Filter (VIN HMAC, No GPS, No Pixels)"]
    C --> D["Local SQLite WAL (Tiered: 7d raw / 8w rollups)"]
    D --> E["Deterministic Tool Engine (12 SQL/Physics Tools)"]
    F["Driver / Service / Fleet Query (Localhost UI / English Voice)"] --> G["Spoken Norm + Date Guard + Frozen SLM (MiniCPM5-1B Q4_0)"]
    G -->|"Grammar-constrained <tool> [slot]"| E
    E -->|"Verified Envelope"| H["Render Layer (Driving Lock + 5-Field Evidence Drawer)"]
```

## 2. Privacy Controls by Design
1. **Zero Cloud Telemetry:** All inference (`llama-server` on `127.0.0.1`), voice (`sherpa-onnx` offline Moonshine Tiny EN + Matcha-TTS EN), and storage (`SQLite WAL`) execute 100% locally. Outbound network packet count during runtime = **`0`** (verified via isolated network namespace).
2. **VIN Pseudonymisation:** ISO 3779 17-character VIN tokens are scrubbed via device-keyed HMAC-SHA256 (`privacy/pseudonym.py` + `demo/agent/normalise.py`) before storage or prompt construction.
3. **Location-Free ADAS Ingest:** `ingest/adas.py` enforces a strict key allowlist (`ts`, `event`, `reason`, `speed_kmh`, `feature`, `sensor`); `latitude`, `longitude`, `gps`, and `route` fields are dropped on decode and counted in `dropped_fields`.
4. **Pixel-Free Camera Ingest:** `ingest/camera.py` accepts event-triggered metadata (`camera_id`, `trigger`, `frame_sha256`) ONLY and rejects any payload containing `image`, `video`, `pixels`, `base64`, `jpeg`, `png`, or `thumbnail` keys.
5. **Bounded Retention:** `privacy/tiered_rollups.py` prunes raw 1 Hz samples after `7 days` while retaining compact 1-minute and 1-hour aggregates for `56 days` (8 weeks).
6. **At-Rest Encryption Boundary:** Production SQLite is currently plaintext until mounted on the LUKS2 volume provisioned by `safety/setup_luks2_store.sh` (pending root run on Pi 5).
