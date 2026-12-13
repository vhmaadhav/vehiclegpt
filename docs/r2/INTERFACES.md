# VehicleGPT Round 2 — Production Interfaces & SOVD Direction

## 1. Multi-Protocol Ingest Adapters (`ingest/`)
| Protocol | Adapter Module | Wire / Text Format | COVESA VSS v6.1 / Event Output | Verification Status |
|---|---|---|---|---|
| **CAN / CAN-FD** | `ingest/can_fd.py` + `ingest/dbc/bms_fd.dbc` | SocketCAN 8–64 byte FD frames (`CANFD_BRS`) | `Vehicle.Speed`, `Vehicle.Powertrain.TractionBattery.*`, `Vehicle.Chassis.*` | `10,000/10,000` bit-exact vs `cantools 45.3.0` (`results/phase_b/b1_realdata_crosscheck.json`) + Mach-E rlog fixtures |
| **SOME/IP + SD** | `ingest/someip.py` | 16-byte BE header + UDP SD Offer/StopOffer (TTL) + float32 events | `SOMEIP_SERVICE_UP/DOWN`, `StateOfCharge.Current`, `Temperature` | Wire-level decode + simulated attack scoring (`P=1.0, R=1.0`); `figshare 30970450` pcap mirror pending |
| **UDS (ISO 14229-1) / ISO-TP** | `ingest/uds.py` + `ingest/isotp.py` | `0x7E8` ISO-TP segmented `0x59 0x02`, `0x59 0x04`, `0x7F` | `DTC_CONFIRMED/PENDING`, freeze-frame signals, `UDS_NEGATIVE_RESPONSE` | `5/5` exact match vs `udsoncan 1.26.1` (`P/C/B/U` + status bits; own DTC descriptions only) |
| **Android VHAL** | `ingest/vhal.py` | JSON lines `{propId, areaId, timestamp, value}` | `Vehicle.Speed`, `StateOfCharge.Current`, `Range`, `GEAR_CHANGE` | Verified on AAOS property-ID fixtures (`b1_realdata_crosscheck.json`) |
| **QNX `slog2info`** | `ingest/qnx.py` | QNX 8.0 5-column spec (`Mon DD HH:MM:SS.mmm bufset.pid tid sev code msg`) + key-value format | `QNX_WARNING`, `QNX_ERROR` (INFO/DEBUG dropped) | Verified on QNX 8.0 5-column spec fixtures |
| **ADAS Events** | `ingest/adas.py` | Location-free allowlisted JSON over UDP | `ADAS_DISENGAGE`, `ADAS_TAKEOVER_REQUEST`, `AEB_ACTIVATION`, `Vehicle.Speed` | Unit & fuzz tested (`tests/test_ingest_fuzz.py`) |
| **Camera Metadata** | `ingest/camera.py` | Pixel-free JSON (`camera_id`, `trigger`, `frame_sha256`) | `CAMERA_TRIGGER` (never enters LLM prompt) | Unit & forbidden-key rejection tested |

## 2. Local HTTP / SSE API (`demo/server.py`, Loopback Only)
- `GET /api/health` — model status, DB name, vehicles, voice status, CSRF token, network route state.
- `POST /api/ask` — NL query → `spoken_norm` → `normalise` → frozen `MiniCPM5-1B-fastcall-Q4_0` (unaided `fast_call`) → deterministic SQL/physics tool → verified `demo/render.py` response with **5-field Evidence Drawer** (`tool`, `template_sql`, `row_count`, `window`, `verified`), optional **F15 ask-back chips** (`clarify.options`), and **driving-mode render lock**.
- `GET /api/fleet/summary` & `GET /api/fleet/morning_brief` (**F3**) — local SQLite fleet KPIs + thermal/ADAS/low-SoC exceptions.
- `GET /api/trip_feasibility?vehicle=...&distance_km=...&reserve_pct=15` (**F1**) — deterministic logged-driving trip feasibility (`"based on your logged driving"`, never `"forecast"`).
- `POST /api/fault` — CSRF-protected synthetic fault injector for validation view.

## 3. Diagnostic Evolution Direction: ASAM SOVD / ISO 17978
> *Labelled as **architectural direction** (not implemented in Round 2).*  
Today VehicleGPT decodes UDS `0x19` (`0x59 0x02/0x04`) over ISO-TP/SocketCAN. In next-generation zonal/HPC vehicle architectures, **ASAM SOVD (Service-Oriented Vehicle Diagnostics, ISO 17978)** exposes faults, data, and logs over authenticated local REST/JSON endpoints on the vehicle HPC — which maps 1:1 onto VehicleGPT's existing `Adapter` interface and 5-field Evidence Drawer without changing the SLM or deterministic verification layer.
