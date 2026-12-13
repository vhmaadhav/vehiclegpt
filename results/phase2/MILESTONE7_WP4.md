# Milestone 7 WP4 — Operational Incident Lifecycle & SQLite Persistence

Generated: `2026-11-26` · Branch: `feat/m7-unified-cyber-physical-intelligence` · `opinc-v1.0` (pure Python stdlib `sqlite3`, zero external dependencies).

> **Architectural Discipline:** `cel/verifier.py` and `Gold-200` were not modified. `cansec/` was modified by M7 WP1.5 (`bus_monitors.py`, `freshness.py`, `fusion.py`, `types.py`), so it is not frozen at the M6.2 state. WP5 conversational/HMI integration is intentionally deferred until WP4 acceptance is reviewed.

---

## 1. Architecture Summary (`cyber_physical/lifecycle.py`)

`OperationalIncidentManager` transforms individual `CyberPhysicalIncident` records into persistent, deduplicated, auditable vehicle incidents backed by WAL-mode SQLite (`operational_incidents`, `incident_observations`, `incident_timeline`):

1. **Deterministic Incident Aggregation & Idempotency:**
   - Groups related alerts by `(vehicle_id, target_signal)`, keeping unrelated signals on the same vehicle strictly isolated. A partial unique index allows at most one active incident per key, so an active incident always absorbs matching alerts. `correlation_window_s` (`3600 s` default) now gates only RESOLVED-to-REOPENED eligibility (a missing timestamp of `None` or `0.0` never reopens).
- Concurrency: ingest runs lookup and write in one `BEGIN IMMEDIATE` transaction with a 5 s busy timeout; an `IntegrityError` re-runs the lookup (up to 3 attempts). A regression test runs 8 threads against one DB file.
- `state_sha256` (lifecycle `opinc-v1.1`) covers resolved_ts, clean_recovery_streak, reopen_count, last_seen_ts and latest_axes. Rows written under v1.0 are re-hashed on first open only if their v1.0-covered fields verify; their other fields are trusted at upgrade.
   - Enforces `UNIQUE(provenance_sha256)` on `incident_observations` so replaying the same `CyberPhysicalIncident` is 100% idempotent (`duplicate=True`, zero duplicate rows or inflated counts).
   - Preserves union of `compromised_channels`, `trustworthy_channels`, `cpi_incident_ids`, `cel_claim_ids`, `cansec_digests`, and cumulative `contradictory_evidence_count` — never discarding contradictory evidence.
2. **Lifecycle State Machine:**
   - `OPEN` → `INVESTIGATING` → `CONFIRMED` → `RESOLVED` → `REOPENED`
   - Only genuine `NORMAL` observations advance `clean_recovery_streak` (`>= 2` consecutive clean windows required to reach `RESOLVED`); `INDETERMINATE` observations NEVER normalize or resolve an active incident.
   - Recurrence within `reopen_window_s` (`7200 s`) transitions `RESOLVED` → `REOPENED` while preserving the full prior timeline.
3. **Deterministic Severity & Tamper Rejection:**
   - `compute_deterministic_severity(...)` derives `CRITICAL` / `HIGH` / `MEDIUM` / `LOW` / `INFO` strictly from verified evidence axes (`CONCURRENT_CYBER_AND_PHYSICAL` → `CRITICAL`); no LLM can assign or override a mechanical fault verdict.
   - Every ingestion runs `verify_incident_provenance(incident)` BEFORE touching SQLite; tampered or invalid provenance is rejected (`accepted=False`) with zero corrupt rows written.
   - `verify_store_integrity()` re-verifies SHA-256 digests of every persisted `OperationalIncident` and every stored `CyberPhysicalIncident` observation.

---

## 2. Mandatory Experiments Scorecard (`8/8` Pass Locally & on Pi 5 ARM64)

| # | Experiment | Verified Outcome | Local | Pi 5 ARM64 |
| --- | --- | --- | :---: | :---: |
| 1 | `exp1_duplicate_event_ingestion` | 3× replay of identical `CyberPhysicalIncident` → `1` incident, `1` observation, `duplicate=True` on replays | **PASS** | **PASS** |
| 2 | `exp2_repeated_can_alerts_same_attack` | 5 repeated spoofing alerts aggregate into `1` incident (`OPEN → CONFIRMED`, `SEVERITY_HIGH`, `5` timeline entries) | **PASS** | **PASS** |
| 3 | `exp3_concurrent_cooling_and_temp_manipulation` | `CONFIRMED` + `CRITICAL`, preserves `battery_temp_c` (compromised), `cell_voltage_spread_mv` (trusted), `contradictory_edges=5`, CEL + CANsec digests | **PASS** | **PASS** |
| 4 | `exp4_multiple_unrelated_incidents_same_vehicle` | `battery_temp_c` cooling fault + `speed_kmh` cyber alert on same `EV-MULTI` → `2` isolated incidents | **PASS** | **PASS** |
| 5 | `exp5_vehicle_restart_during_open_incident` | SQLite closed & reopened → exact `OPEN` recovery, post-restart replay still idempotent, new concurrent evidence upgrades to `CONFIRMED`/`CRITICAL`, `verify_store_integrity()=True` | **PASS** | **PASS** |
| 6 | `exp6_recovery_after_temporary_sensor_dropout` | 2× `INDETERMINATE` stays `OPEN → INVESTIGATING` (never auto-normalizes); 2 consecutive `NORMAL` windows resolve to `RESOLVED` | **PASS** | **PASS** |
| 7 | `exp7_resolution_followed_by_recurrence` | `CONFIRMED → RESOLVED → REOPENED` (`reopen_count=1`, continuous timeline `["DETECTED", "EVIDENCE_ADDED", "RESOLVED", "REOPENED"]`) | **PASS** | **PASS** |
| 8 | `exp8_tampered_or_invalid_provenance` | Mutated `incident_class` rejected (`accepted=False`, `tampered_or_invalid_provenance`), `0` rows written | **PASS** | **PASS** |

- **Execution Time:** `81.1 ms` local (`x86_64`) · **`83.82 ms` on Raspberry Pi 5 ARM64** ([m7_wp4_lifecycle_pi5.json](../../results/pi5/milestone7_wp4/m7_wp4_lifecycle_pi5.json)).

---

## 3. Full Regression & Pi 5 ARM64 Acceptance

- **Raspberry Pi 5 ARM64 (`2` Cortex-A76 cores, `unshare -r -n`, `thermal_run.py`; the `2 GiB` zero-swap limit is UNVERIFIED, not in the Pi JSON):**
  - `32/32` unit tests (`test_m7_wp4_lifecycle.py` + `test_cyber_physical.py` + `test_cansec.py`) PASS (`0.360 s`).
  - `8/8` WP4 mandatory experiments PASS (`83.82 ms`).
  - Max temp `46.85 °C`, **`throttled=0x0`** (UNVERIFIED: not in the Pi JSON), `NO_STRAY_LLAMA_SERVER`.
- **Full Local Regression (`281` Unit Tests):**
  - `physics/tests`: `9/9` PASS
  - `demo/tests`: `108/108` PASS (`1` skip)
  - `tests/`: `158/158` PASS (including `8/8` `test_m7_wp4_lifecycle.py`, `3/3` `test_cyber_physical.py`, `21/21` `test_cansec.py`)
  - `gold/tests`: `6/6` PASS
  - **`Gold-200` Validator:** `ok=true`, `200/200` questions, `0` prompt leaks, `0` VIN leaks, `blind_purity_ok=true`.

---

## 4. Honest Limitations & Next Step (WP5)

- **Correlation granularity:** Current grouping keys on `(vehicle_id, target_signal)` within a fixed time window; cross-signal cascading fault linking (e.g., linking an unrelated `coolant_pump_rpm` alert with a `battery_temp_c` incident when both share a physical subsystem) can be layered via the `EvidenceGraph` subsystem tags in WP5/M8.
- **Controlled test harness:** WP4's 8 experiments validate deterministic lifecycle and SQLite recovery under controlled cyber-physical scenarios; live interactive HMI + MiniCPM5 explanation + full-stack Pi 5 co-residency belong to **WP5** and **WP6**.
