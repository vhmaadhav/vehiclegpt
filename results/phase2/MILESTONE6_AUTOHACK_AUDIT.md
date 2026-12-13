# Milestone 6.1 WP1 — Real AutoHack 9.63M-Frame Forensic Audit

- **Dataset:** AutoHack: A Physically Verified Multi-Bus CAN Dataset (Zenodo 20321379, USENIX VehicleSec '26, CC BY 4.0)
- **Audited UTC:** `2026-11-26T09:18:29.712059+00:00`
- **Archives (`md5` / `sha256`):**
  - `Autohack2025_Dataset.zip`: `309,108,946` bytes · MD5 `78193f5f4927d7799952d35044657dc2` · SHA-256 `7b6112b98f775e2b66ca3aea229754ab1eb30b11020343a674f4c5723d570a51`
  - `AutoHack-Benchmark.zip`: `31,481` bytes · MD5 `515fa93c5373e1e3e0a5e64581ef8265` · SHA-256 `8eb8643f120d35fa5c4c49a10baed09a75a21d3941c51886fad1bd748e80cd5f`
- **Exact Frame Totals:** Train = **`6,922,600`**, Test = **`2,711,497`**, Combined = **`9,634,097`** (100% aligned across `both_interface`, `data_interface`, `label_interface` CSVs; `aligned=True`).
- **Schema:** `Interface,Timestamp,Arbitration_ID,DLC,Data,Label` · Duration: Train `1400.82 s`, Test `583.15 s`.
- **Parser Health (`cansec.ingestion`):** Malformed rows Train/Test = `0/0`, DLC mismatches = `0/0`, Non-monotonic timestamps = `0/0`.

## 1. Per-Bus & Per-Attack Class Frame Counts (Official Driving-Session Split)

| Bus | Class | Train Frames | Test Frames |
| --- | --- | ---: | ---: |
| **C-CAN** | **Total** | **4,026,488** | **1,678,489** |
| C-CAN | `Normal` | 3,927,087 | 1,634,172 |
| C-CAN | `DoS` | 14,419 | 8,490 |
| C-CAN | `Fuzzing` | 38,191 | 13,147 |
| C-CAN | `Spoofing` | 22,088 | 5,384 |
| C-CAN | `Replay` | 24,123 | 16,876 |
| C-CAN | `UDS_Spoofing` | 580 | 420 |
| **P-CAN** | **Total** | **2,655,149** | **883,323** |
| P-CAN | `Normal` | 2,530,438 | 843,079 |
| P-CAN | `DoS` | 34,441 | 7,647 |
| P-CAN | `Fuzzing` | 39,952 | 10,319 |
| P-CAN | `Spoofing` | 23,634 | 5,188 |
| P-CAN | `Replay` | 25,797 | 16,746 |
| P-CAN | `UDS_Spoofing` | 887 | 344 |
| **B-CAN** | **Total** | **240,963** | **149,685** |
| B-CAN | `Normal` | 136,245 | 79,929 |
| B-CAN | `DoS` | 28,244 | 19,492 |
| B-CAN | `Fuzzing` | 57,459 | 29,698 |
| B-CAN | `Spoofing` | 12,846 | 11,698 |
| B-CAN | `Replay` | 5,589 | 8,408 |
| B-CAN | `UDS_Spoofing` | 580 | 460 |

## 2. Cross-Bus CAN ID Overlap & Identifier Scoping Audit

- **Non-Fuzzing Overlapping CAN IDs (Train):** **`40`** arbitration IDs appear on >= 2 buses (`C∩P=33`, `C∩B=4`, `P∩B=7`, `All-3=2`).
- **Pooled vs Bus-Scoped Unique IDs (Train):** Pooled `CAN_ID` count = `2048` vs `(Interface, Arbitration_ID)` pairs = `6144` — confirming the paper's warning that arbitration IDs MUST be bus-scoped.

## 3. Benign Calibration Profile & Spoofing Target-ID Separation

| Bus | Normal Frames | Unique Normal IDs | Periodic / Aperiodic IDs | Rolling Counter IDs | Bus Rate p50 / p99 (fps) | Train vs Test Spoof Target Overlap |
| --- | ---: | ---: | --- | ---: | --- | --- |
| `C-CAN` | 3,927,087 | 129 | 87 / 42 | 18 | 2804.0 / 2945.0 | Train `['0x366', '0x390', '0x4F4']` vs Test `['0x490', '0x50C']` (overlap `0`) |
| `P-CAN` | 2,530,438 | 97 | 73 / 24 | 14 | 2735.0 / 2877.7 | Train `['0x171', '0x374', '0x5CF']` vs Test `['0x080', '0x2B0']` (overlap `0`) |
| `B-CAN` | 136,245 | 80 | 34 / 46 | 0 | 279.5 / 412.35 | Train `['0x18E', '0x1BC', '0x510']` vs Test `['0x012', '0x08C', '0x102', '0x103', '0x107', '0x1C2', '0x560']` (overlap `0`) |

## 4. Secondary Dataset Status (`CAN-MIRGU`)

- Archive downloaded from archive.ics.uci.edu (can-mirgu.zip, 520,860,717 bytes) verified corrupt at bytes 0..180,142,147 directly from UCI origin (starts with PK0506 + zeros); seeking intact official mirror before running CAN-MIRGU evaluation.
