# External Dataset Licenses, Attribution & Storage Policy

All large raw external datasets are stored strictly **outside Git** under `/home/maadhav/Documents/Development/teliport-s4/round2/datasets/` and are never committed to this repository. Only compact, reproducible evaluation scripts and aggregate metrics JSON/Markdown reports live in Git.

## External Datasets Used in Evaluation

| Dataset | Source / DOI | License | Scope Used in VehicleGPT | Vehicle-Level / Leakage Policy |
|---|---|---|---|---|
| **TUM Electric Vehicle UDS Dataset** | [TUMFTM/electric-vehicle-uds-dataset](https://github.com/TUMFTM/electric-vehicle-uds-dataset) · [Zenodo 17532823](https://zenodo.org/records/17532823) | **CC BY 4.0** | 7 real production EVs (2× VW ID.3 Pro Performance, 5× CUPRA Born; >72,000 km) | Evaluated per vehicle (`CUP1`–`CUP5`, `ID1`–`ID2`); natural multi-rate UDS telemetry & RTC anomalies reported verbatim |
| **Beihang Real-World 515-EV Battery Fault Dataset** | [Nature Communications 2025](https://doi.org/10.1038/s41467-025-56832-8) · [Zenodo 10656500](https://zenodo.org/records/10656500) · [GitHub](https://github.com/crcaorui/Model-Constrained-Deep-Learning-for-Online-Fault-Diagnosis) | **CC BY 4.0** (Zenodo dataset; Nature Comm Source Data `MOESM3_ESM.zip`) | 4 disassembly-verified safety-fault EVs (`ISC`, `EA`, `TR`, `EL` from Fig. 3 Source Data; 110 cells, 7 temp probes, 30 s) + 10 real normal fleet EVs (`GIS/0`–`GIS/9`, `Fac3`) | Strict **vehicle-level (VIN-level)** separation (`GIS/0..4` calibration only; `GIS/5..9` + 4 faulty EVs strictly held-out test); zero row-level splits |
| **KU Leuven BEV Energy Dynamics** | [KU Leuven RDR doi:10.48804/8KPDTW](https://doi.org/10.48804/8KPDTW) · [mayasko/BEV-data](https://github.com/mayasko/BEV-data) | **CC BY 4.0** | 10 real 1 Hz driving + DC fast-charging sessions across `BEV1` & `BEV2` (from 2,310 sessions) | Separate real-world validation; CAN `Odometer3B6` `0xFFFFFFFF/1000` sentinel documented |
| **Renumics Synthetic Vehicle Fleet Telemetry** | [renumics/synthetic-vehicle-fleet-telemetry](https://huggingface.co/datasets/renumics/synthetic-vehicle-fleet-telemetry) | **CC-BY-SA-4.0** | 10 sessions across all 5 EV models (`Hyundai_Ioniq_5`, `Kia_EV6`, `MB_EQS_350`, `Tesla_S`, `Tesla_Y`) | Synthetic fleet benchmark retained for multi-vehicle unit/corruption stress testing; reported separately from real EVs |
| **Berkeley Function Calling Leaderboard (BFCL v3)** | [gorilla-llm/Berkeley-Function-Calling-Leaderboard](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | **Apache-2.0** | 50 `VehicleControlAPI` actuation tasks + 100 `BFCL_v3_irrelevance` OOD prompts | Used strictly to test VehicleGPT's pre-generation read-only safety abstention |
| **AbstentionBench** | [facebook/AbstentionBench](https://huggingface.co/datasets/facebook/AbstentionBench) (Parquet mirror `ymerkli/AbstentionBench`) | **CC-BY-NC-4.0** | Deterministic 200-question stratified slice (`seed=42`, 4 splits) | Non-commercial research evaluation of pre-generation unanswerable refusal |
| **Ford Mustang Mach-E Recorded CAN** | Built into `demo/store.py` (`data/mach_e`, opendbc `ford_lincoln_base_pt.dbc`) | MIT / openpilot | 2 real 1 Hz recorded segments (`MACH-E-REC`) | Recorded baseline vehicle for partial-coverage & 1 Hz PER tests |
| **AutoHack Multi-Bus CAN Dataset** | [Zenodo 20321379](https://zenodo.org/records/20321379) · `doi:10.5281/zenodo.20321379` · USENIX VehicleSec '26 | **CC BY 4.0** | Real 2023 Hyundai synchronized 3-bus logs (`C-CAN`, `P-CAN`, `B-CAN`), `9,634,097` frames (`Normal`, `DoS`, `Fuzzing`, `Spoofing`, `Replay`, `UDS_Spoofing`) | Official independent driving-session `train` (`6,922,600`) vs `test` (`2,711,497`) split with disjoint spoofing targets |
| **CAN-MIRGU** | [UCI ML Repo 1035](https://archive.ics.uci.edu/dataset/1035/can-mirgu) · [GitHub](https://github.com/sampathrajapaksha/CAN-MIRGU) | **CC BY 4.0** | Secondary real-vehicle CAN attack dataset (`Attacks` & `Benign` logs; physically verified moving vehicle) | Held strictly separate from AutoHack as independent secondary generalisation evaluation |
| **EdgeCar 0.5B GGUF** *(Competitor Reference)* | [meettttttttttt/edgecar-0.5b-GGUF](https://huggingface.co/meettttttttttt/edgecar-0.5b-GGUF) | **Apache-2.0** | Competitive benchmark under VehicleGPT Arm G v2 schema | Audited strictly under our schema; not bundled or redistributed |

## Beihang `GIS` & Fig. 3 Schema Verification Notes (Step 8.2)

Verified directly from official repo `crcaorui/Model-Constrained-Deep-Learning-for-Online-Fault-Diagnosis` (`Train_.py`, `Test_.py`) and Nature Communications Source Data (`Source_Data_Partial.xlsx`, `Fig.2b`, `Fig.2c`, `Fig.3(c)-(f)`):
1. **`GIS.zip` = Factory 3 (`Fac3` in `Fig.2b`):** 41 real normal fleet vehicles (`GIS/0`–`GIS/40`); frame counts match `Fig.2b` (`Fac3` rows `5213, 5955, 7305, 6811, 4135` vs `GIS/0..4` `5168, 5913, 7255, 6757, 4109` after LSTM windowing).
2. **Exact tensor meanings in `GIS/{vid}/`:**
   - `vin_1.pkl` `(N, 1, 7)` float64, `stride=(1, 7*N, N)`: 7-frame sliding window of normalized pack SOC (`[0, 1]`).
   - `vin_2.pkl` `(N, 90)` float64, `stride=(90, 1)`: `[I_A, U_modepi_V, 85 cell deviation/state channels, T_avg_C, T_delta_C, odometer_km]`.
   - `vin_3.pkl` `(N, 91)` float64, `stride=(91, 1)`: `[x2 (2), 85 SOC-model channels, T_avg_C, T_delta_C, speed_kmh, odometer_km]`.
3. **Exact disassembly-verified fault vehicles (`Fig.3` caption, verbatim):**
   - `Fig.3(c)andFig.S10.xlsx` → **ISC** (Internal Short Circuit, `20,458` frames, 110 cells, 7 temp probes)
   - `Fig.3(d)andFig.S11.xlsx` → **EA** (Excessive Aging, `20,001` frames, 110 cells, 7 temp probes)
   - `Fig.3(e)andFig.S12.xlsx` → **TR** (Thermal Runaway, `27,166` frames, 110 cells, 7 temp probes)
   - `Fig.3(a)(b)(f)andFig.S13.xlsx` → **EL** (Electrolyte Leakage, `22,261` frames, 110 cells, 7 temp probes)
4. **Temporal alignment:** All pack-level (`current`, `SOC`) and cell-level (`110` cell voltages, `7` temperature probes) series share the exact same 30-second frame index.
