# Mach-E CAN decode report (VehicleGPT)

Date: 2026-11-20. Scope: three 60-second drives. Written by the decoding agent and saved by the orchestrator at Maadhav's request.

**Orchestrator spot-check:**
- Segment A's sha256 matches.
- Segment A's decoded ranges were re-read from `out/A_signals.csv` and match: SOC 75.71–75.88 %, battery temperature 34.5 °C, pack current −750 A on all 6,000 samples, range 313.7 km, compressor 800–920 W, speed 0–66.05 km/h.

## 1. Provenance

| Item | Source | Revision | sha256 | Bytes | Licence |
|---|---|---|---|---|---|
| A (primary, Mach-E) `112bd787ceca718d/0000001c--0ea4bc4192/36` | HF commaai/commaCarSegments, `segments/` path | dataset `edb6480d0e0b5775fde7150c01bcdd5b78d0ad32` | `7c67e94a0cd06e7efe0b3921dc23fde5ea26944531ffa10c35d60a2286502623` (matches expected) | 2,866,802 | MIT |
| B (Mach-E) `5d98ac2b8a5a5be7/00000002--d3d578ad38/0` | same | same | `3a87b17dd0c8947fa29f737fc023bce0ee4adda35c520a5999771ff9d06f8d9f` | 2,869,259 | MIT |
| C (F-150 Lightning) `3b1f3f2a42d70b76/00000001--662ff18416/1` | same | same | `8917a13a1cc001b4afa51e6d2a7b53f4802affb5160c78c8ebab3dfb6811738a` | 2,709,863 | MIT |
| DBC `ford_lincoln_base_pt.dbc` | commaai/opendbc raw, `opendbc/dbc/` | opendbc `79ddcc7bb72d557fc5b20d038c0fad9c9d423446` | `536fe325ad4be0eeb9b1704c3663bb6518290185967eb738cf2a3b20f02804eb` | 807,422 | MIT, Copyright (c) 2020, Comma.ai, Inc. |
| Cereal `log.capnp`, `custom.capnp`, `deprecated.capnp`, `include/c++.capnp` | commaai/openpilot `cereal/` | openpilot `ff300ecf785152db7a518ffd959871dab6b6e6d1` | not hashed | – | MIT, Copyright (c) 2018, Comma.ai, Inc. |
| `car.capnp` | commaai/opendbc `opendbc/car/car.capnp` | opendbc `5cb4ca34c7abb2a976fb835ba9fca6bf4386ed4c` | not hashed | 21,267 | MIT |

**Caveat:** the schema is pinned to current master, not to the version in use when the data was recorded. Only `Event.can` (address, dat, src) was used. Zero decode errors and plausible values are weak evidence that the versions match.

## 2. Frame counts and rates

The primary bus is the busiest one; ties go to src 0.

**A (60.02 s)**

| Message | Bus and count | Rate |
|---|---|---|
| Battery_Traction_1 0x7a | src0 6000, src130 6000 | 99.97 Hz |
| Battery_Traction_4 0x24c | src0 600, src130 600 | 10.0 Hz |
| MtrTrac_Data2 0x442 | src0 5999, src130 5999 | 99.95 Hz |
| AC_Compressor 0x411 | src0 600, src130 600 | 10.0 Hz |
| BrakeSysFeatures 0x415 | src0 3000, src130 3000 | 49.98 Hz |
| EngBrakeData 0x165 | src0 3000, src130 3000 | 49.98 Hz |
| ACCDATA_3 0x18a | no src0; src2 600, src128 302 | 10.0 Hz (src2), 5.03 Hz (src128) |

**B (61.59 s)**

| Message | src0 | src130 | src2 | Other |
|---|---|---|---|---|
| Battery_Traction_1 | 6155 (99.94 Hz) | 5619 (91.2 Hz) | 539 | – |
| Battery_Traction_4 | 616 (10.0 Hz) | 562 | 54 | – |
| MtrTrac_Data2 | 6153 (99.9 Hz) | 5619 | 538 | – |
| AC_Compressor | 615 (9.99 Hz) | 562 | 54 | – |
| BrakeSysFeatures | 3075 (49.93 Hz) | 2809 | 269 | – |
| EngBrakeData | 3078 (49.98 Hz) | 2810 | 270 | – |
| ACCDATA_3 | 52 (0.84 Hz) | – | 623 (10.1 Hz) | src128 283 (4.6 Hz), src192 1 |

**C (59.99 s)**

| Message | Bus and count | Rate |
|---|---|---|
| Battery_Traction_1 | src0 6000, src130 6000 | 100.0 Hz |
| Battery_Traction_4 | src0 600, src130 600 | 10.0 Hz |
| MtrTrac_Data2 | src0 60, src130 60 | 1.0 Hz |
| AC_Compressor | src0 600, src130 600 | 10.0 Hz |
| BrakeSysFeatures | src0 3004, src130 3004 | 50.1 Hz |
| EngBrakeData | src0 3000, src130 3000 | 50.0 Hz |
| ACCDATA_3 | src2 600, src128 300 | 10.0 Hz (src2), 5.0 Hz (src128) |

## 3. Per-signal summaries

Primary bus; min / median / max over numeric samples.

**A**
- SOC: 75.71 / 75.81 / 75.88 % (600 samples, 18 distinct values).
- Battery temperature (BattTrac_Te): 34.5 °C, constant.
- Pack current (BattTrac_I): −750.0 A, constant (6000 samples).
- Pack voltage (BattTrac_U): 365.0 / 366.5 / 371.0 V.
- Displayed range (VehElRnge): 313.7 km, constant (5999 samples).
- Compressor power (ElCmpr_Pw): 800 / 840 / 920 W.
- Speed (Veh_V): 0.00 / 53.69 / 66.05 km/h.
- Cruise state (CcStat): Active 2506, Active_Que_Assist 494. Transitions: Active at 0.0 s, Active_Que_Assist at 50.15 s.
- Tja_D_Stat: src2 Off throughout; src128 Active (302).
- AccWarn: No_Warning throughout.

**B**
- SOC: 76.01 / 76.21 / 76.26 % (616 samples, 26 distinct values).
- Battery temperature: 26.0 °C, constant.
- Pack current: −750.0 A, constant (6155 samples).
- Pack voltage: 363.0 / 367.5 / 370.0 V.
- Displayed range: 356.4 / 358.0 / 358.0 km.
- Compressor power: 0.0 / 640 / 1160 W.
- Speed: 0.00 / 19.95 / 73.54 km/h.
- Cruise state (src0): Off 2384, Active 694. Transitions: Off at 0.0 s, Active at 47.73 s; no return to Off within the window.
- Tja_D_Stat: src2 Off (623); src128 Off 211, Active 71, Standby 1; src0 Off (52).
- AccWarn: No_Warning throughout.

**C (F-150, for comparison only)**
- SOC: 79.50 / 79.69 / 79.85 % (36 distinct values).
- Battery temperature: 27.0 °C, constant.
- Pack current: −750.0 A, constant.
- Pack voltage: 376.5 / 379.0 / 380.5 V.
- Displayed range: 406.4 / 408.0 / 409.3 km (60 samples).
- Compressor power: 360 / 360 / 400 W.
- Speed: 105.68 / 109.11 / 111.49 km/h.
- Cruise state: Active for all 3000 samples.
- Tja_D_Stat: src2 Off (600); src128 Active (300).
- AccWarn: No_Warning.

## 4. Output files (`out/`)

| File | Contents |
|---|---|
| `A/B/C_signals.csv` | Long format, primary bus |
| `A/B/C_1s.csv` | Wide format, last value per second |
| `*_frames.csv` | Frame counts, all buses |
| `*_summary.json` | Statistics, transitions, per-bus value counts |

## 5. Anomalies

1. **Pack current is stuck.**
   - `BattTrac_I_Actl` is in `Battery_Traction_1_FD1` (0x7a / id 122), not `Battery_Traction_4`.
   - It reads −750.0 A on every sample in all three segments. That is the DBC minimum (raw 0 after the offset), consistent with an unpopulated field; the cause is not established.
   - Do not use it as a current. Pack voltage in the same message varies, so the message itself is live.
2. **ACC mirror buses disagree.** `Tja_D_Stat` is Off on src 2 while src 128 reads Active or Standby. AccWarn agrees (No_Warning) on all buses. Which bus is authoritative is not established.
3. **Sparse ACCDATA_3 on src0 in B:** 52 frames (0.84 Hz), against 623 on src2.
4. **Mirror count mismatch in B:** src130 has fewer frames than src0 (e.g. 5619 vs 6155 for 0x7a). CcStat Off counts differ (2384 on src0 vs 2116 on src130); Active matches at 694.
5. **Constant or slow fields:** `BattTrac_Te` is constant within each 60 s window. `VehElRnge` is constant in A and near-constant in B. This is either real slow behaviour or a held value; 60 s is too short to tell.
6. **`MtrTrac_Data2` (0x442)** runs at 1 Hz in C versus about 100 Hz in A and B.
7. No sentinel or NoDataExists strings; no decode errors.

## 6. Exact commands

```
sensors | grep Tctl   # 44.4 C at start
python3 -m venv mach_e/.venv
mach_e/.venv/bin/pip install cantools pycapnp zstandard pandas pytest
curl -sL -o mach_e/data/{A,B,C}/rlog.zst https://huggingface.co/datasets/commaai/commaCarSegments/resolve/edb6480d0e0b5775fde7150c01bcdd5b78d0ad32/segments/<path>/rlog.zst
curl -sL https://huggingface.co/api/datasets/commaai/commaCarSegments/tree/<REV>/segments/<path>   # LFS oid/size
sha256sum mach_e/data/{A,B,C}/rlog.zst
curl -sL -o mach_e/data/ford_lincoln_base_pt.dbc https://raw.githubusercontent.com/commaai/opendbc/79ddcc7bb72d557fc5b20d038c0fad9c9d423446/opendbc/dbc/ford_lincoln_base_pt.dbc
git clone --filter=blob:none --no-checkout https://github.com/commaai/openpilot.git <tmp>
git -C <tmp> archive ff300ecf785152db7a518ffd959871dab6b6e6d1 openpilot/cereal | tar -x -C mach_e/data/schema/
curl -sL -o mach_e/data/schema/cereal/car.capnp https://raw.githubusercontent.com/commaai/opendbc/5cb4ca34c7abb2a976fb835ba9fca6bf4386ed4c/opendbc/car/car.capnp
cd mach_e/src && ../.venv/bin/python -I decode_rlog.py --rlog ../data/{A,B,C}/rlog.zst --dbc ../data/ford_lincoln_base_pt.dbc --schema-dir ../data/schema/cereal --out ../out
cd mach_e/src && ../.venv/bin/python -I -m pytest -q -rs -p no:cacheprovider test_decode.py   # 3 passed
```

Nothing that was downloaded was executed; it was only parsed.

## 7. What this data supports and does not support

**Supports:**
- realistic decoding of SOC (about 10 Hz), pack voltage, pack temperature, speed and compressor power (W);
- cruise transitions (one in B);
- per-bus frame-rate profiles;
- 60-second snapshots.

**Does not support:**
- pack current (stuck);
- temperature dynamics (constant);
- range validation;
- long-term SOC or degradation;
- charging;
- an authoritative ACC/TJA state (the buses disagree);
- Mach-E claims beyond these three drives (C is an F-150);
- a schema version matched to the recording date.
