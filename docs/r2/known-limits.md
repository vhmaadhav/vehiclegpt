# VehicleGPT Round 2 — Known Limits & Disclosed Misses

Every unbuilt item, hardware boundary, or missed target is logged here with its scope and its evidence. Numbers come from committed raw JSON, and the file is named next to each. The shipped system for this round is `Qwen3-0.6B-v4.1-Q4_0` on a Raspberry Pi 5 (issue #4). Figures for other models are research and live in `BASELINE_TABLE.md` with their flags, not here.

## Shipped-system measurement limits

- **Blind-cohort certification (`results/v4_prod/pi5_q4_v4_1_cert616_rerun.json`, `cert_616_pooled`; hardware-verified rerun, commit `968706b`):** 616 items pooled from audit_holdout (256), nhtsa_ev_ood_v2 (160) and blind_cert_200 (200). Router and conformal calibration used a separate dev set of 328 items. Routine traffic (`by_split.queries_200_routine`, 200 items) is reported separately. The earlier `pi5_q4_v4_1_cert616.json` run is superseded (issue #5 telemetry bug) and is never quoted.
- **Memory is measured and quoted from the rerun.** llama-server VmHWM 934.61 MiB; cgroup memory.peak **582.64 MiB of the enforced 2048 MiB cap** (`MemoryMax=2G`, `MemorySwapMax=0`), swap 0. The superseded run's hardware block had measured the bash wrapper (issue #5) under an uncapped cgroup; no memory figure from it is quoted anywhere.
- **Not every request is under 2 s, but the routine mix is.** The pooled L3 p95 is 1778.16 ms (p50 1357.53 ms). Routine traffic p95 is **1864.52 ms — under 2 s**. The routine p50 is 2.69 ms because 149 of 200 routine items bypass the model. The under-2 s statement is scoped to the routine mix; no under-2 s rate is claimed for the full blind cohort.
- **Conformal gate trade-off (L1).** The conformal margin at Q4 cuts silent-wrong answers from 74 to 70 (−4) but also drops 5 exact answers (435 to 430). The gain is small; the typed preconditions in L2 carry most of the reduction (see the annexure).
- **Router residual.** L3 bypasses 82 of 616 items with **0 wrong accepts** (35 on blind_cert_200, 0 wrong). Its exact rate is 479/616 (77.76%) against 470/616 for L2.
- **Split differences.** nhtsa_ev_ood_v2 (160 items) carries most of the silent-wrong reduction from typed tools (31 at L0, 0 at L2). Its L0 exact rate is 45.0%. A pooled figure hides that spread, so the split table in the annexure is the one to quote.
- **No human evaluation.** Every accuracy number is automated scoring against gold. No human rater, usability, or preference study exists in this project.
- **Synthetic and external sets.** The GPU BF16 research sets (Stream A) include synthetic and external splits. Their numbers are research only and are not device numbers.

## Voice (not yet measured on the shipped system)

- No Pi 5 voice run exists for `Qwen3-0.6B-v4.1-Q4_0`. The earlier voice measurements were made with MiniCPM5 candidates on synthetic audio. They are not quoted in any deck, annexure or video script, and the pending unified run (issue #2) will provide the shipped-system numbers.
- The voice stack is English-only offline (`Zipformer-EN int8` ASR, `Silero VAD v5`, `Matcha-TTS en_US`). Hinglish is typed input only; Hinglish quality is "not evaluated".
- **Silero VAD v5 is speech-activity telemetry, not a silence clipper.** It gates and timestamps speech activity but does not trim silence from the utterance today, so it does not shorten latency. `VGPT_ASR_THRESHOLD` (ASR-confidence gating) is shipped behind an env var and stays uncalibrated until the human-voice eval (issue #3) runs.
- Real microphone and human speech have not been evaluated. Cross-accent performance is not evaluated on the shipped system.

## Shipped-model decision (owner action)

- `docs/r2/MODEL_SHIP_DECISION_v2.md` (dated 3 Dec) names `MiniCPM5-1B-fastcall-v2-Q4_0` as the ship model. The v4.1 cert JSON and issue #4 name `Qwen3-0.6B-v4.1-Q4_0`. The deck, annexure and video follow issue #4. This decision is still open and needs an owner sign-off. The v4.1 model file size and SHA-256 are not recorded in the cert JSON and must be added with the unified run.

## Hardware & Compute

- **Pi 5 Cortex-A76 vs Brief Cortex-A5x:** Raspberry Pi 5 uses 2 pinned Cortex-A76 cores, an optimistic bound relative to Cortex-A53/A55 SoCs. A55-class measurements remain pending.
- **Cooling / thermal:** Pi 5 runs passive (`cooler: none`). Sustained load drops the ARM clock even when `vcgencmd get_throttled` reports `0x0`. Report ARM clock start, min and end alongside throttle flags. The rerun records `cpu0` at 1600 MHz and `throttled=0x0` at sampling.
- **Unified shipped-demo Pi 5 run (issue #2):** pending. No number from it is quoted until its raw JSON is committed.

## Security, CAN & Privacy

- **Network-namespace CAN split (live on Pi 5, `results/pi5/safety/netns_can_split_live.log`):** the AI namespace cannot bind an AF_CAN socket (`ENODEV`).
- **Seccomp `write()` limit on CAN:** `vehiclegpt-ingest-rx.service` denies `sendto`/`sendmsg`/`sendmmsg` via seccomp, but does not block `write()`/`writev()` on a SocketCAN fd (SQLite needs `write()`). Kernel-enforced one-way bus isolation requires root-configured `cangw` plus an isolated netns (`safety/setup_oneway_can_gw.sh`). It is not claimed as live-verified until it runs as root.
- **Physical CAN boundary:** the physical controller's listen-only mode ("No ACK" on a live two-node bus) is untested until CAN transceiver hardware is attached.
- **At-rest encryption:** LUKS2 AES-XTS-256 was verified live on Pi 5 (`results/pi5/safety/luks2_store_live.log`; the plaintext marker is absent from the raw backing image). The default dev SQLite store stays plaintext unless it is mounted on the LUKS2 volume. `privacy/db.py` SQLCipher is opt-in.
- **Role enforcement and standards:** `demo/server.py` enforces server-side persona RBAC and an automatic Driving Mode when the vehicle is moving. Spotlight blocks prompt injection, and the audit log is a SHA-256 hash chain (`GET /api/audit/verify`). Full login and OAuth are out of scope for a single-vehicle offline demo. Engineering alignment only: no ISO 26262, ASIL, UNECE R155, ASPICE or DPDP certification is claimed.

## Deleted or retracted artifacts

- **Public dataset deleted (resolved):** a synthetic training-data Kaggle dataset was briefly public by mistake and was deleted on 2 Dec 2026. A private replacement exists.
