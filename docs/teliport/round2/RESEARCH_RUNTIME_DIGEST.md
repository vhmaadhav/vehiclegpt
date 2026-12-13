# Runtime deep research: digest and decisions (20 Nov 2026)

Source: the external deep-research report on prompt 1 (pasted 20 Nov 2026).
- **Spot-checked against Hugging Face:** MiniCPM5-1B GGUF file sizes (Q4_K_M 688,065,920 B; Q8_0 1,153,529,216 B) and config (24 layers, 2 KV heads, head dim 128, so F16 KV is 24 KB per token).
- **Not re-checked:** the other figures are as the report cites them. Community and vendor numbers stay labelled as such.

## What changes in our plan

1. **The biggest win is not a new runtime or speculative decoding. It is making the model write less.**
   - The model emits only the variable fields under a compact grammar; trusted code renders the full JSON.
   - Planning math: 47 → ~15 decode steps at ~14 tok/s saves ~2.3 s. Warm end-to-end estimate is ~1.5 s (range 1.07–1.90 s). With full JSON it would be 3.0–4.3 s.
   - **Our addition:** the questions carry explicit dates and integers. A deterministic parser can extract those, so the model picks only the tool, the signal and the event type: a few tokens.
   - **Risk:** this changes the output format, so accuracy must be re-measured on the same questions.
2. **Quantisation:** start with the official Q4_K_M (40% smaller than Q8). Keep Q8_0 as the accuracy reference.
   - On a Pi, Q4_0 or IQ4_XS may decode faster: a community result on a 0.5B model went 20.2 → 25.9/27.5 tok/s. Screen these for accuracy first.
   - Hold 2–3-bit, BitNet and ternary unless Q4 misses.
3. **Arm kernels:** A/B the native DOTPROD repack against KleidiAI on the same file.
   - The merged repack PR reports prefill 69.6 → 107.2 tok/s on a Pi 5 (4 threads, LFM2 700M) with decode unchanged.
   - The A76 has no i8mm, so ignore i8mm results.
4. **KV cache:** keep one resident server slot with the system-prompt prefix cached, and verify the hit count.
   - KV quantisation is pointless at our context: F16 is 6 MiB at 256 tokens.
   - Load weights with mmap and measure the repack peak.
5. **Grammar engine:** tighten the GBNF and profile its mask cost. Try llguidance only if the profile shows the mask matters.
   - Parser-stack classification and token-space compression save only milliseconds at 47 steps.
6. **Runtime:** stay on llama.cpp.
   - LiteRT-LM has a strong vendor Pi 5 number and supports constraints, but only for its own exported models.
   - ExecuTorch, MNN and MLC have no comparable Pi 5 evidence and lack a ready JSON-grammar path.
7. **Isolation story for the deck:**
   - **Production:** safety functions on an independent ECU; the AI board gets read-only telemetry through a gateway, with no transmit or actuation authority, and the ECU keeps working if AI traffic is stale, malformed or missing.
   - **Bench:** PREEMPT_RT Linux on the Pi 5 with cgroup v2 cpusets (AI on cores 2–3, an RT probe on core 1, housekeeping on core 0) and cyclictest under load.
   - **QNX:** llama.cpp is packaged for QNX 8 (vendor codelab, x86 QEMU only). Mention it as an option, not as tested.
   - **Hypervisors:** Xen has the best Pi 5 bring-up evidence; there are no maintained Pi 5 ports for Bao or Jailhouse.
   - The Pi 5 has no usable Arm MPAM. ISO 26262-6 Annex D is informative only.
8. **Memory budget inside the 2 GiB cap (provisional):** 1,744 MiB in total, 304 MiB under the cap.

   | Item | MiB |
   |---|---:|
   | Q4_K_M mapped file | 656 |
   | Repack overlap reserve | 600 |
   | KV | 8 |
   | Runtime | 128 |
   | SQLite | 64 |
   | TTS | 192 |
   | Other | 96 |
   | **Total** | **1,744** |

   - The report expects Q8 to exceed the cap once the repack overlap is counted. Our x86 run peaked at 1,437 MiB for Q8 (no Arm repack there), so this must be measured on the Pi.

## Pass conditions
- Exact match of canonical tool, signal, dates and integers on the same questions, at least equal to the Q8 control, with every regression inspected.
- Warm p50 under 2 s at the validated-JSON boundary.
- cgroup memory.peak under 2 GiB with swap off.
- Zero RT deadline misses in the stress scenarios.

## Two-day Pi 5 plan (adopted into PLAN.md week 1)
- **Day 1:**
  - freeze the configuration;
  - reproduce Q8 and Q4_K_M with `llama-bench -t 2 -p 45 -n 47 -pg 45,47` and the real request path;
  - A/B the repack and KleidiAI kernels;
  - A/B full JSON against variable-only output;
  - A/B prefix cache hit against miss;
  - A/B mmap against anonymous loading;
  - profile the grammar.
- **Day 2:**
  - cyclictest on core 1 while the AI runs on cores 2–3, under idle, stress, prefill, decode, SQLite and TTS loads;
  - a locked accuracy comparison on held-out questions;
  - fault tests (OOM, a killed process, stale IPC);
  - an overnight soak.
