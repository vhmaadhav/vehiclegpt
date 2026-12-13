# Deep research prompt: edge runtime for VehicleGPT (v2, scoped 2026-11-20)

## What the scoping pass found (and why each area is in the prompt)

- **RTOS.** QNX 8.0 and QNX Hypervisor 8.0 are free for non-commercial use on the Raspberry Pi 5 under QNX Everywhere (Pi 5 image from Jan 2026; QNX asks for 8 GB RAM). PREEMPT_RT has been in mainline Linux since 6.12, but Pi 5 RT support is still immature (users report extra jitter). Open: can llama.cpp run on QNX, and how much does inference on the shared caches and DRAM disturb real-time tasks?
- **Quantisation.** ParetoQ (arXiv 2502.02631) finds ternary, 2-bit and 3-bit often beat 4-bit on accuracy per bit. But 2-bit gives little CPU speed-up at 1–8B because of conversion overhead. A 2025 paper reports optimised Arm 2-bit kernels running 4× faster than 16-bit (arXiv 2508.06753). No one has published tool-call accuracy under quantisation, so we must measure it.
- **KV cache.** Our context is short, so KV size is small. The win is persistence: keep the fixed system prompt's KV and skip its prefill. A persistent Q4 KV cache paper (arXiv 2603.04428) and KVSwap (arXiv 2511.11907) exist.
- **Decoding.** EAGLE-3, Medusa and diffusion-LM speed-ups are mostly GPU results. Two other directions:
  - training-free multi-token prediction (arXiv 2603.17942);
  - faster grammar engines (XGrammar-2, parser-stack classification arXiv 2608.03065, token-space compression arXiv 2605.29986).

  The grammar engine's own per-token CPU overhead may matter on a Pi.
- **Runtime.** llama.cpp has the most Pi 5 data. One report has ExecuTorch on aarch64 Linux running far slower than llama.cpp. LiteRT-LM claims a win for Gemma, which conflicts with other reports. MNN has no Pi 5 data.

## Prompt (paste this)

```text
Research question: what is the fastest, most memory-efficient way to run a 0.5–2B language model for structured tool calls on a Raspberry Pi 5, CPU only, while keeping the AI isolated from real-time vehicle functions? Use 2024–2026 papers, repos and measured benchmarks.

Fixed setup:
- Hardware: Raspberry Pi 5 (Cortex-A76 ×4, Armv8.2 + dotprod, no i8mm). We use 2 cores under a 2 GiB memory cap.
- Workload: ~45-token prompt (a fixed system prompt plus the question) and ~47 output tokens. The output is one JSON tool call under a grammar; the model's real choices are a tool name, a signal from an enum, dates and integers.
- Current runtime: llama.cpp.
- Today on x86 with 2 cores: MiniCPM5-1B Q8 gives 82% correct at 1.74 s p50, of which 1.34 s is decode.
- Target: p50 under 2 s on the Pi with no accuracy loss.

Answer these, citing a source for every number:

1. Isolation and real time.
   a. QNX 8.0 + QNX Hypervisor (free non-commercial, Pi 5) vs PREEMPT_RT Linux (mainline 6.12) vs Xen, Jailhouse or Bao on the Pi 5.
   b. Can llama.cpp or another LLM runtime run on QNX 8, or must it run in a Linux guest?
   c. How much does LLM inference disturb real-time tasks through the shared L3 and DRAM bandwidth, and what mitigates it (isolcpus/nohz_full, cpusets, memory-bandwidth throttling such as MemGuard; does the Pi 5 support Arm MPAM)?
   d. How to measure that interference (cyclictest under load) and argue freedom from interference (ISO 26262-6 Annex D).

2. Quantisation that keeps tool-call accuracy.
   a. For 0.5–2B models on Arm CPU, compare Q8_0, Q4_K_M, IQ/imatrix quants, AWQ/GPTQ, SpinQuant/QuaRot, ParetoQ 2–3-bit, and ternary (BitNet b1.58, Bonsai PQ2).
   b. For each: decode tok/s on Cortex-A76 or the closest hardware, memory, and accuracy on tool-calling or structured tasks, not perplexity.
   c. Where is the speed and accuracy sweet spot when decode is memory-bandwidth bound? Does 2-bit actually help on the A76?

3. KV cache and memory.
   a. Persisting the fixed system prompt's KV across queries: llama.cpp slot save/restore, prompt cache, the persistent Q4 KV paper (arXiv 2603.04428).
   b. KV quantisation for short contexts.
   c. mmap vs anonymous weights under a cgroup cap.
   d. A peak-memory budget for model + KV + SQLite + TTS inside 2 GiB.

4. Decoding faster than speculative decoding, for short constrained outputs.
   a. Jump-forward / compressed-FSM decoding (SGLang, XGrammar-2).
   b. Grammar-engine CPU overhead on Arm: llama.cpp GBNF vs llguidance vs XGrammar, plus the parser-stack and token-space-compression papers.
   c. Prompt-lookup and n-gram drafting.
   d. Training-free multi-token prediction (arXiv 2603.17942).
   e. EAGLE-3 / Medusa / layer-skip on CPU.
   f. Replacing generation with a classifier plus slot-extraction head (one forward pass).
   g. Which of these combine? What is the realistic floor in sampled tokens and latency for our workload on the Pi?

5. Runtime choice. On Pi 5 CPU, compare llama.cpp (with KleidiAI), ExecuTorch, LiteRT-LM, MNN and MLC-LLM for 0.5–2B models: prefill and decode tok/s, memory, grammar-constrained decoding support, licence.

Output:
(1) Top 10 techniques ranked by expected latency gain per hour of work. For each: measured gain and its hardware, accuracy risk, maturity (merged / PR / paper only), licence.
(2) One recommended stack (OS/isolation, runtime, quant format, KV policy, decoding method) with a latency and memory budget table for the Pi 5. Mark estimates and show their inputs.
(3) A 2-day measurement plan on the Pi 5 that confirms or rejects each choice.

Rules: cite URLs with dates. Label vendor claims and unverified figures. Do not credit a model with results from a different fine-tune. Do not give GPU speed-ups as CPU expectations.
```
