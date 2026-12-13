# Round 2 research: Teliport S4, Case Study 5 (VehicleGPT), team "Highest in the Room" (KPRIET)

Research pass dated 2026-11-20. Every web claim carries a source tag [S#] (list at the end) and was checked 2026-11-20. Repo facts come from the private repo `Sachin0496/vehicle-information-slm` (main, plus `docs/case5-research-plan`), read via `gh` on 2026-11-20. Anything not verified is marked **UNVERIFIED**. No numbers are invented; derived estimates are labelled **ESTIMATE** with their inputs.

## Executive summary

1. The Season 4 Round 2 deadline and format could not be verified. The official listings fetched did not show Round 2 dates [S1][S2]. The Season 3 Round 2 window was 6–22 Feb 2026 [S3]. Check the portal before planning around 13 Dec 2026, the date in the brief, which is **UNVERIFIED**.
2. The gradpartners listing gives judging criteria that differ from the brief: Innovation, Problem understanding, Solution quality, Implementation feasibility, Impact, Presentation quality [S1]. The deck should cover both sets.
3. Our hybrid design is sound, but the 2 s target is at risk on ARM. At about 47 output tokens, decoding alone takes roughly 4–5 s on a 1B Q8 model on a Pi 5-class roofline (ESTIMATE). Jump-forward decoding that samples only about 15 tokens brings the total near 1.2–1.9 s (ESTIMATE). Measure this on real ARM hardware before slide 6 claims it.
4. The best demo is a vertical slice: CARLA or synthetic CAN with fault injection → DBC decode → SQLite/DuckDB store → five tool families → a ≤2B model on a Pi 5 (2 GB cap) with a local UI and offline TTS. No open public dataset was verified to carry both SoC and battery-temperature signals, so the ground truth must come from simulation (disclosed).
5. Cause attribution ("why did range drop?") is the largest unbuilt gap against the brief's "explain causes" criterion. Use temperature and HVAC effect sizes from AAA (2019) [S14] and Geotab [S13], with code computing the decomposition and the model only explaining it.
6. Safety and privacy claims must be scoped. ISO 26262 freedom from interference (FFI) is an informative annex (Part 6 Annex D) [S30]. Show architectural separation (listen-only tap, no write path, no outbound network), not certified FFI. DPDP Rules were notified in November 2025 with a phased rollout [S31].
7. Competitors are moving to on-device or hybrid assistants: Cerence CaLLM Edge [S32], Mercedes with Gemini and a Liquid AI on-device push [S33], SoundHound OASYS Edge [S34], and Qualcomm Cockpit Elite with LG [S35]. Their offline claims are mostly vendor claims. Our gap is the grounded-numbers pattern (every figure traced to a query result, with coverage shown), not "offline LLM".
8. CAN-QA (arXiv 2604.24935) is a benchmark for CAN intrusion-detection QA over log windows, not a product answering history questions [S21]. It does not close our gap.
9. Tata Elxsi's public 2026 items: DevStudio.ai (a developer-side multi-agent platform, not in-car) [S36], AVENIR and the Autolink partnership [S36], and JNEXT with JSW Motors [S36]. Cite them as public context only, without implying any affiliation.
10. Recommendation: 4 weeks of focused work on the vertical slice, the ARM measurement, the token cut, and the why-attribution. Skip LoRA fine-tuning for this round.

---

## Top 10 things to do next

| # | Action | Effort (h) | Expected judging impact |
|---|---|---|---|
| 1 | Confirm the Round 2 deadline, format and judging criteria on the portal and with the organisers. Write them into the plan. | 0.5 | High. A missed date or wrong format is fatal. |
| 2 | Build the vertical slice: synthetic or CARLA CAN with injected faults → DBC decode (cantools) → SQLite store → five tool families → 1–2B model → local UI. | 30 | High. This is the end-to-end demo. |
| 3 | Measure on a real Pi 5 (2 GB or cgroup-capped to 2 GiB), 2 threads, Q4_K_M vs Q8_0, 44-token prompt and 47-token output. Record prefill and decode separately. | 6 | High. ARM latency is an explicit brief criterion and is currently unmeasured. |
| 4 | Cut output tokens: jump-forward forced JSON keys, prompt-prefix caching, rules-first for exact matches. Target ≤15 sampled tokens. | 8 | High. Decode is about 75% of the 1.74 s x86 latency. |
| 5 | Replace the 9-of-200 misroutes with an embedding-kNN or SetFit router trained on the gold paraphrases (8–16 per class). Keep rules as fallback. | 6 | Medium–high. Tool selection caps accuracy at about 92–95%. |
| 6 | Build the "why" family: decompose a range change into temperature, HVAC and speed terms in code (regression or Shapley on rollups). Model explains only. | 10 | High. Covers the "explain causes" criterion. |
| 7 | Build the pre-event buffer demo: full-rate frames before an overheating warning, with a scripted replay. | 6 | Medium. A visible demo moment. |
| 8 | Measure offline TTS (Matcha on Sherpa-ONNX, or Piper) RTF on the Pi 5 before committing. | 4 | Medium. Voice is a strong UI signal for judges. |
| 9 | Show the safety and privacy proof: listen-only SocketCAN config, no CAP_NET_RAW, netns with no outbound route, pseudonymised VIN, encrypted store. Map to DPDP sections. | 4 | Medium–high. Privacy and security is a criterion. |
| 10 | Make the 10 slides, a 2–3 min demo video, and an architecture diagram. Align the PPO/PPI angle without claiming affiliation. | 8 | High. Presentation and impact criteria. |

Do not start LoRA fine-tuning this round (estimated 20+ h, high risk, weak evidence for small models; see section 3).

---

## 1. Prototype scope and datasets

### 1.1 Competition constraints (what is verified)
- Round 1 was a one-slide PDF; Round 2 is a 10-slide deck in the Season 2 and Season 3 formats [S3].
- Season 4 registration closed 23 Oct 2026, and the listed event runs to 30 Mar 2027 [S1]. This differs from the brief's Round 2 window of 14 Nov – 13 Dec 2026. **UNVERIFIED** which applies to Round 2.
- PPO: "National Finalists may receive PPO opportunities." PPI: "Round 2 selected teams may receive PPI opportunities." No terms given [S1].

### 1.2 Candidate end-to-end demo
Recommended architecture for the demo (matches repo §3.1 [repo docs/case5-research-plan]):
- Data: CARLA 0.9.15 (released 10 Nov 2023) [S39] or a synthetic generator with injected faults (battery temperature ramp, range decline, ADAS disengagement, overheating alerts). Repo §8 proposes CARLA → cantools → vcan → candump log (**UNVERIFIED** end-to-end).
- Transport: SocketCAN vcan replay. The capture process is listen-only (no transmit rights).
- Store: SQLite (lighter, proven on ARM) for the demo; DuckDB only if benchmarked on ARM first (repo §7.2, **UNVERIFIED** on ARM64 performance).
- Signal names: VSS names via Eclipse KUKSA databroker (gRPC, read/subscribe, VSS-conformant) [S38]. Mention it as the public-facing signal catalogue; do not claim it runs in the car.
- Model: MiniCPM5-1B Q4_K_M or Qwen3-0.6B (repo results). Rules first, then one constrained call.
- UI: local web page plus offline TTS.
- Proof of no cloud: run the demo in a network namespace with no outbound route. Show the command output on slide 9.

### 1.3 Public datasets (licence and signal coverage)

| Dataset | Licence (as found) | Range | SoC | Battery temp | Use |
|---|---|---|---|---|---|
| HCRL car-hacking (Korea Univ.) [S15] | Not stated on the page; public for research, cite Song et al. 2020 | No | No | No | CAN attack patterns for the IDS or anomaly demo |
| HCRL CAN-FD intrusion [S16] | Not stated on the IEEE DataPort page | No | No | No | CAN-FD intrusion examples |
| ORNL ROAD [S17][S18] | Check the Zenodo record licence field (not found in search) | No | No | No | Real CAN from one dynamometer vehicle with attacks |
| VED, Ann Arbor, 383 cars [S19] | Repo has a LICENSE heading; name not shown in search. Do not assume CC BY 4.0 | Fuel and energy, speed, aux power (GPS) | No | No | Energy and speed vs temperature-free trip data; realistic trips |
| comma2k19 [S20] | HF metadata says MIT; GitHub licence not confirmed (**UNVERIFIED**) | Speed (highway) | No | No | Speed profile realism |
| CAN-QA benchmark data [S21] | Check repo licence | — | — | — | Reference only (IDS QA) |

Gap: no open dataset verified here carries both range and SoC and battery temperature. The demo therefore needs simulation or synthetic data, which is the honest route. The team should say so on slide 4.

### 1.4 Demo impact ranking (judging view)
1. Live voice question on the Pi, answer in under 2 s, with the query and coverage shown. Highest impact.
2. Pre-event replay ("what happened before the overheating warning").
3. "Why did range drop?" with a cause breakdown chart (code-computed).
4. Service-engineer PDF export.

**Recommendation:** build 1–3 and keep 4 as stretch. A 2–3 min video is the safe fallback if the live Pi demo fails on the day.

---

## 2. ARM measurements and the 2 s budget

### 2.1 Published numbers
- Arm's llama-roofline page (llama.cpp commit 836d571, GCC 12.2, 2 GB Pi 5, `llama-bench -t 1,2,3,4 -p 512 -n 128 -r 5`) reports, for a model labelled "qwen2 1B Q4_0" (the file name is a 0.5B instruct GGUF, so the label is inconsistent): prefill 173.68 t/s and decode 33.84 t/s at 2 threads; prefill 289.92 t/s and decode 27.28 t/s at 4 threads [S4]. Fitted bandwidth 11.82 GB/s [S4]. Treat the model label as **UNVERIFIED**.
- A search summary also quoted Qwen2.5-1.5B Q4_0 at about 12.4 t/s decode and 83 t/s prefill on Pi 5 [S4 summary]. **UNVERIFIED**: the fetched page does not show these values.
- Community and community-run numbers put 1B Q4_K_M at roughly 6–8 t/s and Q8_0 at 4–6 t/s decode on Pi 5 [search summary, no primary URL, **UNVERIFIED**]. Repo §2 and PROPOSAL cite 5–15 t/s for 1–1.5B models [repo docs/PROPOSAL.md; arXiv 2511.07425 [S12]].
- The repo x86 proxy (Ryzen AI 7 350, 2 cores) decodes MiniCPM5-1B Q8_0 in 1.34 s for 47 tokens, about 35 t/s, and prefills 44 tokens in 0.374 s [repo results/ryzen-prefill.md].

### 2.2 KleidiAI and A76 features
- Cortex-A76 is an Armv8.2-A core [S9]. Wikipedia cites "ARMv8.4-A's dot product instructions" [S9], so the dotprod version attribution conflicts across sources. Treat dotprod as present (A76 has it per the GCC patch in search) and the version as **UNVERIFIED**.
- i8mm: no fetched source lists it for A76. Wikipedia's feature list for A76 does not mention i8mm [S9]. The Arm i8mm article benchmarks Neoverse-N2 with Q6_K, not A76 [S5]. Conclusion: **A76 most likely has no i8mm**; confirm via `ID_AA64ISAR1_EL1.I8MM` on the target board (**UNVERIFIED**; Arm Armv8.6 mandate is from search summary of the Arm ARM, not fetched).
- KleidiAI kernel priority is SME2 → I8MM → DotProd [S11]. On A76 the DotProd path applies, so do not expect an i8mm-style gain. Arm's 10× Cortex-A76 claim is a vendor claim without a llama.cpp breakdown [S10].

### 2.3 Raspberry Pi AI HAT+ 2 (Hailo-10H)
- $130, 8 GB onboard RAM, launch models 1–1.5B (DeepSeek-R1-Distill, Llama3.2 1B, Qwen2.5-Coder, Qwen2.5-Instruct, Qwen2) [S6].
- Decode speeds from reviews: about 6.5 t/s on a translation run [S7]. Jeff Geerling found the Pi CPU beats the Hailo except on one model [S8].
- Raspberry Pi's own page does **not** give prefill numbers (it gives TOPS only) [S6]. A search summary claimed 39 ms (Pi CPU) vs 320 ms (Hailo) for 96 prefill tokens. **UNVERIFIED**; contradicted by the fetched page. Do not cite it.
- Verdict: the HAT adds 8 GB of model memory but does not beat the Pi 5 CPU for decode on the evidence found. It does not help our 2 GB budget, which is the brief's limit.

### 2.4 Can we hit 2 s on 2 A76 cores? (ESTIMATE)
Inputs: prefill 44 tokens; output 47 tokens; fitted bandwidth 11.82 GB/s [S4]; 1B Q8_0 ≈ 1.15 GB (ESTIMATE from 1.08B params); 1B Q4_K_M ≈ 0.65 GB (repo estimate, §5).

- Decode upper bound (bandwidth roofline): Q8 ≈ 10 t/s; Q4 ≈ 18 t/s.
- Decode of 47 tokens: Q8 ≈ 4.7 s; Q4 ≈ 2.6 s. Both miss 2 s.
- Prefill: 44 tokens at ~170 t/s ≈ 0.25 s (measured on the 0.5B-labelled model, so ESTIMATE).
- Cross-check vs x86 proxy: Pi decode is about 3.5× slower than the Ryzen decode for Q8 (ESTIMATE), giving about 4.7 s for 47 tokens.

With jump-forward decoding (say 15 sampled tokens; keys and punctuation forced):
- Q4, 15 tokens ≈ 0.8 s decode + 0.25 s prefill ≈ 1.1 s.
- Q8, 15 tokens ≈ 1.5 s decode + 0.4 s prefill ≈ 1.9 s.

Roofline ignores overheads, so these are optimistic. **Conclusion:** the 2 s target is reachable only with Q4_K_M, forced keys, and ≤15 sampled tokens, and only for the common query families. Keep the rules path for exact matches (no model call). Measure before claiming it.

### 2.5 What to cut
1. Jump-forward forced JSON keys (LMSYS CFSM [repo cites LMSYS blog; not re-fetched]).
2. Prompt-prefix KV cache.
3. Rules-first for exact or templated questions.
4. Q4_K_M over Q8_0 if accuracy holds (repo: MiniCPM5-1B Q4 77.5% vs Q8 83.5% on GPU, so the accuracy cost is about 6 points, a real trade-off).
5. Drop PQ2_0 CPU builds (repo §4.4 reports a CPU crash).

**Recommendation:** measure on a Pi 5 with the 47-token output (row 3 in the table above) and report p50 and p95. Then present Q4_K_M with forced keys as the target configuration.

---

## 3. Accuracy upgrades

### 3.1 Router and classifier
- SetFit: fine-tunes a sentence transformer on 8–16 labelled examples per class, then fits a head; the Hugging Face blog reports it beats PERFECT, ADAPET and fine-tuned vanilla transformers at 8 examples per class [S22]. The paper's per-dataset accuracy table was not fetched (**UNVERIFIED** exact numbers).
- Embedding + kNN: cheap and deterministic. Expect the same few-shot behaviour; **UNVERIFIED** on our data.
- Tool reduction: "Less is More" (DATE 2025) selects a per-query tool subset before the model call and reports up to 70% lower execution time and up to 40% lower power on edge hardware [S27]. This supports per-family tool sets, which the repo's five-family design already has.
- Our own numbers: rules misroute 9 of 200 (repo §3.2) or 4 of 50 on the CPU proxy (speaker notes). Tool selection is capped near 92–95% until fixed.

**Recommendation:** SetFit (or a small sentence-embedding kNN) trained on the gold paraphrases. Measure accuracy on a held-out paraphrase split, not on the same 200 questions. This is cheap (about 6 h) and removes the routing cap.

### 3.2 LoRA fine-tuning of 0.5–1B for tool calling
- APIGen (Salesforce): 60,000 verified function-calling examples across 3,673 APIs in 21 categories, released as xlam-function-calling-60k [S23]. The xLAM-1B model ranked 24th on BFCL on 15 Jun 2024 [S23]. Snapshot is old.
- Hammer (ICLR 2025): Hammer-1.5B scored 73.04 overall on the BFCL snapshot of 20 Sep 2024; no 0.5B variant was found [S24].
- TinyLLM (arXiv 2511.22138): sub-1B models score markedly below 1–3B models on BFCL (up to 65.74% for the best 1–3B hybrid) [S25].
- BFCL leaderboard: a secondary blog reports Llama-3.2-1B-Instruct at 10.82 on BFCL v4 (**UNVERIFIED**, not checked on the leaderboard) [S26].
- MiniCPM5-1B: no BFCL score found (**UNVERIFIED**).
- Licence: APIGen dataset licence not checked (**UNVERIFIED**). Do not train on it without checking.

**Recommendation:** do not run LoRA this round. Generating our own synthetic paraphrases from the gold tool calls is cheaper and matches our benchmark. Revisit after the demo.

### 3.3 Signal-name retrieval
- Repo idea: an enum of signal names plus per-signal descriptions, with a retrieval step that lists only signals present in the store (repo §12.2 item 3).
- Ties to VSS names via KUKSA [S38], which makes the catalogue standard and auditable.
- Recommendation: do this with the router. It removes most wrong-signal errors that repo §4.3 notes.

### 3.4 Multi-step questions ("why did range drop?")
- Split into two steps in code: (a) a deterministic decomposition (section 4), (b) a single tool call that names the decomposition family. The model never does arithmetic.
- Recommendation: treat multi-step questions as a fixed plan with at most two tool calls, not free agentic loops. This also bounds latency.

---

## 4. Cause attribution for "why" questions

### 4.1 Sourced physics (effect sizes)
- AAA (Feb 2019, five EVs: BMW i3, Chevy Bolt, Nissan Leaf, Tesla Model S, VW e-Golf) [S14]:
  - At 20 °F with cabin heater: about **41%** average range loss. BMW i3 about 50%, Nissan Leaf about 31%.
  - At 20 °F without heater: about **12%** loss.
  - At 95 °F with air-conditioning: about **17%** loss.
  - Tesla disputed the figures (Tesla's claim as reported by a secondary source) [S14 summary].
- Geotab (5.2 million trips, 4,200 BEVs) [S13]:
  - Peak efficiency at about 70 °F (21.5 °C), with true range about 115% of rated (one Geotab article says 15% better on average; the two figures conflict, **UNVERIFIED** which is right).
  - At −15 °C, EVs drop to about 54% of rated range [S13 summary].
  - Auxiliary (heating or cooling) load is the main cause; battery chemistry matters less [S13].
- Implication for our demo: model the energy-per-km vs ambient temperature curve, then attribute the residual to HVAC and speed terms. Use AAA and Geotab only as external sanity checks, not as fitted parameters.

### 4.2 Methods
- **Regression decomposition**: linear or log-linear model of energy per km on temperature bins, HVAC kWh, speed bin and driving style. Contributions are coefficient × change. Interpretable and cheap. Recommended first.
- **Shapley values on rollups**: attribute a change across a small number of factors (≤6) exactly. Standard method (**UNVERIFIED** citation in this pass; use SHAP papers from the team's references).
- **Counterfactuals**: rerun the fitted model with one factor held at its baseline. Easy to explain on a slide.
- Known confounders to state on the slide: battery degradation (repo's day-7 trend), temperature and HVAC correlation, and rollup smoothing.

**Recommendation:** regression decomposition plus counterfactuals on the 1-minute rollups; present the top three terms with their share of the change. Quote AAA and Geotab only as context on slide 7.

---

## 5. Safety and security (for the deck)

### 5.1 Standards (what they say, from sources found)
- **ISO 26262**: Part 6 Annex D is an informative annex on freedom from interference (FFI) between software elements [S30]. Part 9 clause 7 covers dependent failure analysis (cascading and common-cause failures) [S29]. The exida explainer notes that FFI means no cascading failure violates a safety goal [S29]. The standard text is paywalled; cite the clause titles only.
- **UNECE R155 and R156**: R155 requires a cybersecurity management system (CSMS) tied to type approval; R156 requires a software update management system (SUMS) [S28]. ISO 24089 is named as the R156 practice guide by a secondary source (**UNVERIFIED** against the regulation).
- **ISO/SAE 21434**: process standard for threat analysis (TARA) across the lifecycle [S28]. The source notes ISO lists it as "to be revised": check the edition.

### 5.2 DPDP Act 2023 and Rules 2025 (India)
- Rules notified 13 Nov 2025; phased rollout with the final phase effective 13 May 2027 [S31].
- Verifiable parental consent for children under 18; exemptions exist for certain purposes, such as location tracking for a child's protection [S31].
- Breaches reported to the Data Protection Board within 72 hours [S31].
- Data localisation categories are pending (**UNVERIFIED** list) [S31].
- "Sensitive personal data" is not defined in the sources found (**UNVERIFIED**). Do not claim a category.

### 5.3 What a student prototype can credibly show
- A listen-only SocketCAN tap: no CAP_NET_RAW, no write path. Show the capability check output.
- The AI process has no route to safety ECUs (separate process and user, no IPC write path). Say it is an argument by design, not certified FFI.
- No outbound network: netns test with no default route; show the failed curl.
- Pseudonymised VIN and driver ID; location rounded before storage; encryption at rest (LUKS or dm-crypt). The encryption cost on Pi is **UNMEASURED** (repo §9).
- Map each control to the DPDP purpose limitation and breach clauses on one slide.

**Recommendation:** say "isolated by design, not certified", show the three tests above, and cite the standards by clause title only.

---

## 6. Competitive landscape (refreshed 2026-11-20)

| Player | What is public (2026) | Offline? | Where our gap claim stands |
|---|---|---|---|
| Cerence CaLLM Edge | Showcased at CES 2026 on several chipsets, Arm partner, 4-bit embedded SLM sized for head units [S32] | Claimed (vendor) | "On-device LLM" is not our gap. Our gap is grounded numbers with query trace. Holds. |
| Mercedes MBUX | Gemini via Google Cloud Automotive AI Agent, first in CLA [S33]; Liquid AI partnership (Apr 2026) to embed parts of the voice stack, first deployment targeted H2 2026 [S33] | Partly (on-device push) | Mercedes is cloud-first for Gemini. Holds for a grounded offline history tool. |
| BMW | **Not researched in this pass** (UNVERIFIED) | — | Check before claiming. |
| SoundHound OASYS Edge | Embedded LLM voice agents, deployment late 2026, NVIDIA DRIVE AGX Orin demo at GTC 2026 [S34] | Vendor claims | "Offline agent" is not our gap. Holds only on number grounding. |
| Qualcomm Cockpit Elite | LG AI Cabin runs VLM and LLM on Cockpit Elite locally [S35]; Qualcomm messaging mixes on-device and cloud [S35] | Yes (LG claim) | Platform, not a product for history questions. Holds. |
| Tata Elxsi | DevStudio.ai (5 Mar 2026): multi-agent GenAI for software engineering, not in-car [S36]; AVENIR SDV suite and Autolink partnership (CES 2026) [S36]; JNEXT with JSW Motors (Apr 2026) [S36] | — | Not a competitor for in-car Q&A. Cite as context only. |
| CAN-QA (arXiv 2604.24935) | 33,128 QA pairs from CAN windows for intrusion detection; finds weak temporal and multi-condition reasoning [S21] | Not a product | Benchmark for IDS QA, not history Q&A. Does not close our gap. |

**Where the gap claim still holds:** "An offline in-vehicle assistant where every number is traced to a deterministic query over the vehicle's own logged history, with coverage shown and a faithfulness check." No cited vendor shows this pattern. Vendors make "offline LLM" claims, so drop that as a differentiator. Use "trace every number" instead.

**Where it does not hold:** "first offline in-car LLM" and "first LLM over vehicle history" (both claimed by vendors or implied by research). Avoid both.

---

## 7. The 10-slide deck

Mapped to the brief's Expected Output list and the criteria (judging-panel criteria from the portal may differ; check [S1]).

| Slide | Content | Brief expected output / criterion |
|---|---|---|
| 1 | Title, team, one-line problem and our answer | Presentation quality |
| 2 | Problem and users: driver, service engineer, fleet, validation team | Innovation and practicality |
| 3 | High-level architecture (diagram), data path, safety boundary | High-level architecture; architecture completeness |
| 4 | Data collection strategy: CAN/CAN-FD, SOME/IP, VHAL, QNX logs, ADAS, diagnostics; read-only tap; simulation with injected faults and why (no public dataset has SoC and battery temp) | Data collection strategy; data integration |
| 5 | SLM selection rationale: model table (size, quant, measured accuracy and latency on ARM and x86 proxy), why ≤2B | SLM selection rationale; AI capability; edge performance |
| 6 | Search and retrieval workflow: router → constrained call → validator → SQL → checked explanation; the worked example | Search and analytics |
| 7 | Cause attribution ("why did range drop?") with the decomposition chart and AAA/Geotab context | Search and analytics (explain causes) |
| 8 | Historical storage: raw 1–3 days, rollups for weeks, pre-event buffer; sizing arithmetic (repo §7.1) | Historical storage |
| 9 | Edge deployment (Pi 5 2 GB, 2 threads, latency p50/p95, memory), safety and privacy proof (three tests) | Edge deployment; privacy and security |
| 10 | User interaction design (voice and chat, coverage line, query shown) and roadmap | User interaction design; innovation |

Alternative if the organisers want a roadmap slide: fold slide 2 into slide 1 and use the freed slot for an implementation roadmap, which the Season 3 brief asked for [S3].

### Multimedia
- Demo video: 2–3 minutes, one real voice question on the Pi, one "why" question, one pre-event replay. The brief's video length is **UNVERIFIED**.
- Architecture diagram: one slide, exported as a vector image.
- Live link: an offline demo cannot be a cloud link. Offer a recorded demo plus the repo link, with the private repo shared to organisers only if they request it (privacy and IP rules in the Round 1 notes apply).
- Test the live Pi demo the day before. Keep the video as fallback.

---

## 8. PPO and PPI angle

- What Tata Elxsi automotive teams value (from public items): SDV architectures (AVENIR) [S36], ASPICE-aligned engineering tools (DevStudio.ai) [S36], and OEM partnerships (JNEXT with JSW Motors) [S36]. So the deck should show ASPICE-style traceability (requirements → tests), SDV-friendly interfaces (VSS and KUKSA), and an OEM-ready safety boundary.
- Align without claiming affiliation: name the public standards (ISO 26262, 21434, R155/R156, VSS, KUKSA), not Tata Elxsi products, unless the organisers provide the connection. Do not write "built on AVENIR" or "for JSW".
- The PPO and PPI are listed as opportunities [S1]. No terms are published.

---

## Sources

All checked 2026-11-20 unless marked.

- [S1] gradpartners and HireToday listing, Tata Elxsi TELIPORT Season 4 (judging criteria, dates, PPO/PPI wording): https://www.hiretoday.in/competitiondetails/40000213 ; https://gradpartners.in/e/Tata-Elxsi-TELIPORT-Season-4-347
- [S2] Unstop listing (fetch returned no programme details): https://unstop.com/hackathons/tata-elxsi-teliport-tata-elxsi-limited-768116
- [S3] Season 3 timeline and Round 2 format (search summary): https://frontlinesmedia.in/?p=45831 ; https://awheccgtpcell.blogspot.com/2026/01/tata-elxsi-teliport-season-3-in.html
- [S4] Arm learning path, llama-roofline Raspberry Pi 5 sweep: https://learn.arm.com/learning-paths/cross-platform/llm-decode-roofline/threads-and-size/
- [S5] Arm blog, optimize llama.cpp with i8mm (Neoverse-N2, Q6_K): https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/optimize-llama-cpp-with-arm-i8mm-instruction
- [S6] Raspberry Pi, AI HAT+ 2 launch: https://www.raspberrypi.com/news/introducing-the-raspberry-pi-ai-hat-plus-2-generative-ai-on-raspberry-pi-5/
- [S7] CNX Software, AI HAT+ 2 review (search summary): https://www.cnx-software.com/2026/01/20/raspberry-pi-ai-hat-2-review-a-40-tops-ai-accelerator-tested-with-computer-vision-llm-and-vlm-workloads/
- [S8] Jeff Geerling, AI HAT+ 2 (search summary): https://jeffgeerling.com/blog/2026/raspberry-pi-ai-hat-2
- [S9] Wikipedia, ARM Cortex-A76: https://en.wikipedia.org/wiki/ARM_Cortex-A76
- [S10] Arm KleidiAI page (vendor claim): https://arm.com/markets/artificial-intelligence/software/kleidi
- [S11] Arm learning path, KleidiAI in llama.cpp (kernel priority, search summary): https://learn.arm.com/learning-paths/mobile-graphics-and-gaming/performance_llama_cpp_sme2/kleidiai_integration/
- [S12] arXiv 2511.07425, LLM inference on single-board computers (search summary): https://arxiv.org/html/2511.07425v1
- [S13] Geotab, temperature and speed impact on EV range: https://www.geotab.com/uk/blog/temperature-speed-and-ev/ ; https://www.geotab.com/blog/ev-range
- [S14] AAA newsroom, cold weather and EV range (Feb 2019): https://newsroom.aaa.com/2019/02/cold-weather-reduces-electric-vehicle-range/
- [S15] HCRL car-hacking dataset page: https://sites.google.com/hksecurity.net/hcrl/Datasets/car-hacking-dataset
- [S16] IEEE DataPort, CAN-FD intrusion dataset: https://ieee-dataport.org/documents/can-fd-intrusion-dataset
- [S17] ROAD dataset, Zenodo record: https://zenodo.org/records/10462796
- [S18] ORNL, ROAD dataset publication: https://www.ornl.gov/publication/comprehensive-guide-can-ids-data-and-introduction-road-dataset
- [S19] VED paper and repo: https://arxiv.org/pdf/1905.02081 ; https://github.com/gsoh/VED
- [S20] comma2k19 dataset card and paper: https://huggingface.co/datasets/commaai/comma2k19 ; https://arxiv.org/abs/1812.05752
- [S21] CAN-QA, arXiv 2604.24935: https://arxiv.org/abs/2604.24935
- [S22] Hugging Face blog, SetFit: https://huggingface.co/blog/setfit
- [S23] APIGen, arXiv 2406.18518: https://arxiv.org/pdf/2406.18518
- [S24] Hammer, arXiv 2410.04587: https://arxiv.org/html/2410.04587v2
- [S25] TinyLLM, arXiv 2511.22138: https://arxiv.org/html/2511.22138v1
- [S26] Berkeley Function-Calling Leaderboard: https://gorilla.cs.berkeley.edu/leaderboard
- [S27] Less is More, arXiv 2411.15399 (DATE 2025): https://arxiv.org/abs/2411.15399
- [S28] UL, UNECE automotive cybersecurity requirements (secondary): https://www.ul.com/sis/resources/unece-automotive-cybersecurity-compliance-requirements ; Keyfactor, ISO/SAE 21434: https://www.keyfactor.com/compliance-hub/iso-sae-21434/
- [S29] exida, ISO 26262 independence and related terms: https://www.exida.com/Blog/iso-26262-independence-and-related-terms
- [S30] ISO 26262-6:2011 (standard catalogue): https://standards.iteh.ai/catalog/standards/iso/e45bb0df-0938-40e2-8998-94210c6837da/iso-26262-6-2011
- [S31] DPDP Rules 2025 summaries: https://www.india-briefing.com/news/dpdp-rules-2025-india-data-protection-law-compliance-40769.html ; https://www.khaitanco.com/sites/default/files/2025-11/ERGO%20-%20Digital%20Personal%20%20Data%20Protection%20Rules%20-%2015%20November%202025.pdf
- [S32] Cerence, CaLLM Edge (CES 2026 coverage, search summary): https://www.barchart.com/story/news/36688982/cerence-ai-set-to-showcase-agentic-ai-and-llm-powered-innovations-at-ces-2026 ; https://investors.cerence.com/news-events/press-releases/detail/114/cerence-introduces-pioneering-embedded-small-language-model-purpose-built-for-automotive
- [S33] Mercedes and Google, MBUX Gemini (search summaries): https://www.rdworldonline.com/mercedes-shifts-from-voice-commands-to-agentic-copilots/ ; https://group.mercedes-benz.com/technology/innovation/collaboration/ai-powered-conversational-search.html ; https://electriccarsreport.com/2026/04/mercedes-benz-partners-with-liquid-ai-to-power-next-gen-in-car-intelligence/
- [S34] SoundHound, GTC 2026 edge stack and OASYS Edge (press releases): https://www.globenewswire.com/news-release/2026/03/16/3256358/0/en/SoundHound-AI-Unveils-World-s-First-Multimodal-Agentic-AI-Completely-on-the-Edge-at-NVIDIA-GTC-2026.html ; https://finviz.com/news/395246/soundhound-ai-introduces-oasys-edge-bringing-fully-embedded-agentic-voice-ai-to-vehicles-and-smart-devices
- [S35] Qualcomm Cockpit Elite and LG AI Cabin (search summaries): https://futurumgroup.com/insights/qualcomm-unveils-future-of-intelligence-at-ces-2026/ ; https://www.automotiveworld.com/news/lg-partners-with-qualcomm-on-ai-cockpit-platform/
- [S36] Tata Elxsi press releases: DevStudio.ai https://www.tataelxsi.com/news-and-events/press-releases/tata-elxsi-launches-devstudioai-a-multi-agent-aspice-aligned-genai-platform-to-accelerate-automotive-software-engineering ; Autolink CES 2026 https://www.tataelxsi.com/news-and-events/press-releases/ces-2026-autolink-partners-with-tata-elxsi-to-accelerate-software-defined-vehicle-adoption-for-global-oems ; JNEXT https://www.just-auto.com/newsletters/jsw-motors-tata-elxsi-centre
- [S37] sherpa-onnx, Matcha pretrained models (RTF table not retrieved): https://k2-fsa.github.io/sherpa/onnx/tts/pretrained_models/matcha.html
- [S38] Eclipse Velocitas, VAL and KUKSA: https://eclipse.dev/velocitas/docs/concepts/development_model/val/ ; kuksa-databroker repo: https://github.com/eclipse-kuksa/kuksa-databroker
- [S39] CARLA 0.9.15 release note: https://carla.org/2023/11/10/release-0.9.15/
- Team repo (private, `Sachin0496/vehicle-information-slm`, read via gh 2026-11-20): `docs/PROPOSAL.md`, `docs/CASE5_RESEARCH_AND_PLAN.md` (branch `docs/case5-research-plan`, §3–§12), `results/METRICS.md`, `results/ryzen-comparison.md`, `results/ryzen-prefill.md`, `docs/TTS-RESEARCH.md`, `docs/CPU_PROXY.md`, `bench/vehicle_tools.py`.
- Round 1 files (local): `/home/maadhav/Documents/Development/teliport-s4/round1/speaker_notes.txt`, `/home/maadhav/Documents/Development/teliport-s4/round1/submission_notes.md`.

### Not verified in this pass
- Round 2 deadline and format for Season 4 (brief's 14 Nov – 13 Dec 2026 window).
- BMW in-car assistant status (not researched).
- Matcha RTF on Pi.
- Licences of xLAM/APIGen, VED, ROAD, HCRL, comma2k19 (GitHub).
- Hailo-10H prefill figures (conflicting search summary).
- Exact Geotab cold-weather percentages beyond the cited summaries.
- Shapley and SetFit exact accuracy tables (primary papers not fetched).
- A76 i8mm absence (confirm via ID_AA64ISAR1_EL1 on the target).
