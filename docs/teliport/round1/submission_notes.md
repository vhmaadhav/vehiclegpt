# Submission notes: Teliport S4 Round 1, Case 5 (VehicleGPT)

Prepared 23 Oct 2026. Files in this folder:

- `Maadhav V H_Highest in the Room_KPRIET.pdf`: one page, text-searchable, tagged, fonts embedded, 149 KB.
- `Maadhav V H_Highest in the Room_KPRIET.pptx`: editable source. The speaker notes hold the full explanation and every source.
- `build_slide.py` and `speaker_notes.txt` rebuild both files from the official template.

**Deadline:** the public listings give 24 Oct 2026, 23:59 IST for the Round 1 submission (Unstop, HireToday, gradpartners). The sources disagree on some dates, so confirm on the portal.

## 1. Eligibility and IP checks

| Check | Result | Source (checked 23 Oct 2026) |
|---|---|---|
| Round 1 format | One slide, as a PDF, on one chosen problem statement. **Met.** | unstop.com/hackathons/tata-elxsi-teliport-season-4-…-1767967; hiretoday.in/competitiondetails/40000213 |
| Team size and college | 2–3 members from the same college; cross-college teams not allowed | Same listings |
| All three members at KPRIET | **Supported by the team's own records (revision 4).** The IRIS 27 working notes (vhmaadhav/driftsense-iris27 SETUP.md) list all three at KPR Institute of Engineering and Technology, citing the i4C SEMICON finalists page. The semicon-driftsense repo has commits from all three. Earlier status: **Not verified.** Press reports name a KPR Institute team as SEMICON 2026 runner-up, which fits Sachin's profile. No public source ties Maadhav or Nakul to KPRIET. GitHub bios are empty. **The team must confirm this before submitting.** | kashmirdespatch.com (20 Sep 2026); `gh api users/…` |
| IP | A listing says that on submission the idea "shall become the exclusive property of Tata Elxsi". **The slide gives away the architecture, the benchmark numbers and the Round 2 plan.** It contains no code. | Unstop listing (search summary) |
| Reuse of prior projects or code | **Unknown.** No rule found. The slide cites past results only as track record. No DriftSense, CrisisCrew or PunarGati code or design is part of the proposal. | — |
| Affiliation | The slide claims no Tata Elxsi affiliation, endorsement or product. It names only public Tata Elxsi announcements. | — |

Template use: the cover slide (full-bleed artwork) was removed. Its fields ("Case Study No.", "Team Details") moved into the header of the single content slide, which keeps the template's Teliport and Tata Elxsi logos. The brief's instruction said "remove the second slide"; I kept the content layout because body text over the cover artwork would be hard to read. Swap back if the organisers require the cover layout.

Fonts: the template theme uses Calibri. The PPTX keeps Calibri. The PDF was rendered with Carlito, which has the same metrics as Calibri, so line breaks match. Subsets are embedded.

## 2. Every number on the slide and its source

**Source labels on the slide.** Judges cannot open the private repo, so the slide labels each number with how it was measured (for example "GPU, 200 questions" or "x86, 2 cores, 2 GiB cap, 50 questions"), not with a file name. File paths are kept here and in the speaker notes. Revision 2 (after team feedback) also rewrote the slide in plainer language, added a native bar chart, and traced one real benchmark question end to end.

| Added in revision 2 | Value | Source |
|---|---|---|
| Worked example | question `signal_before_event-000`; model call equal to gold; 1.8634 s (slide: 1.86 s); result 18:25 and 347.46 km | PR #1 `ryzen-2g-sachin/raw/MiniCPM5-1B-Q8_0__cpu2_2g.jsonl`; tool re-run on the seed-42 store |
| Time split | 0.374 s for 44 prompt tokens; 1.343 s for 47 output tokens (slide: 0.37 s, 1.34 s) | PR #1 `results/ryzen-prefill.md` |
| Chart bars | 29.5, 72.0, 83.5, 87.5, 94.5, 95.5 % | `results/summary.md`, GPU, arms R and C |

Repo: `github.com/Sachin0496/vehicle-information-slm` (private). It has one PR: #1 `benchmark/ryzen-2g` by Maadhav, **open, not merged**.

| Slide claim | Value | Source |
|---|---|---|
| Rules alone, GPU, 200 questions | 29.5% correct | `results/summary.md`, GPU, arm R |
| Hybrid arm C, GPU, 200 questions | 72.0% to 95.5% correct | `results/summary.md`, GPU, arm C (Bonsai-1.7B Q1_0 to Ternary-Bonsai-2-4B PQ2_0) |
| Schema validity, arm C | 100% for all 7 models | `results/summary.md` |
| GPU quality ceiling | MiniCPM5-2B Q4_K_M 94.5%; Bonsai-4B PQ2_0 95.5% | `results/summary.md` |
| CPU proxy setup | Ryzen AI 7 350 x86-64; 2 physical cores; 2 GiB container; no swap; 50 questions | PR #1 `results/ryzen-comparison.md` |
| MiniCPM5-1B Q8_0, arm C | 82%; p50 1.737 s (slide: 1.74 s); peak 1,436.6 MiB (slide: 1,437) | same |
| Qwen3-0.6B Q8_0, arm C | 82%; p50 1.985 s (slide: 1.99 s); peak 1,201.2 MiB (slide: 1,201) | same |
| MiniCPM5-2B Q4_K_M, arm C | 92%; p50 3.181 s (slide: 3.18 s); peak 2,048.0 MiB, at the cap, no OOM | same, plus `ryzen-2g-sachin/FINDINGS.md` |
| Router misroutes | 4 of 50; tool choice capped at 92% | PR #1 FINDINGS.md |
| Bonsai-4B free JSON (arm A) | 98% at 5.85 s median | PR #1 FINDINGS.md; `ryzen-2g-sachin/summary.md` (5.855 s) |
| Scale of the work | 12 model variants, 2,400 scored CPU records, checksum audit, 45 unit tests | PR #1 description and VALIDATION.txt |
| Dates | Built 22–23 Oct 2026 | git log (all branches) |
| Storage | raw at 10 Hz ≈ 0.78 GB/day; rollups ≈ 13.8 MB/day (slide: ≈ 14); 6 weeks ≈ 0.58 GB (slide: ≈ 0.6) | `docs/CASE5_RESEARCH_AND_PLAN.md` §7.1 (branch `docs/case5-research-plan`); our estimate |

Rounding never changes a threshold. The slide's "p50 under 2 s" claim rests on 1.737 s and 1.985 s.

### What changed from the brief's evidence section, and why

The prompt's evidence section came from the first CPU run (Sachin's Intel laptop, 2 threads, no memory cap). In that run no configuration met both ≥80% and p50 under 2 s. PR #1 re-ran all seven variants and five new ones under an enforced 2 GiB, 2-core budget on a different host. Two configurations meet both targets there, and peak memory is now measured. The slide uses PR #1 for CPU numbers and labels it. The speaker notes keep the earlier result and say the hosts differ, so the latency gap is not a controlled speed-up. The prompt's "Balanced: Bonsai 2B Q2_0, 2.65 s" is left out: on the capped Ryzen run that model takes 12.09 s, because of prompt reprocessing (`ryzen-prefill.md`). Its prompt risk item "one fork aborts on CPU" is also left out: that failure did not reproduce in PR #1.

"Day-1 scoreboard" framing: as requested, the evidence panel presents these numbers as a first-pass baseline (a floor, not a ceiling). The panel names the gaps we already see (router ceiling, prompt reprocessing) and the Round 2 target (≥90%, p50 < 2 s on ARM). The target is labelled as a target.

Nothing marked UNVERIFIED, rejected or superseded in the corrections log (§11) is used.

## 3. Credentials: who earned each, and the sources

**Revision 4:** at the team's request the slide shows the record as the team's, with no individual names. Both GitHub accounts were checked. The SEMICON Drift-Sense repo (vhmaadhav/semicon-driftsense) has commits from all three members (nakultt is Nakul T), so that result is a team result. CrisisCrew has commits from Sachin0496 and nakultt; iQOO from nakultt and Sachin0496 (plus vhmaadhav's mouna-spike); Caterpillar has repos under both accounts. Snapdragon Multiverse and the Freshworks 1st prize rest on Sachin0496's profile alone. Per-item evidence is in the speaker notes ("OUR TEAM"). The table below is the earlier per-person view.

| Result | Person | Status | Sources |
|---|---|---|---|
| 1st runner-up, Applied Materials track, SEMICON India Hackathon 2026, DriftSense, ₹75,000 | Sachin A S | **Partly verified independently.** Press (20 Sep 2026, copies of one report) says teams from "KPR Institute and VIT Vellore were runners-up". i4c.in names "DriftSense: AI-Powered Navigation-Error Recovery for Wafer Inspection Tools" as the Applied Materials problem statement. Track, rank and amount for Sachin's team come from his profile only. No organiser results page was found. | github.com/Sachin0496 ("Receipts"); github.com/Sachin0496/DriftSense README; kashmirdespatch.com/semicon-india-2026-concludes-…; i4c.in/blogs/semicon-india-hackathon-2026-phase-1-phase-2-update/; semiconindia.org hackathon page (no results listed) |
| 1st prize, Track 1, The Great Agent Hackathon by Freshworks (CrisisCrew) | Sachin A S | **Self-reported.** The profile (updated 1 Oct 2026) says 1st prize. The crisiscrew README (25 Sep 2026) says "Stage 2 finalist in Track 1". The Devfolio page lists no winners. | github.com/Sachin0496; github.com/Sachin0496/crisiscrew; the-great-agent-hackathon.devfolio.co |
| Finalist, Snapdragon Multiverse | Sachin A S | **Self-reported.** No official finalist list found. | github.com/Sachin0496 |
| 2nd prize, Avanzare National Hackathon | Sachin A S | Self-reported. No web trace found. **Notes only.** | github.com/Sachin0496 |
| Finalist, Caterpillar Tech Challenge (top 80 of 7,500+) | Sachin A S | Self-reported. **Notes only.** | github.com/Sachin0496 |
| Finalist, iQOO Hackathon (Chennai) | Sachin A S | Self-reported; the IQOO_Finals repo exists. **Notes only.** | github.com/Sachin0496; github.com/Sachin0496/IQOO_Finals |
| Health-a-thon 2026 Round 1, Maternal & Women's Health (thodar) | Maadhav V H | Participation; no result stated. **Not on the slide.** | local `thodar/README.md` line 7 |
| Schneider Electric Yuva Yodha, Challenge 3, Prototype Round (DT Guardian) | Maadhav V H | Participation; prototype in progress. **Not on the slide.** | local `dt-guardian/README.md` lines 3–4 |
| Built the enforced 2 GiB CPU benchmark and audit | Maadhav V H | Verified (git authorship). **Removed from the slide at the team's request.** | PR #1 commits |
| Built the benchmark harness, 35 tests and GPU results | Sachin A S | Verified (git authorship). **Removed from the slide at the team's request.** | commits e4d9a0d, 33b1a9e |
| Offline on-device AI app (NPU vision + local llama.cpp LLM) | Sachin A S | Verified from the README; the app was not run. Not on the slide. | github.com/Sachin0496/punargati |

The prompt's suggested line "the same team has shipped a calibrated, on-device perception system … and an on-device LLM serving stack" was **not used**. DriftSense is a calibrated SEM registration model, not shown to run on-device, and its team is not shown to be this team. The slide attributes each result to Sachin by name instead. PunarGati runs a local LLM through llama.cpp, which is less than a "serving stack".

## 4. Independent research (checked 23 Oct 2026)

**Verified**
- Round 1 is a single slide in PDF format; Round 2 is a 10-slide PowerPoint; teams have 2–3 members from one college; the IP clause is in the listing. Sources: Unstop and HireToday listings, gradpartners.in.
- DevStudio.ai was launched 5 Mar 2026. It is multi-agent, ASPICE-aligned, and runs on cloud or air-gapped on-premise. Sources: tataelxsi.com press release; just-auto.com.
- Autolink and Tata Elxsi signed an MoU at CES 2026 (7 Jan 2026) covering cockpit apps, ADAS algorithms, middleware and the AVENIR SDV framework. Source: tataelxsi.com press release.
- JSW Motors and Tata Elxsi announced the JNEXT hub in Pune (MoU, 24 Apr 2026), covering the connected vehicle platform, OTA, AI analytics and diagnostics. Source: tataelxsi.com press release.
- Intel and ModelBest showed an on-device LLM agent at Auto Shanghai 2025. It works offline and performs multi-step app actions. Source: newsroom.intel.com. Intel does not name the model, so a MiniCPM link is not confirmed.
- Bosch Engineering and AWS built a hybrid assistant: simple requests on the edge, complex ones in the cloud. Sources: aws.amazon.com guidance; bosch-engineering.com.
- GM is rolling out a Gemini assistant over the air in 2026 (about 4 million MY2022+ vehicles). GM has not disclosed what runs on board. Sources: techcrunch.com (22 Oct 2025); S&P AutoTechInsight (May 2026).

**Final research pass (revision 2)**
- Cerence CaLLM Edge is an embedded small language model that runs fully on Arm chipsets without cloud connectivity (edgeir.com, 6 Jun 2025), shown on several chipsets at CES 2026 (Cerence investor press release). So offline in-car small models already exist. Public material describes voice assistant features, not questions over the car's logged history. The slide's gap claim was narrowed to match.
- CAN-QA (arXiv 2604.24935, ICCCN 2026): 33,128 QA pairs over CAN traffic; LLMs struggle with temporal and multi-condition reasoning. Cited for "the model never reads raw data".
- arXiv 2609.23742 (2026): constrained decoding removes structural failures in small LLMs but leaves a semantic gap. Matches our result (100% valid, wrong-signal errors) and justifies the catalogue validator.
- Jump-forward decoding: the LMSYS compressed-FSM post (5 Feb 2024) and XGrammar (arXiv 2411.15100) append grammar-forced tokens without sampling. Proposed for Round 2; not measured here.
- Raspberry Pi 5: public reports put 1–1.5B models at about 5–15 tokens/s generation (arXiv 2511.07425, Ollama; blog benchmarks). No exact 2-thread, Q8_0, 1B figure was found. Our model writes 47 tokens per call, so output length decides ARM latency. That is why Round 2 targets fewer output tokens.
- No SoundHound in-car offline details found.

**Architecture research (revision 3)**: COVESA VSS + Eclipse KUKSA databroker read-only token scopes (KUKSA user guide; OSTIF audit 2024); SocketCAN listen-only drops transmits (LKML patch, May 2022); QNX Hypervisor for Safety, ASIL D pre-certified per vendor (QNX press release 2026); llama.cpp KleidiAI kernels (learn.arm.com; llama.cpp build docs). All are design choices, not built. The "Not proven yet" panel was removed from the slide at the team's request; its four limits remain in the speaker notes (RISKS AND LIMITS) and in §6 below.

**Not verified, or not found**
- No official judging criteria for Round 1 and no Season 3 winning slides were found. The case brief's evaluation criteria were used as the rubric.
- No public deployment that answers questions over a vehicle's own logged history fully offline was found. The closest items were research prototypes that depend on the cloud (LLM-OBD) and an Arm blog on on-device assistants. The slide calls this "a gap our searches support, not prove".
- No organiser source names the track or the people behind the KPR runner-up team at SEMICON.
- No source covers Season 4 rules on reusing prior code.

## 5. Final checks

| Check | Result |
|---|---|
| One slide; the PDF has one page | Pass (`pdfinfo`: Pages 1) |
| `pdftotext` returns all text, including chart labels, in reading order (title → team → problem → worked example → architecture → results → design → data → risks → Round 2 → track record and fit) | Pass |
| Fonts embedded | Pass (Carlito subsets; Liberation Mono for the JSON; OpenSymbol for bullets) |
| Size ≤ 5 MB | Pass (PDF 149 KB; PPTX about 95 KB) |
| No text below 9 pt | Pass (smallest run is 9 pt; checked in the slide XML) |
| No hidden, white-on-white or background-coloured text | Pass. White text appears only in the table header, on navy. No instructions aimed at graders. |
| PDF metadata | Title, subject and keywords set, and they match the content; PDF is tagged |
| Diagram and chart alt text | Set on the diagram group and the chart (`descr`), and repeated in the speaker notes |
| Numbers match the repo | Pass (table in §2) |
| Credentials attributed per person, with sources | Pass (table in §3) |
| File name | `Maadhav V H_Highest in the Room_KPRIET` (leader's name _ team name _ institute). Change it if the team name changes. |

## 6. Decisions the team still has to make

1. **Team name.** "Highest in the Room" is used without brackets. If it changes, edit `build_slide.py` and the file name, then rebuild.
2. **College check.** Confirm that Maadhav, Sachin and Nakul are all at KPRIET. If not, the team is ineligible (same-college rule).
3. **Prior work.** May the slide mention DriftSense, CrisisCrew and PunarGati? No rule was found. The slide references results only, not code.
4. **IP hand-over.** Submitting gives Tata Elxsi the idea: the architecture, the benchmark results and the Round 2 plan. Decide whether that is acceptable, or remove items, before submitting.
5. **PR #1.** The slide cites PR #1 (open). Merge it, or accept citing an open PR.
6. **Target board.** Choose one: Raspberry Pi 5, an automotive ARM board, QEMU, or Graviton.
7. **"~2 GB".** Host RAM or application budget? Ask the organisers. Our cap covers the application container only.
8. **Nakul T.** Add his role and skills if he wants them on the slide; none were invented.
9. **Unverified credentials.** The Freshworks and Snapdragon credentials rest on Sachin's profile alone. Keep them, or replace them with a verifiable link (an organiser post or certificate).

Rebuild after any edit:

```bash
python3 -m venv /tmp/v && /tmp/v/bin/pip install python-pptx && /tmp/v/bin/python build_slide.py "/home/maadhav/Videos/Teliport S4_Submission Template.pptx" "Maadhav V H_Highest in the Room_KPRIET.pptx" speaker_notes.txt && soffice --headless --convert-to pdf "Maadhav V H_Highest in the Room_KPRIET.pptx"
```

(For identical PDF line breaks, install the Carlito font, which matches Calibri's metrics.)
