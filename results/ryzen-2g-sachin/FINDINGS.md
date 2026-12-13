# Original seven variants: Ryzen CPU rerun

All seven original named variants completed all four arms on the same first 50 synthetic questions. Together with the five additional candidates, this gives 12 variants and 2,400 scored records. Every run used two physical CPU cores, CPU-only inference, 2 GiB of enforced container memory, no swap, a 4,096-token context, and temperature zero. The host is an AMD Ryzen AI 7 350 (x86-64), not ARM. See [the protocol](../../docs/SACHIN_RERUN.md) for pinned model/runtime provenance and reproducibility commands.

## Findings

- **MiniCPM5-1B-Q8_0** achieved 82% answer accuracy with routed constrained decoding (C), a 1.74-second median, and 1,437 MiB peak container memory. It was the fastest variant meeting the proposal's 80% accuracy and sub-two-second median targets in this single pass. Qwen3-0.6B-Q8_0 also met those targets at 82%, 1.99 seconds and 1,201 MiB.
- **MiniCPM5-2B-Q4_K_M** reached 92% accuracy in C at a 3.18-second median. Its container reached the full 2,048 MiB cap (859 memory-limit events), although there were no OOM events or kills. Its memory headroom is limited.
- **Ternary-Bonsai-2-4B-PQ2_0** tied 92% accuracy in C at a 15.71-second median and 1,878 MiB peak memory. Free JSON generation (A) reached 98% at a 5.85-second median, the highest observed accuracy across these runs.
- The source's CPU assertion failure for **Ternary-Bonsai-2-2B-PQ2_0** did not reproduce: all 200 records completed. Hardware, CPU-only runtime packaging and loading behavior differ, so this does not establish the cause of the earlier failure.
- Every model achieved 100% JSON validity and 92% tool selection in C. The unchanged router misroutes four of the 50 questions, imposing a 92% tool-selection ceiling. Stronger models can therefore perform better with free generation.

## Latency and limitations

The [prompt-processing analysis](../ryzen-prefill.md) separates prompt processing from decoding. All 40 routed-tool changes coincide with large prompt reprocessing for LFM2 and the Bonsai 2B/4B variants. For example, median C prompt-processing time was 10.00 seconds for Bonsai 2B Q2 and 11.36 seconds for Bonsai 4B PQ2. The original C prompt changes its system message with the routed tool. A stable system message is a useful separate experiment; this baseline retains the original prompts.

These are sequential, single-pass measurements on 50 synthetic questions, not an ARM emulator or a real vehicle-log evaluation. The source setup did not pin historical model revisions; these are reruns of the same named variants with recorded current revisions, not a claim of historical byte identity. Anonymous loading intentionally charges model weights to the container instead of relying on host-owned file cache. Model file size alone does not predict runtime memory.

See the [complete 12-model comparison](../ryzen-comparison.md), [all-arm summary](summary.md), and [evidence audit](VALIDATION.txt). The audit verified model, runtime and data checksums, question order, recomputed scores and summaries, memory limits, CPU affinity and absence of OOM kills. Original source results and the first five runs are preserved.
