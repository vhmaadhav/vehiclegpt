# Original seven variants on the Ryzen CPU

This repeats Sachin's seven named model/quantization variants under the same
protocol as the five additional configurations in `results/ryzen-2g`:
two physical CPU cores (0,1), two inference/prompt threads, context 4096,
temperature 0, thinking disabled, one slot, no GPU, **2 GiB memory and no swap**.
The original first 50 questions are evaluated in order using A/B/C/R.
Prompts, schemas, validators, scoring and token caps remain unchanged.

| Model variant | Runtime |
|---|---|
| MiniCPM5-1B-Q4_K_M | upstream b11819 |
| MiniCPM5-1B-Q8_0 | upstream b11819 |
| MiniCPM5-2B-Q4_K_M | upstream b11819 |
| Bonsai-1.7B-Q1_0 | PrismML prism-b10787-73bfe6c |
| Ternary-Bonsai-2-2B-PQ2_0 | PrismML prism-b10787-73bfe6c |
| Ternary-Bonsai-2-2B-Q2_0 | upstream b11819 |
| Ternary-Bonsai-2-4B-PQ2_0 | PrismML prism-b10787-73bfe6c |

These runtime assignments match `bench/run_all.sh`. We use the CPU-only Linux x64
release artifacts, rather than loading CUDA libraries on a CPU run. The two
runtime builds both accept `--load-mode none` for copying weights into process
memory, avoiding host file-cache ownership hiding allocations from the cgroup.
The Prism runtime is retained because upstream does not support all custom
Bonsai packings. Cross-family comparisons therefore also differ in runtime.

`bench/sachin_candidates.json` pins the model revisions, SHA-256 values, file
sizes, download URLs and both runtime archives. The original download script uses
mutable `main` URLs without checksums, so these are the same named variants;
byte-for-byte equivalence to Sachin's historical downloads cannot be established
from that script alone. The data, harness source and first-50 order are identical.

The source notes report a CPU assertion for the Bonsai 2B PQ2 packing. Every
variant is still attempted here. A crash or inability to stay within the budget
is a measured deployment outcome, not zero accuracy. Completed records are
flushed; incomplete runs receive no successful completion summary. The memory
cap and original prompts are not relaxed to rescue a failing model.

## Run or resume

```bash
python3 bench/setup_cpu.py --manifest bench/sachin_candidates.json
python3 bench/run_cpu_proxy.py --manifest bench/sachin_candidates.json \
  --outdir results/ryzen-2g-sachin
```

Add `--models LABEL` to select one or more variants. Completed runs are skipped;
recorded failures are skipped unless `--retry-failed` is explicitly supplied.
The command exits nonzero if a selected configuration has a recorded failure,
after attempting the rest of the selected configurations. `--report-only` with
the same `--outdir` regenerates the tables without inference.

Each result includes worker metadata and a host-side Docker inspection record,
so OOM kills can be identified even if the worker cannot save its own metadata.
The temporary benchmark container is removed after inspection. No GPU devices or
external networking are exposed during inference. If an entire container dies,
its exact cgroup peak may be unavailable; its OOM status and configured cap remain
recorded. Do not turn missing memory readings into a measured peak.

Results: `results/ryzen-2g-sachin/summary.md` and `summary.csv`, with raw records,
logs, per-model metadata and failure outcomes alongside them. The earlier five
model measurements and Sachin's original Intel/GPU results remain separate.
These runs measure this Ryzen x86-64 machine, not ARM or a complete 2 GiB OS.
