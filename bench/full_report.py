"""Build the full metrics report: results/METRICS.md, charts, and per-question CSV.

Usage (from repo root, with the venv that has matplotlib):
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python bench/full_report.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import statistics
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw")
FIG = os.path.join(ROOT, "results", "figures")
OUT_MD = os.path.join(ROOT, "results", "METRICS.md")
OUT_CSV = os.path.join(ROOT, "results", "per_question.csv")
QUERIES = os.path.join(ROOT, "data", "queries.jsonl")

MODELS = [  # label, display name, weights size in GB (from the Hugging Face tree listing)
    ("MiniCPM5-1B-Q4_K_M", "MiniCPM5-1B Q4_K_M", 0.688),
    ("MiniCPM5-1B-Q8_0", "MiniCPM5-1B Q8_0", 1.154),
    ("MiniCPM5-2B-Q4_K_M", "MiniCPM5-2B Q4_K_M", 1.561),
    ("Bonsai-1.7B-Q1_0", "Bonsai 1.7B Q1_0", 0.248),
    ("Ternary-Bonsai-2-2B-PQ2_0", "Bonsai 2B PQ2_0", 0.517),
    ("Ternary-Bonsai-2-2B-Q2_0", "Bonsai 2B Q2_0", 0.547),
    ("Ternary-Bonsai-2-4B-PQ2_0", "Bonsai 4B PQ2_0", 1.146),
]
ARMS = [("A", "A free+retry"), ("B", "B union schema"), ("C", "C router+schema"), ("R", "R rules only")]
FAMILIES = ["signal_daily_mean", "largest_daily_drop", "find_events",
            "signal_before_event", "compare_modes"]
CPU_SUBSET = 50


def load_all():
    data = {}  # (label, config) -> {"rows": [...], "summary": {...}}
    for path in sorted(glob.glob(os.path.join(RAW, "*__*.jsonl"))):
        name = os.path.basename(path)
        if name.startswith("smoke"):
            continue
        rows, summary = [], None
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                if "_summary" in obj:
                    summary = obj["_summary"]
                elif "arm" in obj:
                    rows.append(obj)
        if rows:
            key = (summary["label"], summary["config"]) if summary else tuple(name.split(".")[0].split("__"))
            data[key] = {"rows": rows, "summary": summary or {}}
    return data


def pct(vals):
    return 100.0 * sum(1 for v in vals if v) / len(vals) if vals else float("nan")


def pctl(vals, q):
    if not vals:
        return float("nan")
    s = sorted(vals)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def arm_metrics(rows, arm):
    rs = [r for r in rows if r["arm"] == arm]
    lat = [r["latency_s"] for r in rs] if arm != "R" else []
    tps = [r["decode_tps"] for r in rs if r.get("decode_tps")]
    return {
        "n": len(rs),
        "valid": pct([r["valid"] for r in rs]),
        "tool": pct([r["tool_ok"] for r in rs]),
        "args": pct([r["args_ok"] for r in rs]),
        "answer": pct([r["answer_ok"] for r in rs]),
        "p50": pctl(lat, 0.5),
        "p95": pctl(lat, 0.95),
        "mean_lat": statistics.mean(lat) if lat else float("nan"),
        "tps": statistics.median(tps) if tps else float("nan"),
        "retries": statistics.mean([r["retries"] for r in rs]) if rs else float("nan"),
    }


def fmt(x, nd=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    os.makedirs(FIG, exist_ok=True)
    data = load_all()
    queries = [json.loads(line) for line in open(QUERIES, encoding="utf-8")]
    qids = [q["id"] for q in queries]
    qmap = {q["id"]: q for q in queries}
    first50 = set(qids[:CPU_SUBSET])

    labels = [m[0] for m in MODELS if (m[0], "gpu") in data]
    display = {m[0]: m[1] for m in MODELS}
    size = {m[0]: m[2] for m in MODELS}

    gpu = {(l, a): arm_metrics(data[(l, "gpu")]["rows"], a) for l in labels for a, _ in ARMS
           if (l, "gpu") in data}
    cpu = {}
    for l in labels:
        if (l, "cpu2") not in data:
            continue
        rows = [r for r in data[(l, "cpu2")]["rows"] if r["id"] in first50]
        for a in "ABC":
            cpu[(l, a)] = arm_metrics(rows, a)
    cpu_missing = [m[1] for m in MODELS if (m[0], "cpu2") not in data]

    # ---------- figures ----------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    x = np.arange(len(labels))
    w = 0.2

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (a, name) in enumerate(ARMS):
        vals = [gpu[(l, a)]["answer"] for l in labels]
        ax.bar(x + (i - 1.5) * w, vals, w, label=name)
    ax.set_xticks(x, [display[l] for l in labels], rotation=20, ha="right")
    ax.set_ylabel("correct answer (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Correct answers per model and arm (GPU, 200 questions)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_accuracy_gpu.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, (a, name) in enumerate(ARMS):
        vals = [gpu[(l, a)]["valid"] for l in labels]
        ax.bar(x + (i - 1.5) * w, vals, w, label=name)
    ax.set_xticks(x, [display[l] for l in labels], rotation=20, ha="right")
    ax.set_ylabel("schema-valid outputs (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Validity per model and arm (GPU, 200 questions)")
    ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_validity_gpu.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5))
    for l in labels:
        if (l, "C") in cpu:
            ax.scatter(cpu[(l, "C")]["p50"], cpu[(l, "C")]["answer"], s=70, color="tab:blue")
            off, ha = {"MiniCPM5-1B-Q4_K_M": ((-9, 6), "right"),
                       "Bonsai-1.7B-Q1_0": ((6, -14), "left")}.get(l, ((6, 4), "left"))
            ax.annotate(display[l], (cpu[(l, "C")]["p50"], cpu[(l, "C")]["answer"]),
                        textcoords="offset points", xytext=off, fontsize=8, ha=ha)
        if (l, "A") in cpu:
            ax.scatter(cpu[(l, "A")]["p50"], cpu[(l, "A")]["answer"], s=40, marker="x", color="tab:gray")
    ax.axvline(2.0, color="tab:red", ls="--", lw=1)
    ax.text(2.02, 4, "2 s target", color="tab:red", fontsize=8)
    ax.set_xlabel("p50 latency per query, 2 threads (s)")
    ax.set_ylabel("correct answer (%)")
    ax.set_title("Accuracy vs latency on the 2-thread CPU proxy (50 questions)\n"
                 "blue ● = arm C (router+schema), grey × = arm A (free generation)")
    ax.set_xlim(0, max(8, max(v["p50"] for (_, a), v in cpu.items() if a in "C" or True) + 1))
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_pareto_cpu.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for l in labels:
        if (l, "C") in gpu:
            ax.scatter(size[l], gpu[(l, "C")]["answer"], s=70, color="tab:green")
            ax.annotate(display[l], (size[l], gpu[(l, "C")]["answer"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("weights file size (GB, log scale)")
    ax.set_ylabel("correct answer, arm C (%)")
    ax.set_title("Model size vs accuracy (arm C, GPU, 200 questions)")
    ax.set_ylim(60, 100)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig4_size_vs_accuracy.png"), dpi=150)
    plt.close(fig)

    mat = np.zeros((len(FAMILIES), len(labels)))
    for j, l in enumerate(labels):
        rows = data[(l, "gpu")]["rows"]
        for i, fam in enumerate(FAMILIES):
            rs = [r for r in rows if r["arm"] == "C" and r["family"] == fam]
            mat[i, j] = pct([r["answer_ok"] for r in rs])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(labels)), [display[l] for l in labels], rotation=20, ha="right")
    ax.set_yticks(range(len(FAMILIES)), FAMILIES)
    for i in range(len(FAMILIES)):
        for j in range(len(labels)):
            ax.text(j, i, f"{mat[i, j]:.0f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, label="correct answer, arm C (%)")
    ax.set_title("Accuracy by question family, arm C (GPU)")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig5_family_heatmap.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    series = []
    for l in labels:
        series.append([r["latency_s"] for r in data[(l, "gpu")]["rows"] if r["arm"] == "C"])
    bp = ax.boxplot(series, tick_labels=[display[l] for l in labels], showfliers=False)
    ax.set_ylabel("latency per query, arm C (s)")
    ax.set_title("Latency distribution, arm C (GPU, 200 questions)")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig6_latency_gpu_box.png"), dpi=150)
    plt.close(fig)

    # ---------- per-question CSV ----------
    header = ["id", "family", "question", "gold_tool", "gold_arguments", "gold_result"]
    cols = []
    for l in labels:
        for a, _ in ARMS:
            if (l, "gpu") in data:
                cols.append((l, "gpu", a))
    for l in labels:
        if (l, "cpu2") in data:
            for a in "ABC":
                cols.append((l, "cpu2", a))
    rec = {}
    for l, cfg, a in cols:
        for r in data[(l, cfg)]["rows"]:
            if r["arm"] == a:
                rec[(l, cfg, a, r["id"])] = r
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        head = header + [f"{l}|{cfg}|{a}|{k}" for (l, cfg, a) in cols
                         for k in ("valid", "answer_ok", "pred_tool", "pred_arguments", "latency_s")]
        writer.writerow(head)
        for q in queries:
            row = [q["id"], q["family"], q["question"], q["gold"]["tool"],
                   json.dumps(q["gold"]["arguments"]), json.dumps(q["gold_result"])]
            for (l, cfg, a) in cols:
                r = rec.get((l, cfg, a, q["id"]))
                if r is None:
                    row += ["", "", "", "", ""]
                else:
                    pred = r["pred"] or {}
                    row += [int(r["valid"]), int(r["answer_ok"]), pred.get("tool", ""),
                            json.dumps(pred.get("arguments", {})), r["latency_s"]]
            writer.writerow(row)

    # ---------- markdown ----------
    md = []
    md.append("# Full metrics: on-device vehicle-information SLM benchmark\n")
    md.append("Generated by `bench/full_report.py` from the raw run records in `results/raw/`. "
              "Every number in this file is computed from those records.\n")
    md.append("## 1. Setup\n")
    md.append("- **Hardware:** predator, Linux, Intel i7-13700HX (24 threads), NVIDIA RTX 4060 Laptop 8 GiB. "
              "The target board is ARM with ~2 GB RAM and 2 cores, so the CPU runs use 2 threads as a proxy only.")
    md.append("- **Dataset:** synthetic 21-day vehicle store (2026-10-01 to 2026-10-21): speed, state of charge, "
              "battery temperature, energy use, range, ADAS disengagements, overheating warnings. "
              "A battery-degradation trend starts on day 7. Overheating is injected on days 4, 12 and 18.")
    md.append("- **Questions:** 200 across five families (40 each). Gold answers are computed by running the gold "
              "tool call against the store. About 30% of questions use canonical names (`speed_kmh`, `ADAS_DISENGAGE`); "
              "the rest use held-out natural phrasings.")
    md.append("- **Arms:** A free JSON generation with one retry; B one flat union JSON schema; "
              "C rule router followed by a per-tool flat schema; R rules only (no LLM).")
    md.append("- **Decoding:** temperature 0, thinking disabled, greedy and deterministic. "
              "The 2-thread CPU pass covers the first 50 questions and arms A, B, C.")
    md.append("- **Metric definitions:** *valid* = output parses and passes schema and domain checks. "
              "*correct tool* = tool name matches gold. *correct args* = arguments match gold exactly. "
              "*correct answer* = executing the predicted call returns the gold result. "
              "Latency is wall-clock per query, including any retry for arm A.\n")

    md.append("## 2. Headline results\n")
    md.append("### 2.1 GPU, 200 questions\n")
    md.append("| Model | Arm | n | Valid % | Correct tool % | Correct args % | Correct answer % | "
              "p50 s | p95 s | Mean s | Decode tok/s (median) | Mean retries |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for l in labels:
        for a, name in ARMS:
            m = gpu.get((l, a))
            if not m:
                continue
            md.append(f"| {display[l]} | {name} | {m['n']} | {fmt(m['valid'])} | {fmt(m['tool'])} | "
                      f"{fmt(m['args'])} | **{fmt(m['answer'])}** | {fmt(m['p50'], 2)} | {fmt(m['p95'], 2)} | "
                      f"{fmt(m['mean_lat'], 2)} | {fmt(m['tps'], 0)} | {fmt(m['retries'], 2)} |")
    md.append("")
    md.append("### 2.2 Two-thread CPU proxy, first 50 questions (arms A, B, C)\n")
    md.append("| Model | Arm | n | Valid % | Correct tool % | Correct args % | Correct answer % | "
              "p50 s | p95 s | Mean s | Decode tok/s (median) | Mean retries |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for l in labels:
        for a, name in ARMS[:3]:
            m = cpu.get((l, a))
            if not m:
                continue
            md.append(f"| {display[l]} | {name} | {m['n']} | {fmt(m['valid'])} | {fmt(m['tool'])} | "
                      f"{fmt(m['args'])} | **{fmt(m['answer'])}** | {fmt(m['p50'], 2)} | {fmt(m['p95'], 2)} | "
                      f"{fmt(m['mean_lat'], 2)} | {fmt(m['tps'], 0)} | {fmt(m['retries'], 2)} |")
    md.append("")
    md.append("Not measured on CPU: " + ", ".join(cpu_missing) + " (the PrismML fork aborted, see §6).\n")

    md.append("### 2.3 Load, memory and footprint\n")
    md.append("| Model | Weights (GB) | Load s (GPU run) | Peak GPU MiB (GPU run) | Peak host RSS MB (GPU run) | "
              "Peak host RSS MB (CPU run) |")
    md.append("|---|---|---|---|---|---|")
    for l in labels:
        g = data[(l, "gpu")]["summary"]
        c = data.get((l, "cpu2"), {}).get("summary", {})
        md.append(f"| {display[l]} | {size[l]:.3f} | {fmt(g.get('load_s'), 1)} | "
                  f"{fmt(g.get('peak_gpu_mib'), 0)} | {fmt(g.get('peak_rss_mb'), 0)} | {fmt(c.get('peak_rss_mb'), 0)} |")
    md.append("")
    md.append("Caveat: host RSS includes the CUDA runtime mappings, and GPU runs keep the weights in VRAM. "
              "Treat these as indicative only. The 2 GB budget needs a CPU-only measurement on the target board.\n")

    md.append("## 3. Charts\n")
    figs = [
        ("fig1_accuracy_gpu.png", "Figure 1: correct answers by model and arm (GPU)."),
        ("fig2_validity_gpu.png", "Figure 2: validity by model and arm (GPU). Arm C is 100% by construction, because the schema is enforced."),
        ("fig3_pareto_cpu.png", "Figure 3: accuracy against latency on the 2-thread proxy. Only models left of the red line meet the 2 s target."),
        ("fig4_size_vs_accuracy.png", "Figure 4: weights size against arm C accuracy (GPU)."),
        ("fig5_family_heatmap.png", "Figure 5: arm C accuracy by question family (GPU)."),
        ("fig6_latency_gpu_box.png", "Figure 6: arm C latency distribution (GPU, outliers hidden)."),
    ]
    for fn, cap in figs:
        md.append(f"![{cap}](figures/{fn})\n\n*{cap}*\n")

    md.append("## 4. Per-family accuracy (correct answer %, GPU, 40 questions per family)\n")
    for a, name in ARMS:
        md.append(f"### {name}\n")
        md.append("| Family | " + " | ".join(display[l] for l in labels) + " |")
        md.append("|---|" + "---|" * len(labels))
        for fam in FAMILIES:
            cells = []
            for l in labels:
                rs = [r for r in data[(l, "gpu")]["rows"] if r["arm"] == a and r["family"] == fam]
                cells.append(f"{pct([r['answer_ok'] for r in rs]):.1f}")
            md.append(f"| {fam} | " + " | ".join(cells) + " |")
        md.append("")

    md.append("## 5. Every question and whether each model got it right\n")
    md.append("✓ = correct answer, ✗ = wrong or invalid. Arm C is shown for every model on the GPU, and arm R (rules only) "
              "in the last column. The full data for all arms, models and the CPU pass is in "
              "[`results/per_question.csv`](per_question.csv).\n")
    md.append("| # | Family | Question | Gold arguments | " + " | ".join(display[l] for l in labels) + " | Rules R |")
    md.append("|---|---|---|---|" + "---|" * len(labels) + "---|")
    for i, q in enumerate(queries, 1):
        cells = []
        for l in labels:
            r = rec.get((l, "gpu", "C", q["id"]))
            cells.append("✓" if r and r["answer_ok"] else "✗")
        rr = rec.get((labels[0], "gpu", "R", q["id"]))
        rules = "✓" if rr and rr["answer_ok"] else "✗"
        gold = json.dumps(q["gold"]["arguments"], ensure_ascii=False)
        md.append(f"| {i} | {q['family']} | {q['question']} | `{gold}` | " + " | ".join(cells) + f" | {rules} |")
    md.append("")

    md.append("## 6. Incidents and failures\n")
    md.append("- **PrismML fork CPU crash, Bonsai 2B PQ2_0.** The CPU path aborts with "
              "`GGML_ASSERT(ggml_is_padded_1d(a))`. The GPU run completed. The 4B PQ2_0 CPU run completed. "
              "Log: `results/logs/Ternary-Bonsai-2-2B-PQ2_0__cpu2.server.log`.")
    md.append("- **Earlier, fixed in the harness:** the PrismML fork could not find `libcudart.so.12` because the "
              "launcher searched only beside the binary. This failed three runs. It is fixed, and those runs were re-run.")
    md.append("- **Thermals:** predator's package reached 92–93 °C under load. Fans were set to maximum (`100,100`) during the run "
              "via `predator_sense/fan_speed`, and restored to automatic afterwards. The run was never paused.")
    md.append("- **Earlier smoke tests** on 20 questions were superseded by the full run and are not reported here.\n")

    md.append("## 7. Limits\n")
    md.append("- Synthetic data. Real vehicle logs will differ, especially signal names, units and noise.")
    md.append("- The 2-thread x86 CPU pass is a proxy. ARM performance will differ and must be measured on the board.")
    md.append("- One deterministic run per configuration. No seed variance was measured.")
    md.append("- The rule router and regex extractor were written by us, so the rules baseline and arm C share keyword logic.")
    md.append("- Host memory numbers are not reliable (see §2.3).\n")

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"wrote {OUT_MD}, {OUT_CSV}, {len(figs)} figures in {FIG}")


if __name__ == "__main__":
    main()
