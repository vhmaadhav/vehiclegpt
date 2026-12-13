#!/usr/bin/env python3
"""Build docs/r2/BASELINE_TABLE.md (or argv[1]) from raw result JSONs; data in scripts/baseline/."""

import json
import math
import re
import statistics
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TypeAlias

Json: TypeAlias = "dict[str, Json] | list[Json] | str | int | float | bool | None"
WT, DATA = Path(__file__).resolve().parents[1], Path(__file__).resolve().parent / "baseline"
# "A" is the committed Stream A copy (issue #4: only committed artifacts feed the table). "B" is the
# external Stream B matched-run root; it is not in the repo, so its sources are listed as missing.
ROOTS = {"WT": WT, "A": WT / "results" / "v4_prod"}
ROOTS["B"] = Path.home() / ".gemini/antigravity/scratch/vehiclegpt-r2-streamb/results"
SHIPPED = "306fed4e52d14714a513a3307d06dad60bd5d8754322708c519b6e37a6ce9bc0"  # MiniCPM5 v2 sha
PI_FLAG = {SHIPPED: "V2-SHIP-DECISION-ON-PI"}  # any other sha: PI-NOT-SHIPPED
# SHIPPED-V4.1-ON-PI is the only deck-eligible Pi flag (issue #4: the shipped system is v4.1).
# SUPERSEDED marks a run kept for history but replaced by a verified rerun (cert616 -> cert616_rerun).
FIRST = "SHIPPED-V4.1-ON-PI SUPERSEDED V2-SHIP-DECISION-ON-PI CONTAMINATED GPU-BF16 SYNTHETIC-OOD PI-NOT-SHIPPED PI-CANDIDATE"
FLAGS = (*FIRST.split(), "NOT-SHIPPED-MODEL", "DEV-SPLIT", "PI")  # display order
# Stated scope of the conflict check: the four docs the issue names, plus the traceability CSV.
SCOPE = ("DECK_OUTLINE_10SLIDES.md", "ANNEXURE_EVIDENCE_PACK.md", "VIDEO_SCRIPT.md", "known-limits.md",
         "ANNEXURE_METRICS_TRACEABILITY.csv")
A_KEYS = ("n", "exact_count", "silent_wrong_count", "abstain_clarify_exact_rate")
CLOCK = "clock MHz median {:.0f} (min {:.0f}, max {:.0f}; {:.0f}% of samples <=1500)"
_loads: Callable[[str], Json] = json.loads  # what json.loads returns, which typeshed calls Any


def get(d: Json, path: str = "") -> Json:  # a missing key gives None
    for key in filter(None, path.split(".")):
        d = d.get(key) if isinstance(d, dict) else None
    return d


def num(d: Json, path: str) -> float:
    if isinstance(v := get(d, path), bool) or not isinstance(v, int | float):
        raise TypeError(path)
    return v  # an int stays an int, so counts print without ".0"


def opt(d: Json, path: str) -> float | None:
    return None if get(d, path) is None else num(d, path)


def each(d: Json, path: str = "") -> list[tuple[str, Json]]:
    if isinstance(v := get(d, path), dict):
        return list(v.items())
    return [(str(i), x) for i, x in enumerate(v)] if isinstance(v, list) else []


@dataclass(frozen=True)
class Row:
    rid: str  # id within its source; ends in the metric name
    flags: tuple[str, ...]
    model: str
    split: str
    n: float | None
    cond: str
    ptr: str
    p50: float | None = None
    p95: float | None = None
    under2s: float | None = None
    k: float | None = None  # exact count, on accuracy rows only
    silent_k: float | None = None
    abstain: str | float | None = None
    hardware: str = ""
    src: str = ""


def wilson(k: float, n: float, z: float = 1.959963984540054) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def passes(d: Json, _s: Json, _p: Path) -> Iterator[Row]:
    t, model, sha = get(d, "telemetry"), str(get(d, "model_name")), get(d, "model_sha256")
    m, lo, hi = opt(t, "clock_mhz_median"), get(t, "clock_mhz_min"), get(t, "clock_mhz_max")
    g, peak, cap = get(t, "governor"), get(t, "memory_peak_mib"), opt(t, "memory_max_bytes")
    tele = ["" if m is None else f"clock MHz median {m:.0f} (min {lo}, max {hi})"]
    tele += [f"governor {g}" if g else "", "" if peak is None else f"cgroup peak {peak} MiB"]
    tele += [f"cap {cap / 2**20:.0f} MiB" if cap else ""]
    cond = "; ".join(filter(None, tele)) or "clock/cgroup not in result JSON"
    stem, audio = Path(str(get(d, "dataset"))).stem, get(d, "audio_source")
    synthetic = "ood_v1" in stem or audio == "synthetic_audio"
    fl = (PI_FLAG.get(str(sha), "PI-NOT-SHIPPED"), *["SYNTHETIC-OOD"] * synthetic)
    dirty = sha == SHIPPED and ("ood_v1" in stem or stem.startswith(("dev", "robust", "aug")))
    acc_fl = (*fl, *["CONTAMINATED"] * dirty)
    for i, p in each(d, "passes"):
        name, n, ptr = str(get(p, "pass_name") or "unaided"), num(p, "n"), f"passes[{i}]"
        head, k = (model, f"{stem}/{name}", n, cond), round(num(p, "call_exact") * n)
        sk = opt(p, "silent_wrong_count")
        yield Row(f"{name}|call_exact", acc_fl, *head, ptr, k=k, silent_k=sk)
        lat = (opt(p, "latency_p50_ms"), opt(p, "latency_p95_ms"), opt(p, "under_2s_rate"))
        yield Row(f"{name}|latency", fl, *head, ptr + ".latency_p50_ms/p95_ms", *lat)


def voice_stream(d: Json, s: Json, _: Path) -> Iterator[Row]:
    t, model, sha = get(d, "telemetry"), str(get(d, "model_name")), get(d, "model_sha256")
    mhz = [num(t, f"clock_mhz_{x}") for x in ("median", "min", "max")] if t else []
    clk = CLOCK.format(*mhz, 100) if mhz else "clock: not recorded"
    asr, fl = str(get(d, "asr_engine")).split()[0], (PI_FLAG.get(str(sha), "PI-NOT-SHIPPED"),)
    cond = f"{clk}; cgroup peak {get(t, 'memory_peak_mib')} MiB; ASR {asr}"
    for pn, p in each(d, "passes"):
        for name, m in each(s, "opts"):  # only the full-TTS row reports p50 and the under-2 s rate
            at, full, split = str(get(m, "at")), name == "e2e_tts", str(get(m, "split")).format(pn)
            p50, p95, u2 = (opt(p, f"{at}_{x}") for x in ("p50_ms", "p95_ms", "under_2s_rate"))
            p50, u2, ptr = (p50, u2, f"{at}_p50/p95_ms") if full else (None, None, f"{at}_p95_ms")
            head = (f"{pn}|{name}|latency", fl, model, split, None, cond, f"passes.{pn}.{ptr}")
            yield Row(*head, p50, p95, u2)


def matched(d: Json, s: Json, path: Path) -> Iterator[Row]:
    model, wl = str(get(d, "model.name")).removesuffix(".gguf"), str(get(d, "workload.file"))
    series, sha = path.parent / str(get(d, "clock_thermal_series.file")), get(d, "model.sha256")
    head, *body = [ln.split(",") for ln in series.read_text(encoding="utf-8").splitlines()]
    cols = [i for i, h in enumerate(head) if h.startswith("cpu") and h.endswith("_khz")]
    mhz = [float(r[i]) / 1000 for r in body for i in cols if i < len(r) and r[i]]
    share = 100 * sum(v <= 1500.5 for v in mhz) / len(mhz)
    ctx = {"clock": CLOCK.format(statistics.median(mhz), min(mhz), max(mhz), share)}
    ctx["gov"] = ",".join(sorted({str(v) for _, v in each(d, "governor")})) or "n/a"
    ctx = {**d, **ctx} if isinstance(d, dict) else ctx
    cond, split = (str(get(s, f"opts.{k}")).format_map(ctx) for k in ("cond", "split"))
    ship = [PI_FLAG.get(str(sha), "PI-NOT-SHIPPED")] * ("PI" in [f for _, f in each(s, "flags")])
    fl = (*ship, *["NOT-SHIPPED-MODEL"] * (sha != SHIPPED))
    n, k, rid = num(d, "accuracy.n"), num(d, "accuracy.exact_n"), f"{get(d, 'tier')}|{model}|{wl}|"
    acc_fl = (*fl, *["CONTAMINATED"] * ("dev" in wl.lower() and sha == SHIPPED))
    head = (rid + "call_exact", acc_fl, model, split, n, cond, "accuracy.exact_n / accuracy.n")
    yield Row(*head, k=k, abstain=str(get(s, "opts.abstain")).format(f"{n - k:.0f}"))
    for ph in ("warm", "all", "cold"):
        t = get(d, f"timing.{ph}")
        tn, c = num(t, "n"), f"{cond}; timeouts {get(t, 'timeouts')}; max {get(t, 'max_ms')} ms"
        lat = (num(t, "p50_ms"), num(t, "p95_ms"), num(t, "n_under_2s") / tn if tn else None)
        head = (f"{rid}latency_{ph}", fl, model, f"{ph} requests of {split}", tn, c, f"timing.{ph}")
        yield Row(*head, *lat)


def stream_a_gpu(d: Json, s: Json, _: Path) -> Iterator[Row]:
    for i, r in each(d, "comparison_rows"):
        split, arm = str(get(r, "split")), str(get(r, "arm"))
        n, k, sk, ab = (opt(r, f) for f in A_KEYS)
        model, fl = f"{str(get(r, 'model'))} [{arm}]", ("DEV-SPLIT",) * (split == "dev_clean")
        notes = filter(None, (get(s, f"opts.{split}"), arm.startswith("base") and "untuned base"))
        cond = "; ".join(["n/a (GPU; no clock/cgroup in row)", *map(str, notes)])
        head = (f"{model}|{split}|call_exact", fl, model, split, n, cond, f"comparison_rows[{i}]")
        yield Row(*head, k=k, silent_k=sk, abstain=ab)


def stream_a_pi(d: Json, s: Json, _: Path) -> Iterator[Row]:
    for j, b in each(d, "pi5_hardware_benchmarks"):
        label, r = str(get(b, "model_label")), get(b, "peak_rss_vmhwm_mib")
        cond = str(get(s, "opts.cond")).format("not recorded" if r is None else f"{r} MiB (VmHWM)")
        for split, x in each(b, "ungated_q4_0"):
            n, k, sk, ab = (opt(x, f) for f in A_KEYS)
            head = (("DEV-SPLIT",) * (split == "dev_clean"), label, split, n, cond)
            ptr = f"pi5_hardware_benchmarks[{j}].ungated_q4_0.{split}"
            yield Row(f"{label}|{split}|call_exact", *head, ptr, k=k, silent_k=sk, abstain=ab)
            lat = (opt(x, "latency_p50_ms"), opt(x, "latency_p95_ms"))
            yield Row(f"{label}|{split}|latency", *head, f"{ptr}.latency_*", *lat)


def b4(d: Json, _s: Json, _p: Path) -> Iterator[Row]:
    x, model, ptr = get(d, "repack_on"), str(get(d, "model_name")), "repack_on.p50_ms / p95_ms"
    head = (model, "warm repack ON, n=10 (phase B4)", num(x, "n"), "telemetry in JSON (repack_on)")
    yield Row("repack_on|latency", (), *head, ptr, num(x, "p50_ms"), num(x, "p95_ms"))


MEMORY_BUG = "memory telemetry INVALID (llama_vmhwm/cgroup measured the bash wrapper; issue #5), not quoted"


def cert616(d: Json, s: Json, _: Path) -> Iterator[Row]:
    """Live Pi 5 4-layer certification of the shipped v4.1 model: pooled cohort plus each split."""
    hw, model = get(d, "hardware"), str(get(d, "model"))
    cond = f"Pi 5 live, cpu0 {num(hw, 'cpu0_mhz'):.0f} MHz, {get(hw, 'vcgencmd_throttled')}; {MEMORY_BUG}"
    blocks = [("cert_616 pooled (blind, N=616)", "cert_616_pooled", get(d, "cert_616_pooled"))]
    blocks += [(f"by_split {sp}", f"by_split.{sp}", v) for sp, v in each(d, "by_split")]
    for label, ptr, block in blocks:
        for layer, lv in each(block):
            if not isinstance(lv, dict) or "exact_count" not in lv:
                continue
            n, k, sk = num(lv, "n"), num(lv, "exact_count"), opt(lv, "silent_wrong_w")
            ab, at = opt(lv, "abstain_clarify_exact_rate"), f"{ptr}.{layer}"
            yield Row(f"{ptr}|{layer}|call_exact", (), model, label, n, cond, at, k=k, silent_k=sk, abstain=ab)
            p50, p95 = opt(lv, "latency_p50_ms"), opt(lv, "latency_p95_ms")
            yield Row(f"{ptr}|{layer}|latency", (), model, label, n, cond, at + ".latency_p50/p95_ms", p50, p95)


def cert616_rerun(d: Json, s: Json, _: Path) -> Iterator[Row]:
    """Live Pi 5 RERUN of the shipped cert with the FIXED telemetry (issue #5 closeout).

    The rerun confirms the shipped certification (blind_cert_200 L3 at 0 wrong accepts with the
    revision_cue rule) and carries the REAL llama-server memory numbers the original cert could
    not measure: every row's condition column states the measured VmHWM / cgroup peak / cap.
    Only the closeout-relevant blocks are tabled here (pooled L3, blind_cert_200 L3, routine L3);
    the full rerun is results/v4_prod/pi5_q4_v4_1_cert616_rerun.json + PI5_V4_1_CERT616_RERUN_REPORT.md.
    """
    hw, model = get(d, "hardware"), str(get(d, "model"))
    cap = num(hw, "cgroup_memory_max") / 1048576.0
    cond = (f"Pi 5 live rerun, cpu0 {num(hw, 'cpu0_mhz'):.0f} MHz, {get(hw, 'vcgencmd_throttled')}; "
            f"llama-server VmHWM {num(hw, 'llama_vmhwm_mib'):.1f} MiB, cgroup peak "
            f"{num(hw, 'cgroup_memory_peak_mib'):.1f} MiB of {cap:.0f} MiB cap, swap max "
            f"{num(hw, 'cgroup_memory_swap_max'):.0f} (real telemetry, issue #5 closeout)")
    wanted = (("cert_616_pooled", "cert_616 pooled (blind, N=616)"),
              ("by_split.blind_cert_200", "by_split blind_cert_200"),
              ("by_split.queries_200_routine", "by_split queries_200_routine"))
    for ptr, label in wanted:
        block = get(d, ptr)
        if not isinstance(block, dict):
            continue
        for layer, lv in each(block):
            if not isinstance(lv, dict) or "exact_count" not in lv:
                continue
            n, k, sk = num(lv, "n"), num(lv, "exact_count"), opt(lv, "silent_wrong_w")
            ab, at = opt(lv, "abstain_clarify_exact_rate"), f"{ptr}.{layer}"
            yield Row(f"{ptr}|{layer}|call_exact", (), model, label, n, cond, at, k=k, silent_k=sk, abstain=ab)
            p50, p95 = opt(lv, "latency_p50_ms"), opt(lv, "latency_p95_ms")
            yield Row(f"{ptr}|{layer}|latency", (), model, label, n, cond, at + ".latency_p50/p95_ms", p50, p95)


EXTRACT = {f.__name__: f for f in (passes, voice_stream, matched, stream_a_gpu, stream_a_pi, b4, cert616, cert616_rerun)}


def check(c: Json, rows: Sequence[Row], docs: Sequence[tuple[str, list[str]]]) -> list[object]:
    """Conflicts-table cells for one claim stated in docs/r2, checked against the raw-JSON rows.

    Status is mechanical: RESOLVED when the flagged string no longer appears in a SCOPE doc,
    UNRESOLVED while it still does. The raw verdict is a separate column.
    """
    note, kind, needle, pat = (str(get(c, k)) for k in ("note", "kind", "needle", "rows"))
    hits = [f"{name}:{i}" for name, ls in docs for i, ln in enumerate(ls, 1) if needle in ln]
    status = "UNRESOLVED" if any(h.split(":")[0] in SCOPE for h in hits) else "RESOLVED"
    a, b = ({r.rid: r for r in rows}.get(str(get(c, k))) for k in ("row", "other"))
    v = [100 * r.k / r.n for r in rows if r.k is not None and r.n and re.search(pat, r.rid)]
    stated, raw_s = str(get(c, "claim")), "n/a"
    verdict = "UNVERIFIED (raw value absent: source row or field not in this checkout)"
    src, u2 = str(get(c, "src") or "(no raw source in committed roots)"), a and a.under2s
    rate = a and a.k is not None and a.n and 100 * a.k / a.n
    fields = {"rate": rate, "count": a and a.k, "silent_count": a and a.silent_k}
    raw = (fields | {"p95": a and a.p95, "under2s": u2 and 100 * u2}).get(str(get(c, "field")))
    if kind == "range" and v:
        lo, hi = num(c, "lo"), num(c, "hi")
        stated, raw_s = f"{lo:g}-{hi:g}", f"{min(v):.1f}-{max(v):.1f}"
        verdict = "MATCH" if abs(min(v) - lo) <= 0.5 and abs(max(v) - hi) <= 0.5 else "CONFLICT"
        src = str(get(c, "src"))
    elif kind == "pair" and a and b and a.p95 and b.p95 and a.under2s and b.under2s:
        x = {"a": a.p95, "au": 100 * a.under2s, "b": b.p95, "bu": 100 * b.under2s}
        x |= {"dp95": a.p95 - b.p95, "dpp": x["bu"] - x["au"]}
        verdict = "CONFLICT (raw vs raw)" if abs(a.p95 - b.p95) > num(c, "tol") else "MATCH"
        stated, raw_s, note = (str(get(c, k)).format_map(x) for k in ("stated", "raw", "note"))
        src = f"{a.src} {a.ptr} vs {b.src} {b.ptr}"
    elif kind == "value" and a and raw is not None:
        verdict = "MATCH" if abs(raw - num(c, "claim")) <= num(c, "tol") else "CONFLICT"
        verdict = str(get(c, "force") or verdict)
        raw_s, src = f"{raw:.2f}" if isinstance(raw, float) else str(raw), f"{a.src} {a.ptr}"
    where = ", ".join(hits[:4]) or "none"
    return [str(get(c, "id")), where, f"`{needle}` ({stated})", raw_s, f"`{src}`", verdict, status, note]


def cells(r: Row) -> list[object]:
    ms = ["-" if x is None else f"{x:.0f}" for x in (r.p50, r.p95)]
    lat = "n/a" if r.p50 is None and r.p95 is None else f"p50 {ms[0]} / p95 {ms[1]} ms"
    exact = ci = silent = ab = "n/a"
    if r.k is not None and r.n:
        (lo, hi), sk, a = wilson(r.k, r.n), r.silent_k, r.abstain
        exact, ci = f"{r.k}/{r.n} = {100 * r.k / r.n:.1f}%", f"[{100 * lo:.1f}, {100 * hi:.1f}]"
        silent = "n/a" if sk is None else f"{sk} ({100 * sk / r.n:.1f}%)"
        ab = a if isinstance(a, str) else "n/a" if a is None else f"{100 * a:.1f}%"
    q = re.search(r"PQ2_0|Q2_0|Q1_0|Q4_K_M|Q4_0|Q8_0", r.model)
    quant = "BF16 (GPU)" if "GPU-BF16" in r.flags else q.group(0) if q else "n/a"
    flags = ", ".join(f for f in FLAGS if f in r.flags) or "-"
    head = [flags, r.model, quant, r.hardware, r.split, "n/a" if r.n is None else r.n]
    return [*head, sort_key(r)[-1], exact, ci, silent, ab, lat, r.cond, f"`{r.src}` `{r.ptr}`"]


def sort_key(r: Row) -> tuple[int, str, str, str, str]:
    pri = [f in r.flags for f in ("SHIPPED-V4.1-ON-PI", "PI", "GPU-BF16")] + [True]
    return pri.index(True), r.hardware, r.model, r.split, r.rid.rsplit("|", 1)[-1]


def headline(claim_id: str, r: Row | None) -> str:
    """One headline line, every figure read from the row (never typed)."""
    if r is None:
        return f"- UNVERIFIED: `{claim_id}` has no raw row in this checkout; not quoted."
    if r.k is not None and r.n:
        (lo, hi), sk = wilson(r.k, r.n), r.silent_k
        sil = "" if sk is None else f", silent-wrong {sk:g}"
        exact = f"{r.k:g}/{r.n:g} = {100 * r.k / r.n:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]{sil}"
    else:
        exact = "n/a"
    lat = "" if r.p95 is None else f"; latency p50 {cells_ms(r.p50)} / p95 {cells_ms(r.p95)} ms"
    flags = ", ".join(f for f in FLAGS if f in r.flags) or "-"
    return f"- `{r.rid}` [{flags}]: {exact}{lat}. Source `{r.src}` `{r.ptr}`."


def cells_ms(x: float | None) -> str:
    return "-" if x is None else f"{x:.0f}"


def build(roots: Mapping[str, Path] = ROOTS) -> tuple[str, bool]:
    rows: list[Row] = []
    missing: list[str] = []
    pending: list[str] = []
    for _, s in each(_loads((DATA / "sources.json").read_text(encoding="utf-8"))):
        root, k, hw = roots[str(get(s, "root"))], str(get(s, "key")), str(get(s, "hardware"))
        glob, label = str(get(s, "glob")), str(get(s, "pending") or "")
        b = tuple(str(f) for _, f in each(s, "flags"))
        if label:  # a run that does not exist yet: no numbers, but a visible hook
            if list(root.glob(glob)):
                raise SystemExit(f"pending source now exists under {root}/{glob}: wire its extractor")
            pending.append(f"- `{k}` {label} Expected file: `{glob}` under `{get(s, 'root')}`.")
            continue
        if not root.is_dir():  # an external root that this checkout does not have
            missing.append(f"- `{k}` `{glob}` under `{get(s, 'root')}` = `{root}`: not in this checkout.")
            continue
        for path in sorted(root.glob(glob), key=str) or [root / glob]:  # a missing committed file fails
            at, d = f"{get(s, 'root')}:{path.relative_to(root)}", path.read_text(encoding="utf-8")
            rs = EXTRACT[str(get(s, "extract"))](_loads(d), s, path)
            rows += [replace(r, rid=k + r.rid, flags=b + r.flags, hardware=hw, src=at) for r in rs]
    rows = [r for r in rows if r.k is not None or r.p50 is not None or r.p95 is not None]
    md = sorted(p for p in (WT / "docs/r2").glob("*.md") if p.name != "BASELINE_TABLE.md")
    md.append(WT / "docs/r2/ANNEXURE_METRICS_TRACEABILITY.csv")
    docs = [(p.name, p.read_text(encoding="utf-8", errors="ignore").splitlines()) for p in md]
    claims = _loads((DATA / "claims.json").read_text(encoding="utf-8"))
    by_id = {r.rid: r for r in rows}
    heads = [headline(h, by_id.get(h)) for h in (str(x) for x in claims["headlines"])]
    table = [cells(r) for r in sorted(rows, key=sort_key)]
    conflicts = [check(c, rows, docs) for _, c in each(claims, "claims")]
    lines = ["| " + " | ".join(str(x).replace("|", "/") for x in t) + " |" for t in table]
    clines = ["| " + " | ".join(str(x).replace("|", "/") for x in t) + " |" for t in conflicts]
    lo, hi = wilson(51, 60)
    ok = abs(100 * lo - 73.9) < 0.1 and abs(100 * hi - 91.9) < 0.1  # Wilson self-test only
    n_res = sum(str(t[6]) == "RESOLVED" for t in conflicts)
    v: dict[str, object] = {"headlines": "\n".join(heads)}
    v |= {"w": (100 * lo, 100 * hi, "yes" if ok else "NO"), "n_sources": len({r.src for r in rows})}
    v |= {"rows": "\n".join(lines), "conflicts": "\n".join(clines), "n_conflicts": len(conflicts)}
    v |= {"n_resolved": n_res, "n_unresolved": len(conflicts) - n_res}
    v |= {"missing": "\n".join(missing) or "- none", "pending": "\n".join(pending) or "- none"}
    v |= {"n_rows": len(rows), "n_shipped": sum("SHIPPED-V4.1-ON-PI" in r.flags for r in rows)}
    v |= {"roots": roots}
    return (DATA / "template.md").read_text(encoding="utf-8").format(**v), ok


if __name__ == "__main__":
    md, ok = build()
    Path(sys.argv[1] if sys.argv[1:] else WT / "docs/r2/BASELINE_TABLE.md").write_text(md)
    sys.exit(0 if ok else 1)
