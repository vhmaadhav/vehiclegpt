"""Ask the eight Brief 5 questions through /api/ask, judge each against the oracle, write a run file.

    python3 -m demo.brief5.run --base http://127.0.0.1:8770 --out results/brief5/run_<ts>.json
    python3 -m demo.brief5.run --summarize results/brief5/run_*.json

Each answer records the family, the route (rules or model, from the pipeline's path), the client
latency and the server's own total, the spoken line, and the oracle verdict (demo/brief5/verdict.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo.brief5 import verdict as V  # noqa: E402

VEHICLE = "brief5"
REFERENCE_TIME = "2026-10-21T23:59:00"


def ask(base: str, question: str, timeout: float = 120.0) -> tuple[dict, float]:
    body = json.dumps({"question": question, "vehicle": VEHICLE, "reference_time": REFERENCE_TIME}).encode()
    req = urllib.request.Request(base.rstrip("/") + "/api/ask", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, (time.perf_counter() - t0) * 1000.0


def health(base: str) -> dict:
    with urllib.request.urlopen(base.rstrip("/") + "/api/health", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_questions(base: str, oracle: dict) -> list[dict]:
    rows = []
    for key, question in V.QUESTIONS:
        try:
            resp, client_ms = ask(base, question)
        except (OSError, ValueError) as exc:
            detail = str(exc)[:200]
            if isinstance(exc, urllib.error.HTTPError):
                try:
                    detail = f"HTTP {exc.code}: " + exc.read().decode("utf-8", "replace")[:160]
                finally:
                    exc.close()
            rows.append({"key": key, "question": question, "verdict": "NO ANSWER", "error": detail,
                         "latency_ms": None, "server_ms": None, "route": None, "family": None,
                         "spoken": "", "checks": [], "notes": []})
            continue
        j = V.judge(key, resp, oracle)
        path = resp.get("path") or {}
        rows.append({
            "key": key,
            "question": question,
            "family": resp.get("family"),
            "status": resp.get("status"),
            "args": resp.get("args"),
            "route": {"kind": path.get("kind"), "route_source": path.get("route_source"),
                      "date_resolution": path.get("date_resolution")},
            "spoken": resp.get("spoken"),
            "latency_ms": round(client_ms, 1),
            "server_ms": (resp.get("timings") or {}).get("total_ms"),
            "model_ms": (resp.get("timings") or {}).get("model_ms"),
            "verdict": j["verdict"],
            "checks": j["checks"],
            "notes": j["notes"],
        })
    return rows


def summary(rows: list[dict]) -> dict:
    counts: dict = {}
    for r in rows:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    lat = sorted(r["latency_ms"] for r in rows if r.get("latency_ms") is not None)
    return {"verdicts": counts, "latency_ms_max": lat[-1] if lat else None}


def percentile(vals: list[float], p: float):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 1)


def summarize(paths: list[str]) -> dict:
    """p50 and p95 latency per question over the given run files (client-side wall time)."""
    per_q: dict = {}
    verdicts: dict = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            run = json.load(fh)
        for r in run["questions"]:
            per_q.setdefault(r["key"], []).append(r.get("latency_ms"))
            verdicts.setdefault(r["key"], []).append(r["verdict"])
    out = {}
    for key, _ in V.QUESTIONS:
        lats = [x for x in per_q.get(key, []) if x is not None]
        out[key] = {"runs": len(per_q.get(key, [])), "p50_ms": percentile(lats, 0.5),
                    "p95_ms": percentile(lats, 0.95), "verdicts": verdicts.get(key, [])}
    return {"files": paths, "per_question": out}


def table(rows: list[dict]) -> str:
    head = f"{'Q':<3} {'family':<18} {'route':<6} {'lat ms':>8} {'verdict':<10} answer"
    lines = [head, "-" * len(head)]
    for r in rows:
        ans = (r.get("spoken") or r.get("error") or "")[:70]
        route = (r.get("route") or {}).get("kind") or "-"
        lat = "-" if r.get("latency_ms") is None else f"{r['latency_ms']:.0f}"
        lines.append(f"{r['key']:<3} {str(r.get('family') or '-'):<18} {route:<6} {lat:>8} {r['verdict']:<10} {ans}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default="http://127.0.0.1:8770")
    ap.add_argument("--out", help="run file to write (JSON)")
    ap.add_argument("--label", default="", help="free text stored in the run file, e.g. the host")
    ap.add_argument("--oracle", default=V.ORACLE_PATH)
    ap.add_argument("--summarize", nargs="+", help="p50/p95 over run files instead of asking")
    ap.add_argument("--summary-out", help="write the p50/p95 summary here")
    args = ap.parse_args(argv)

    if args.summarize:
        files = sorted(p for pat in args.summarize for p in glob.glob(pat))
        out = summarize(files)
        text = json.dumps(out, indent=1)
        if args.summary_out:
            with open(args.summary_out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        print(text)
        return 0

    oracle = V.load_oracle(args.oracle)
    h = health(args.base)
    rows = run_questions(args.base, oracle)
    result = {
        "label": args.label,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": socket.gethostname(),
        "base": args.base,
        "health": h,
        "reference_time": REFERENCE_TIME,
        "oracle": os.path.relpath(args.oracle, ROOT),
        "questions": rows,
        "summary": summary(rows),
    }
    print(table(rows))
    print("summary:", json.dumps(result["summary"]))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=1, ensure_ascii=False)
        print("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
