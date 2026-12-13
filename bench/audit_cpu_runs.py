"""Validate a completed CPU matrix, including evidenced failed attempts."""
import argparse
import csv
import json
from pathlib import Path
import sqlite3

import report
import run_cpu_proxy as proxy
import run_eval

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--manifest", default="bench/cpu_candidates.json")
    ap.add_argument("--outdir", default="results/ryzen-2g")
    ap.add_argument("--limit", type=int, default=50)
    args = ap.parse_args()
    manifest = json.loads((ROOT / args.manifest).read_text())
    dest = ROOT / args.outdir
    queries = [json.loads(l) for l in (ROOT / "data/queries.jsonl").read_text().splitlines()]
    if args.limit:
        queries = queries[:args.limit]
    ids = [q["id"] for q in queries]
    gold = {q["id"]: q for q in queries}
    conn = sqlite3.connect(ROOT / "data/vehicle.sqlite")
    failures = json.loads((dest / "failures.json").read_text())
    table = list(csv.DictReader((dest / "summary.csv").open()))
    completed, failed, records = 0, 0, 0
    for model in manifest["models"]:
        label = model["label"]
        assert proxy.digest(ROOT / "models" / f"{label}.gguf") == model["sha256"], label
        raw = dest / "raw" / f"{label}__cpu2_2g.jsonl"
        meta_path = dest / f"{label}.metadata.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        container_path = dest / f"{label}.container.json"
        container = json.loads(container_path.read_text()) if container_path.exists() else {}
        if "runtimes" in manifest:
            assert container["memory"] == container["memory_swap"] == proxy.BUDGET, label
            assert container["cpuset"] == "0,1", label
        if meta:
            assert meta["affinity"] == [0, 1] and meta["architecture"] == "x86_64", label
            assert meta["model_sha256"] == model["sha256"], label
            for state in (meta["before"], meta["after"]):
                assert state["memory.max"] == str(proxy.BUDGET) and state["memory.swap.max"] == "0", label
            for path, expected in meta["dataset_sha256"].items():
                assert proxy.digest(ROOT / path) == expected, label
            if "runtime_binary_sha256" in meta:
                name, runtime = proxy.model_runtime(manifest, model)
                assert meta["runtime"] == name and meta["runtime_tag"] == runtime["tag"], label
                assert proxy.digest(ROOT / runtime["binary"]) == meta["runtime_binary_sha256"], label
        failure = next((f for f in failures if f["model"] == label), None)
        if failure:
            assert not any(r["model"] == label for r in table), label
            log = dest / "logs" / f"{label}__cpu2_2g.server.log"
            log_text = log.read_text(errors="replace") if log.exists() else ""
            assert proxy.failure_reason(meta or {}, container, log_text) == failure["reason"], label
            assert failure["returncode"] != 0, label
            assert container.get("state", {}).get("ExitCode", 0) != 0, label
            failed += 1
            print(label, "PASS: evidenced failure", failure["reason"], flush=True)
            continue
        assert meta and meta["returncode"] == 0, label
        data, summary = report.load(raw)
        assert len(data) == 4 * len(queries), label
        assert summary["n_queries"] == len(queries) and summary["arms"] == list("ABCR"), label
        assert summary["threads"] == 2 and summary["ngl"] == 0 and not summary["gpu"], label
        events = dict(line.split() for line in meta["after"]["memory.events"].splitlines())
        assert events["oom"] == events["oom_kill"] == "0", label
        assert int(meta["after"]["memory.peak"]) <= proxy.BUDGET, label
        for row in data:
            query = gold[row["id"]]
            assert row["question"] == query["question"] and row["gold"] == query["gold"]["arguments"], label
            if row["pred"] is not None:
                assert run_eval.validate(row["pred"])[0], label
            expected = run_eval.score(conn, query, row["pred"])
            assert all(row[key] == value for key, value in expected.items()), label
        for arm in "ABCR":
            group = [r for r in data if r["arm"] == arm]
            assert [r["id"] for r in group] == ids, label
            output = next(r for r in table if r["model"] == label and r["arm"] == arm)
            for metric, key in [("valid_pct", "valid"), ("answer_pct", "answer_ok"),
                                ("tool_pct", "tool_ok"), ("args_pct", "args_ok")]:
                assert abs(float(output[metric]) - report.pct(group, key)) < 1e-7, label
            for key, percentile in [("p50_s", .5), ("p95_s", .95)]:
                assert float(output[key]) == report.pctile([r["latency_s"] for r in group], percentile), label
        completed += 1
        records += len(data)
        print(label, "PASS: scores, limits, checksums and records", flush=True)
    assert len(table) == completed * 4
    assert completed + failed == len(manifest["models"])
    print(f"PASS: {completed} complete, {failed} evidenced failures, {records} audited scored records")


if __name__ == "__main__":
    main()
