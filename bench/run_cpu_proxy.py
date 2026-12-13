"""Run the unchanged vehicle task inside a 2 GiB, no-swap, two-core container.

Host: python3 bench/run_cpu_proxy.py [--limit 50] [--models LABEL ...]
The worker refuses to run without verified cgroup limits. Never uses a GPU.
Completed results, checksums and container metadata are retained in Git.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
DEST = Path("results/ryzen-2g")
BUDGET = 2 * 1024**3
IMAGE = "vehicle-slm-cpu:local"


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cgroup_state(base=Path("/sys/fs/cgroup")):
    return {name: (base / name).read_text().strip() for name in
            ("memory.max", "memory.swap.max", "memory.peak", "memory.events",
             "cpuset.cpus.effective")}


def verify_limits(state, affinity):
    if state["memory.max"] != str(BUDGET) or state["memory.swap.max"] != "0":
        raise RuntimeError("Expected a hard 2 GiB memory limit and zero swap")
    if len(affinity) != 2:
        raise RuntimeError("Expected exactly two allowed logical CPUs on distinct cores")


def model_runtime(manifest, model):
    name = model.get("runtime", "upstream")
    runtimes = manifest.get("runtimes", {"upstream": manifest["runtime"]})
    runtime = dict(runtimes[name])
    runtime.setdefault("binary", "bin/cpu/llama-b11819/llama-server")
    return name, runtime


def failure_reason(metadata, container, log):
    if container.get("oom_killed"):
        return "memory_limit_oom"
    events = metadata.get("after", {}).get("memory.events", "")
    counters = dict(line.split() for line in events.splitlines())
    if int(counters.get("oom_kill", 0)) or int(counters.get("oom", 0)):
        return "memory_limit_oom"
    if "GGML_ASSERT" in log or "Assertion failed" in log:
        return "runtime_assertion"
    return "runtime_failure"


def worker(args):
    affinity = sorted(os.sched_getaffinity(0))
    state = cgroup_state()
    verify_limits(state, affinity)
    model = args.models[0]
    manifest = json.loads(Path(args.manifest).read_text())
    spec = next(m for m in manifest["models"] if m["label"] == model)
    runtime_name, runtime = model_runtime(manifest, spec)
    output = DEST / "raw" / f"{model}__cpu2_2g.jsonl"
    command = [sys.executable, "bench/run_eval.py", "--model", f"models/{model}.gguf",
               "--binary", runtime["binary"], "--label", model,
               "--config", "cpu2_2g", "--threads", "2", "--batch-threads", "2",
               "--ctx", "4096", "--ngl", "0", "--no-mmap", "--port", "8090",
               "--arms", "A,B,C,R", "--limit", str(args.limit), "--out", str(output),
               "--logdir", str(DEST / "logs")]
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    result = subprocess.run(command, check=False)
    metadata = dict(started_utc=started, finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                    returncode=result.returncode, command=command,
                    architecture=platform.machine(), affinity=affinity,
                    runtime=runtime_name, runtime_tag=runtime["tag"],
                    runtime_binary_sha256=digest(runtime["binary"]),
                    before=state, after=cgroup_state(), model_sha256=digest(f"models/{model}.gguf"),
                    dataset_sha256={p: digest(p) for p in ("data/vehicle.sqlite", "data/queries.jsonl")})
    (DEST / f"{model}.metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return result.returncode


def complete(path, label, limit):
    if not path.exists():
        return False
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if not records or "_summary" not in records[-1]:
        return False
    summary = records[-1]["_summary"]
    expected = limit or sum(1 for _ in open("data/queries.jsonl"))
    return (summary["label"] == label and summary["n_queries"] == expected
            and summary["arms"] == ["A", "B", "C", "R"]
            and all(sum(r.get("arm") == arm for r in records) == expected for arm in "ABCR"))


def successful_run(path, label, limit):
    if not complete(path, label, limit):
        return False
    meta_path = path.parent.parent / f"{label}.metadata.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text())
    return (meta.get("returncode") == 0 and meta.get("after", {}).get("memory.max") == str(BUDGET)
            and meta.get("after", {}).get("memory.swap.max") == "0")


def report():
    import report as original
    rows = []
    for path in sorted((DEST / "raw").glob("*.jsonl")):
        data, summary = original.load(path)
        if not summary:
            continue
        meta_path = DEST / f'{summary["label"]}.metadata.json'
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if meta.get("returncode") != 0:
            continue
        for arm in "ABCR":
            group = [r for r in data if r["arm"] == arm]
            latency = [r["latency_s"] for r in group]
            rows.append(dict(model=summary["label"], arm=arm, n=len(group),
                             valid_pct=original.pct(group, "valid"),
                             tool_pct=original.pct(group, "tool_ok"),
                             args_pct=original.pct(group, "args_ok"),
                             answer_pct=original.pct(group, "answer_ok"),
                             p50_s=original.pctile(latency, .5),
                             p95_s=original.pctile(latency, .95),
                             peak_server_rss_mib=summary["peak_rss_mb"],
                             peak_container_mib=int(meta["after"]["memory.peak"]) / 1024**2))
    with open(DEST / "summary.csv", "w") as f:
        fields = ["model", "arm", "n", "valid_pct", "tool_pct", "args_pct", "answer_pct",
                  "p50_s", "p95_s", "peak_server_rss_mib", "peak_container_mib"]
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    lines = ["# Ryzen CPU proxy: 2 GiB, no swap", "",
             "CPU-only; two distinct physical cores, two inference and prompt threads; context 4096; "
             "temperature 0; thinking disabled. Same questions, prompts, schemas and scoring as upstream. "
             "Weights copied into anonymous memory (`--no-mmap`) so cached host file pages cannot "
             "hide the weights from the container budget. Peak includes load and warmup, Python, "
             "server and charged file cache. RSS is sampled after server readiness, as upstream.", "",
             "One pass, original first 50 questions unless stated otherwise; latency includes first "
             "requests and cache effects. Memory is per model across all arms. Rules-only latency "
             "excludes inference, but its memory column shares that model's run. These are AMD x86-64 "
             "measurements, not ARM timings or a complete 2 GiB operating-system simulation.", "",
             "| Model | Arm | n | Valid % | Tool % | Args % | Answer % | p50 s | p95 s | Server MiB | Container MiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f'| {r["model"]} | {r["arm"]} | {r["n"]} | {r["valid_pct"]:.1f} | '
                     f'{r["tool_pct"]:.1f} | {r["args_pct"]:.1f} | {r["answer_pct"]:.1f} | '
                     f'{r["p50_s"]:.3f} | {r["p95_s"]:.3f} | '
                     f'{r["peak_server_rss_mib"]:.1f} | {r["peak_container_mib"]:.1f} |')
    failure_file = DEST / "failures.json"
    failures = json.loads(failure_file.read_text()) if failure_file.exists() else []
    if failures:
        lines += ["", "## Configurations that did not complete", "",
                  "Failed runs have no accuracy or latency result. Partial records remain in raw/.", "",
                  "| Model | Outcome | Exit code |", "|---|---|---|"]
        for failure in failures:
            lines.append(f'| {failure["model"]} | {failure.get("reason", "runtime_failure")} | '
                         f'{failure["returncode"]} |')
    (DEST / "summary.md").write_text("\n".join(lines) + "\n")


def main():
    global DEST
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--limit", type=int, default=50)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--cpus", default="0,1")
    ap.add_argument("--manifest", default="bench/cpu_candidates.json")
    ap.add_argument("--outdir", default="results/ryzen-2g")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()
    os.chdir(ROOT)
    DEST = Path(args.outdir)
    if not DEST.resolve().is_relative_to(ROOT) or not Path(args.manifest).resolve().is_relative_to(ROOT):
        ap.error("Manifest and output directory must be inside the checkout")
    if args.limit < 0:
        ap.error("--limit must be zero or positive")
    for sub in ("raw", "logs"):
        (DEST / sub).mkdir(parents=True, exist_ok=True)
    if args.worker:
        return worker(args)
    if args.report_only:
        report()
        return 0
    manifest = json.loads(Path(args.manifest).read_text())
    models = [m for m in manifest["models"] if not args.models or m["label"] in args.models]
    if args.models and set(args.models) - {m["label"] for m in models}:
        ap.error("Unknown model label")
    cpus = args.cpus.split(",")
    if len(cpus) != 2 or any(not cpu.isdigit() for cpu in cpus):
        ap.error("--cpus must name two CPUs, e.g. 0,1")
    cores = {(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/physical_package_id").read_text(),
              Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id").read_text()) for cpu in cpus}
    if len(cores) != 2:
        ap.error("Choose logical CPUs on two distinct physical cores")
    image = json.loads(subprocess.check_output(["docker", "image", "inspect", IMAGE]))[0]
    binary = ROOT / "bin/cpu/llama-b11819/llama-server"
    runtime_info = {}
    for model in manifest["models"]:
        name, runtime = model_runtime(manifest, model)
        runtime_info[name] = dict(tag=runtime["tag"], binary=runtime["binary"],
                                 sha256=digest(runtime["binary"]),
                                 version=subprocess.check_output([str(ROOT / runtime["binary"]),
                                         "--version"], stderr=subprocess.STDOUT, text=True))
    (DEST / "host.json").write_text(json.dumps(dict(
        platform=platform.platform(), processor_info=subprocess.check_output(["lscpu"], text=True),
        upstream_commit=subprocess.check_output(["git", "rev-parse", "origin/main"], text=True).strip(),
        image_id=image["Id"], image_digests=image["RepoDigests"],
        runtime_sha256=digest(binary), cpus=args.cpus,
        manifest=args.manifest, runtimes=runtime_info,
        runtime_version=subprocess.check_output([str(binary), "--version"], stderr=subprocess.STDOUT, text=True),
    ), indent=2) + "\n")
    failure_file = DEST / "failures.json"
    failures = json.loads(failure_file.read_text()) if failure_file.exists() else []
    for model in models:
        label = model["label"]
        path = DEST / "raw" / f"{label}__cpu2_2g.jsonl"
        if successful_run(path, label, args.limit):
            print("Already complete:", label, flush=True)
            continue
        if any(f["model"] == label for f in failures) and not args.retry_failed:
            print("Recorded failure (use --retry-failed to retry):", label, flush=True)
            continue
        failures = [f for f in failures if f["model"] != label]
        if digest(f"models/{label}.gguf") != model["sha256"]:
            raise RuntimeError(f"Model checksum mismatch: {label}")
        # Each model gets a fresh cgroup. No GPU devices or external networking.
        container_name = "vehicle-slm-" + uuid.uuid4().hex[:12]
        command = ["docker", "run", "--name", container_name, "--network", "none", "--memory", str(BUDGET),
                   "--memory-swap", str(BUDGET), "--cpuset-cpus", args.cpus,
                   "--ulimit", "core=0",
                   "--user", f"{os.getuid()}:{os.getgid()}", "--cap-drop", "ALL",
                   "--security-opt", "no-new-privileges", "-v", f"{ROOT}:/bench", "-w", "/bench",
                   image["Id"], "python", "bench/run_cpu_proxy.py", "--worker", "--models", label,
                   "--limit", str(args.limit), "--manifest", args.manifest,
                   "--outdir", args.outdir]
        print("Starting:", label, flush=True)
        container = {}
        try:
            with open(DEST / "logs" / f"{label}.stdout", "w") as log:
                status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
            inspect = subprocess.run(["docker", "inspect", container_name], capture_output=True, text=True)
            if inspect.returncode == 0:
                info = json.loads(inspect.stdout)[0]
                container = dict(state=info["State"], oom_killed=info["State"]["OOMKilled"],
                                 memory=info["HostConfig"]["Memory"],
                                 memory_swap=info["HostConfig"]["MemorySwap"],
                                 cpuset=info["HostConfig"]["CpusetCpus"], image=info["Image"])
            (DEST / f"{label}.container.json").write_text(json.dumps(container, indent=2) + "\n")
        finally:
            subprocess.run(["docker", "rm", "--force", container_name], capture_output=True)
        if status or not successful_run(path, label, args.limit):
            meta_path = DEST / f"{label}.metadata.json"
            metadata = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            server_log = DEST / "logs" / f"{label}__cpu2_2g.server.log"
            text = server_log.read_text(errors="replace") if server_log.exists() else ""
            failures.append(dict(model=label, returncode=status,
                                 reason=failure_reason(metadata, container, text)))
            print("FAILED:", label, status, flush=True)
        else:
            print("Finished:", label, flush=True)
        failure_file.write_text(json.dumps(failures, indent=2) + "\n")
        report()
    return any(f["model"] in {m["label"] for m in models} for f in failures)


if __name__ == "__main__":
    sys.exit(main())
