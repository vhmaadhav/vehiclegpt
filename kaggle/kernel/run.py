"""Kaggle CPU kernel for the model-first VehicleGPT evals (kaggle/render_kernel.py fills the job spec in).

Steps: unpack the private code dataset, check its COMMIT, build llama.cpp at the pinned commit
(CPU, GGML_NATIVE), start llama-server with 4 threads on the uploaded GGUF, run the job's eval
steps (each writes into /kaggle/working/out), write job_status.json, stop the server, and send one
completion notice (same message format as the dt-guardian runner, so wait_event.sh can block on it).
The results are x86 Kaggle CPU numbers, NOT Raspberry Pi 5 latency.
"""
import base64
import glob
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

JOB = json.loads(base64.b64decode("__JOB_B64__"))
WORK = Path("/kaggle/working")
OUT = WORK / "out"
SRC = WORK / "src"
LLAMA_COMMIT = "184862801a8747ca9fc0a84501419581aa9d37aa"
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp.git"
PORT = 8801
THREADS = int(os.environ.get("VGPT_THREADS", "4"))
T0 = time.time()
LOG = None
EXIT = 0


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if LOG is not None:
        LOG.write(line + "\n")
        LOG.flush()


def sh(argv, cwd=None, env=None, timeout=None):
    log("$ " + " ".join(argv))
    proc = subprocess.run(argv, cwd=cwd, env=env, stdout=LOG or None, stderr=subprocess.STDOUT, timeout=timeout)
    return proc.returncode


def unpack_src():
    # Kaggle processes a new dataset version asynchronously: wait for the tarball rather than fail.
    tars = []
    for _ in range(90):
        tars = glob.glob("/kaggle/input/**/payload.bin", recursive=True) or glob.glob("/kaggle/input/**/src.tar.gz", recursive=True)
        if tars:
            break
        time.sleep(10)
    if not tars:
        raise SystemExit("no payload.bin in /kaggle/input after 15 min (dataset not processed)")
    if SRC.exists():
        shutil.rmtree(SRC)
    SRC.mkdir(parents=True)
    with tarfile.open(tars[0], "r:gz") as tar:
        tar.extractall(SRC)
    commit = dict(line.split("=", 1) for line in (SRC.parent / "COMMIT").read_text().splitlines() if "=" in line) \
        if (SRC.parent / "COMMIT").exists() else {}
    for cand in glob.glob("/kaggle/input/**/COMMIT", recursive=True):
        commit = dict(line.split("=", 1) for line in Path(cand).read_text().splitlines() if "=" in line)
        break
    if commit.get("sha") and commit["sha"] != JOB["expect_sha"]:
        raise SystemExit(f"stale code: dataset holds {commit.get('sha')}, job expects {JOB['expect_sha']}")
    return commit


def build_llama():
    build_dir = WORK / "llama.cpp"
    binary = build_dir / "build" / "bin" / "llama-server"
    if binary.exists():
        return str(binary)
    if build_dir.exists():
        shutil.rmtree(build_dir)
    rc = sh(["git", "clone", "--quiet", LLAMA_REPO, str(build_dir)])
    if rc:
        raise SystemExit("git clone of llama.cpp failed")
    rc = sh(["git", "-C", str(build_dir), "checkout", "--quiet", LLAMA_COMMIT])
    if rc:
        raise SystemExit(f"llama.cpp checkout {LLAMA_COMMIT} failed")
    rc = sh(["cmake", "-S", str(build_dir), "-B", str(build_dir / "build"), "-DCMAKE_BUILD_TYPE=Release",
             "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF", "-DLLAMA_BUILD_TESTS=OFF"])
    if rc:
        raise SystemExit("cmake configure failed")
    rc = sh(["cmake", "--build", str(build_dir / "build"), "--config", "Release", "-j", str(THREADS),
             "--target", "llama-server"])
    if rc or not binary.exists():
        raise SystemExit("llama-server build failed")
    return str(binary)


def find_model():
    """The GGUF named by the job (JOB["gguf"]: a file name, or a path ending in one), from the mounted datasets."""
    want = JOB.get("gguf") or "MiniCPM5-1B-Q8_0.gguf"
    ggufs = sorted(glob.glob("/kaggle/input/**/*.gguf", recursive=True))
    hits = [g for g in ggufs if g == want or g.endswith("/" + want) or os.path.basename(g) == os.path.basename(want)]
    if not hits:
        raise SystemExit(f"GGUF {want!r} not in /kaggle/input (found {[os.path.basename(g) for g in ggufs]})")
    return hits[0]


background = []


def wait_http(url, tries=150):
    import urllib.error
    for _ in range(tries):
        time.sleep(2)
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
    raise SystemExit(f"{url} did not become ready")


def start_server(binary, model):
    cmd = [binary, "-m", model, "--host", "127.0.0.1", "--port", str(PORT), "-c", "2048",
           "-ngl", "0", "-t", str(THREADS), "--jinja", "-np", "1"]
    proc = subprocess.Popen(cmd, stdout=LOG, stderr=subprocess.STDOUT)
    import urllib.error
    for _ in range(300):
        time.sleep(2)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2) as resp:
                if resp.status == 200:
                    return proc
        except (urllib.error.URLError, OSError):
            pass
        if proc.poll() is not None:
            break
    raise SystemExit("llama-server did not become healthy")


def notify(status):
    url = (JOB.get("notify_url") or "").strip()
    if not url:
        return
    sha7 = str(JOB.get("label") or JOB.get("expect_sha") or "")[:7] or "unknown"
    # wait_event.py accepts only the dt-guardian job names; this job reports as "custom".
    # job= keys the notice to one kernel: two kernels share a SHA (kaggle/wait.sh matches on it).
    msg = f"dtg custom {sha7} exit={status['exit_code']} runtime={status['runtime_s']}s job={JOB['job']}"
    try:
        req = urllib.request.Request(url, data=msg.encode("utf-8"), method="POST",
                                     headers={"Content-Type": "text/plain; charset=utf-8",
                                              "Title": "VehicleGPT Kaggle agent eval"})
        urllib.request.urlopen(req, timeout=10).read()
        log("notify: sent")
    except Exception as exc:  # never fails the job
        log(f"notify: failed ({type(exc).__name__})")


def main():
    global LOG, EXIT
    OUT.mkdir(parents=True, exist_ok=True)
    LOG = open(OUT / "job.log", "w", encoding="utf-8")
    commit = {}
    server = None
    try:
        commit = unpack_src()
        log(f"code {commit.get('sha', '?')[:7]} dirty={commit.get('dirty', '?')}")
        binary = build_llama()
        model = find_model()
        log(f"model {model} ({os.path.getsize(model) / 1e6:.0f} MB, the job's GGUF)")
        server = start_server(binary, model)
        for step in JOB["steps"]:
            name, argv = step["name"], step["argv"]
            env = dict(os.environ, PYTHONPATH=str(SRC), PYTHONDONTWRITEBYTECODE="1", **step.get("env", {}))
            if step.get("bg"):
                log(f"start {name} (background)")
                bg = subprocess.Popen(argv, cwd=str(SRC), env=env, stdout=LOG, stderr=subprocess.STDOUT)
                background.append(bg)
                wait_http(step["ready_url"])
                continue
            log(f"step {name}")
            rc = sh(argv, cwd=str(SRC), env=env)
            log(f"step {name} exit={rc}")
            EXIT = EXIT or rc
    except SystemExit as exc:
        log(f"stopped: {exc}")
        EXIT = EXIT or 1
    finally:
        for bg in background:
            bg.terminate()
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
    runtime = round(time.time() - T0, 1)
    status = {
        "job": JOB["job"], "sha": JOB["expect_sha"], "snapshot": commit.get("snapshot", JOB["expect_snapshot"]),
        "dirty": commit.get("dirty") == "1", "exit_code": EXIT, "runtime_s": runtime,
        "nproc": os.cpu_count(), "threads": THREADS, "llama_commit": LLAMA_COMMIT,
        "hardware": "Kaggle x86 CPU (NOT Raspberry Pi 5)", "shard": None,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(T0)),
    }
    (OUT / "job_status.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    notify(status)          # before the log closes: the notice is also written to job.log
    LOG.close()
    return EXIT


if __name__ == "__main__":
    sys.exit(main())
