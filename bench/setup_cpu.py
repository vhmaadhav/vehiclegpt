"""Download checksum-pinned CPU assets and build the local benchmark container."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def fetch(url, destination, sha256):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        with destination.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == sha256:
                return
    part = destination.with_suffix(destination.suffix + ".part")
    print("Downloading", destination.name, flush=True)
    urllib.request.urlretrieve(url, part)
    with part.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha256:
            raise RuntimeError(f"Checksum mismatch: {part}")
    part.replace(destination)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--manifest", default="bench/cpu_candidates.json")
    args = ap.parse_args()
    manifest = json.loads((ROOT / args.manifest).read_text())
    runtimes = manifest.get("runtimes", {"upstream": manifest["runtime"]})
    for runtime in runtimes.values():
        binary = ROOT / runtime.get("binary", "bin/cpu/llama-b11819/llama-server")
        directory = binary.parent.parent
        archive = directory / "llama.tgz"
        fetch(runtime["url"], archive, runtime["sha256"])
        with tarfile.open(archive) as tf:
            tf.extractall(directory, filter="data")
    for model in manifest["models"]:
        if args.models and model["label"] not in args.models:
            continue
        fetch(model["url"], ROOT / "models" / f'{model["label"]}.gguf', model["sha256"])
    # Keep Docker's writable builder metadata within this checkout.
    subprocess.run(["docker", "--config", str(ROOT / "bin/docker-config"), "build", "-f",
                    str(ROOT / "bench/Dockerfile.cpu"), "-t", "vehicle-slm-cpu:local",
                    str(ROOT / "bench")], check=True)


if __name__ == "__main__":
    main()
