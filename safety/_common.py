"""Shared helpers for the safety proofs: one report that prints and saves the same lines.

Exit codes: 0 = PASS, 1 = FAIL, 2 = BLOCKED (a precondition is missing; no result was faked).
"""
from __future__ import annotations

import datetime as dt
import os
import subprocess
import tarfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(REPO, "results", "safety")

PASS, FAIL, BLOCKED = "PASS", "FAIL", "BLOCKED"
EXIT = {PASS: 0, FAIL: 1, BLOCKED: 2}


def git_head() -> str:
    try:
        out = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


class Report:
    """Prints each line and writes it to results/safety/<name>.txt (the captured output)."""

    def __init__(self, name: str, title: str, command: str):
        os.makedirs(RESULTS, exist_ok=True)
        self.path = os.path.join(RESULTS, name + ".txt")
        self._fh = open(self.path, "w", encoding="utf-8")
        self.line(title)
        self.line(f"date (UTC): {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}")
        self.line(f"repo HEAD: {git_head()}")
        self.line(f"re-run: {command}")
        self.line("")

    def line(self, text: str = "") -> None:
        print(text, flush=True)
        self._fh.write(text + "\n")
        self._fh.flush()

    def block(self, text: str) -> None:
        for ln in text.splitlines():
            self.line(ln)

    def finish(self, status: str, detail: str) -> int:
        self.line("")
        self.line(f"RESULT {status}: {detail}")
        self._fh.close()
        return EXIT[status]


def snapshot_head(dest_parent: str) -> str:
    """Extract the committed HEAD tree with git archive into dest_parent/tree (repo untouched)."""
    root = os.path.join(dest_parent, "tree")
    os.makedirs(root, exist_ok=True)
    tar_path = os.path.join(dest_parent, "head.tar")
    subprocess.run(["git", "-C", REPO, "archive", "--format=tar", "-o", tar_path, "HEAD"],
                   check=True, capture_output=True)
    with tarfile.open(tar_path) as tf:
        tf.extractall(root, filter="data")
    os.remove(tar_path)
    return root
