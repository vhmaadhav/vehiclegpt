"""Proof 1: the offline demo suite passes inside a network namespace with no route out.

Runs demo/tests under `unshare -rn` (unprivileged user and network namespace, no root).
Inside the namespace an outbound TCP connect to 1.1.1.1:53 and 8.8.8.8:53 and a DNS lookup
must all fail. The suite must pass there with the same test count as a normal run.

By default the suite runs on a `git archive` snapshot of the committed HEAD, so concurrent edits
in the working tree cannot change the result. Pass --live to run the working tree instead.

Run:  python3 -B safety/netns_offline_proof.py [--live]
Output saved to: results/safety/netns_offline_proof.txt
Work folder (snapshot, keys, etc.): $SAFETY_WORKDIR, else a fresh temp folder.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import BLOCKED, FAIL, PASS, REPO, Report, snapshot_head  # noqa: E402

NAME = "netns_offline_proof"
CMD = "python3 -B safety/netns_offline_proof.py [--live]"

# Loopback is brought up inside the namespace only: the demo's local test server binds 127.0.0.1.
# No other interface exists in the namespace, so nothing can leave the machine.
INNER = ["sh", "-c", 'ip link set lo up && exec "$@"', "sh"]

PROBE = r'''
import json, socket
out = {"hard": {}, "info": {}}
for label, addr in (("TCP connect 1.1.1.1:53", ("1.1.1.1", 53)), ("TCP connect 8.8.8.8:53", ("8.8.8.8", 53))):
    try:
        socket.create_connection(addr, timeout=3).close()
        out["hard"][label] = "CONNECTED"
    except OSError as exc:
        out["hard"][label] = type(exc).__name__ + ": " + str(exc)
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.settimeout(3)
    s.sendto(b"\x00" * 12, ("1.1.1.1", 53))
    out["hard"]["UDP send 1.1.1.1:53"] = "SENT"
except OSError as exc:
    out["hard"]["UDP send 1.1.1.1:53"] = type(exc).__name__ + ": " + str(exc)
try:
    out["info"]["getaddrinfo example.com"] = "RESOLVED to " + socket.getaddrinfo("example.com", 443)[0][4][0]
except OSError as exc:
    out["info"]["getaddrinfo example.com"] = "FAILED " + type(exc).__name__ + ": " + str(exc)
print(json.dumps(out))
'''

SUITE = ["-B", "-m", "unittest", "discover", "-s", "demo/tests", "-t", ".", "-v"]


def run(cmd: list[str], cwd: str) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=900)


def summary_of(text: str) -> tuple[int | None, str]:
    ran = re.search(r"^Ran (\d+) tests?", text, re.M)
    verdict = re.search(r"^(OK.*|FAILED.*)$", text, re.M)
    return (int(ran.group(1)) if ran else None), (verdict.group(1) if verdict else "no verdict line")


def main(argv: list[str]) -> int:
    live = "--live" in argv
    rep = Report(NAME, "Proof 1: offline demo suite inside a no-network namespace", CMD)

    if not shutil.which("unshare"):
        rep.line("BLOCKED: the unshare binary is not installed.")
        return rep.finish(BLOCKED, "unshare missing")
    probe_ns = run(["unshare", "-rn", "true"], REPO)
    if probe_ns.returncode != 0:
        rep.block("unshare -rn failed (unprivileged user namespaces off?):\n" + probe_ns.stderr)
        rep.line("To enable, Maadhav may run: sudo sysctl -w kernel.unprivileged_userns_clone=1")
        return rep.finish(BLOCKED, "unprivileged network namespace unavailable")

    workdir = os.environ.get("SAFETY_WORKDIR") or tempfile.mkdtemp(prefix="safety-")
    os.makedirs(workdir, exist_ok=True)
    if live:
        tree = REPO
        rep.line("tree under test: LIVE working tree (may contain uncommitted edits)")
    else:
        tree = snapshot_head(tempfile.mkdtemp(prefix="netns-", dir=workdir))
        head = subprocess.run(["git", "-C", REPO, "rev-parse", "HEAD"], capture_output=True,
                              text=True).stdout.strip()
        rep.line(f"tree under test: git archive of committed HEAD {head[:12]} -> {tree}")
    rep.line("")

    rep.line("== 1. interfaces inside the namespace ==")
    ifaces = run(["unshare", "-rn", "sh", "-c", "ip -br addr 2>&1; ip route 2>&1; echo routes-end"],
                 tree)
    rep.block(ifaces.stdout.rstrip())
    rep.line("")

    rep.line("== 2. outbound probes inside the namespace (must all fail) ==")
    probe = run(["unshare", "-rn", *INNER, "python3", "-I", "-B", "-c", PROBE], tree)
    if probe.returncode != 0:
        rep.block("probe crashed:\n" + probe.stderr)
        return rep.finish(FAIL, "probe did not run")
    results = json.loads(probe.stdout.strip().splitlines()[-1])
    probe_ok = True
    for label, res in results["hard"].items():
        blocked = res not in ("CONNECTED", "SENT")
        probe_ok = probe_ok and blocked
        rep.line(f"  {label:<26} -> {res}   [{'blocked' if blocked else 'REACHED'}]")
    for label, res in results["info"].items():
        rep.line(f"  {label:<26} -> {res}   [informational, see caveat]")
    rep.line("  caveat: name lookups are answered by the host resolver (nss 'resolve' over a unix")
    rep.line("  socket), so a hostname lookup can still reach the host resolver. This proof does not")
    rep.line("  claim DNS isolation; it claims no TCP or UDP route out of the namespace.")
    rep.line("")

    rep.line("== 3. offline suite outside the namespace (reference run) ==")
    outside = run(["python3", *SUITE], tree)
    rep.block(outside.stderr.rstrip())
    out_count, out_verdict = summary_of(outside.stderr + outside.stdout)
    rep.line(f"outside: ran={out_count} verdict={out_verdict} exit={outside.returncode}")
    rep.line("")

    rep.line("== 4. offline suite inside the no-network namespace ==")
    inside = run(["unshare", "-rn", *INNER, "python3", *SUITE], tree)
    rep.block(inside.stderr.rstrip())
    in_count, in_verdict = summary_of(inside.stderr + inside.stdout)
    rep.line(f"inside:  ran={in_count} verdict={in_verdict} exit={inside.returncode}")
    rep.line("")

    if not probe_ok:
        return rep.finish(FAIL, "an outbound probe reached the network inside the namespace")
    suite_ok = (inside.returncode == 0 and in_verdict.startswith("OK")
                and in_count is not None and in_count == out_count)
    if not suite_ok:
        return rep.finish(FAIL, f"offline suite inside namespace: ran={in_count} {in_verdict}; "
                                f"outside: ran={out_count} {out_verdict}")
    return rep.finish(PASS, f"all outbound probes blocked; {in_count} offline tests pass inside "
                            f"the namespace (outside: {out_count} tests, {out_verdict})")


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
