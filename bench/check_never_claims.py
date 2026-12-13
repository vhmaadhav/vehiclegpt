#!/usr/bin/env python3
"""Pre-submission claim hygiene checker (Win Plan 'Never Claim' guard).

Scans markdown, text, CSV, and deck/script source files for retired, unreconciled, or
unsubstantiated claims flagged by the Round 2 audit. Exits 0 if clean, 1 if violations found.

Usage:
  python3 -m bench.check_never_claims docs/r2/SCALABILITY_AND_STANDARDS.md [more paths...]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

# (rule_id, regex, allow_if_line_matches, explanation)
RULES: list[tuple[str, re.Pattern[str], re.Pattern[str] | None, str]] = [
    (
        "RETIRED_HEADLINE_ACC",
        re.compile(r"(?<!\d)(?:57\.9|81\.6|65\.79|86\.84)%"),
        re.compile(r"(?:retired|never claim|dropped|removed|uncommitted)", re.I),
        "Retired held-out accuracy headline with no committed score file.",
    ),
    (
        "PHANTOM_RAM",
        re.compile(r"\b(?:803\.2\s*MiB|1,?244\.8\s*MiB)\b", re.I),
        re.compile(r"(?:phantom|removed|replaced|not in)", re.I),
        "Phantom PR #31 RAM figure not backed by any JSON artifact.",
    ),
    (
        "KUKSA_REF",
        re.compile(r"\bKUKSA\b", re.I),
        re.compile(r"(?:not used|avoid|CVE|never|omitted|dropped|excluded)", re.I),
        "Avoid citing KUKSA Databroker (CVE-2026-13699); cite COVESA VSS naming only.",
    ),
    (
        "FALSE_CERTIFICATION",
        re.compile(
            r"\b(?:ISO\s*26262\s+compliant|ASIL-[A-D]\s+certified|UNECE\s*(?:R155|WP\.29)\s+certified|"
            r"ASPICE\s+certified|DPDP\s+compliant)\b",
            re.I,
        ),
        re.compile(r"(?:not\s+claimed|no\s+.*certif|never\s+claim|does\s+not\s+claim)", re.I),
        "Do not claim regulatory/standards compliance or certification; state engineering alignment only.",
    ),
    (
        "UNSCOPED_ROBUST_ZERO",
        re.compile(r"0\.0%\s+robust\s+silent[\s-]wrong", re.I),
        re.compile(r"(?:seed|paraphrase|fine-?tuned|SFT|MiniCPM|not\s+rules|rules\s+baseline)", re.I),
        "Specify exact system & slice (rules baseline has 40% Hinglish / 100% units silent-wrong).",
    ),
    (
        "RULES_AS_AI_LATENCY",
        re.compile(r"35\.9\s*ms", re.I),
        re.compile(r"(?:rule|R0|model_calls\s*=\s*0|zero\s+model)", re.I),
        "35.9 ms must be explicitly labelled as rules-only route R0 (0 model calls), never AI latency.",
    ),
    (
        "UNQUALIFIED_ENCRYPT_AT_REST",
        re.compile(r"\bencrypt(?:ed|ion)\s+at\s+rest\b", re.I),
        re.compile(r"(?:not\s+wired|opt-in|plaintext|not\s+active|unencrypted|not\s+claimed|never)", re.I),
        "Production SQLite stores are plaintext; disclose privacy/db.py is opt-in and unwired.",
    ),
    (
        "UNQUALIFIED_HW_LISTEN_ONLY",
        re.compile(r"\bhardware\s+listen-only\b", re.I),
        re.compile(r"(?:untested|not\s+tested|not\s+verified|vcan|simulator|not\s+claimed|never)", re.I),
        "Hardware listen-only CAN is untested on physical bus; disclose vcan simulator.",
    ),
    (
        "UNQUALIFIED_UNDER_2S_ALL",
        re.compile(r"\b(?:under|below|<)\s*2\s*s\b.*\bfor\s+all\s+queries\b", re.I),
        re.compile(r"(?:never|not|except|only\s+for\s+routes|miss)", re.I),
        "Never claim <2 s for all queries; report per-route p50/p95 from the canonical Pi 5 run.",
    ),
]


def scan_file(path: Path) -> list[dict]:
    hits: list[dict] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return hits
    for lineno, line in enumerate(text.splitlines(), start=1):
        for rule_id, pat, allow_pat, msg in RULES:
            if pat.search(line):
                if allow_pat is not None and allow_pat.search(line):
                    continue
                hits.append({
                    "file": str(path),
                    "line": lineno,
                    "rule": rule_id,
                    "msg": msg,
                    "text": line.strip()[:140],
                })
    return hits


def scan_paths(paths: list[Path]) -> list[dict]:
    exts = {".md", ".txt", ".py", ".csv", ".json", ".html"}
    hits: list[dict] = []
    for p in paths:
        if p.is_file():
            hits.extend(scan_file(p))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in exts:
                    hits.extend(scan_file(child))
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", help="Files or directories to scan")
    args = ap.parse_args(argv)
    hits = scan_paths([Path(x) for x in args.paths])
    if not hits:
        print(f"CLAIM CHECK PASS: 0 violations across {len(args.paths)} path(s).")
        return 0
    for h in hits:
        print(f"{h['file']}:{h['line']} [{h['rule']}] {h['msg']}\n    {h['text']}")
    print(f"CLAIM CHECK FAIL: {len(hits)} violation(s) found.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
