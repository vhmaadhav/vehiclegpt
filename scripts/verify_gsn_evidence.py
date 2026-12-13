#!/usr/bin/env python3
"""Automated Goal Structuring Notation (GSN) Safety-Case Evidence Verifier.

Parses `docs/r2/SAFETY_CASE_GSN.md` and verifies:
  1. Every row in the Machine-Parseable Evidence Traceability Table exists on disk.
  2. Every inline backticked repository file path cited anywhere in the GSN document exists.
  3. Every `.json` leaf parses cleanly and satisfies proof-status invariants (`all_pass`,
     `overall_status == "PASS"`, `all_full_passed`, `all_canonical_paths_resolved`, etc.).
  4. Every `systemd` unit leaf contains a valid `[Service]` section with key hardening directives.
  5. Both `ingest/rx_only.py` and `ingest/kuksa_provider.py` (plus any `ast_rx_only` leaf)
     contain ZERO forbidden transmit, write, or actuation symbols in their Python AST.

Usage:
  python3 scripts/verify_gsn_evidence.py
  python3 scripts/verify_gsn_evidence.py --gsn docs/r2/SAFETY_CASE_GSN.md --json-out /tmp/gsn_check.json
"""
from __future__ import annotations

import argparse
import ast
import configparser
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GSN_REL = Path("docs/r2/SAFETY_CASE_GSN.md")

REQUIRED_RX_ONLY_MODULES: tuple[str, ...] = (
    "ingest/rx_only.py",
    "ingest/kuksa_provider.py",
)

FORBIDDEN_TX_SYMBOLS: frozenset[str] = frozenset({
    "send",
    "sendto",
    "sendall",
    "sendmsg",
    "sendmmsg",
    "VcanTx",
    "set_current_values",
    "set_target_values",
    "set_value",
    "set_values",
    "actuate",
    "publish",
    "write_can",
    "tx_frame",
})

_KNOWN_TOP_DIRS = (
    "docs",
    "results",
    "ingest",
    "demo",
    "safety",
    "cel",
    "deploy",
    "tests",
    "scripts",
    "privacy",
    "bench",
)
_INLINE_PATH_RE = re.compile(
    r"`((?:" + "|".join(_KNOWN_TOP_DIRS) + r")/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+)(?:::[A-Za-z0-9_.]+)?`"
)


@dataclass(frozen=True)
class EvidenceRow:
    leaf_id: str
    strategy: str
    artifact_path: str
    check_type: str
    summary: str


def _clean_cell(cell: str) -> str:
    s = cell.strip()
    if len(s) >= 2 and s.startswith("`") and s.endswith("`"):
        s = s[1:-1].strip()
    return s


def parse_evidence_table(md_text: str) -> list[EvidenceRow]:
    """Parse the `| Leaf ID | Strategy | Artifact Path | Check Type | Summary |` table."""
    lines = md_text.splitlines()
    rows: list[EvidenceRow] = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if not in_table:
            if stripped.startswith("|") and "Leaf ID" in stripped and "Artifact Path" in stripped and "Check Type" in stripped:
                in_table = True
            continue
        if not stripped.startswith("|"):
            if rows:
                break
            continue
        parts = [p.strip() for p in stripped.strip("|").split("|")]
        if len(parts) < 5:
            continue
        # Skip markdown header separator row like |---|---|...|
        if all(set(p) <= {"-", ":", " "} for p in parts[:5]):
            continue
        rows.append(EvidenceRow(
            leaf_id=_clean_cell(parts[0]),
            strategy=_clean_cell(parts[1]),
            artifact_path=_clean_cell(parts[2]),
            check_type=_clean_cell(parts[3]).lower(),
            summary=parts[4].strip(),
        ))
    return rows


def extract_inline_repo_paths(md_text: str) -> list[str]:
    """Extract sorted unique backticked repo-relative file paths cited in the GSN doc."""
    found: set[str] = set()
    for m in _INLINE_PATH_RE.finditer(md_text):
        candidate = m.group(1)
        if "*" in candidate or ".." in candidate:
            continue
        found.add(candidate)
    return sorted(found)


def check_ast_rx_only(path: Path) -> tuple[bool, list[str]]:
    """Verify via Python AST that a module contains zero transmit/write/actuation symbols."""
    if not path.is_file():
        return False, [f"missing file: {path}"]
    try:
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
    except (OSError, SyntaxError) as exc:
        return False, [f"failed to parse {path}: {exc}"]

    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in FORBIDDEN_TX_SYMBOLS:
            violations.append(f"def {node.name} at line {node.lineno}")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_TX_SYMBOLS:
            violations.append(f".{node.attr} at line {node.lineno}")
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_TX_SYMBOLS:
            violations.append(f"name {node.id} at line {node.lineno}")
    return len(violations) == 0, violations


def validate_json_leaf(path: Path) -> tuple[bool, str]:
    """Validate that a JSON leaf parses cleanly and satisfies expected proof assertions."""
    if not path.is_file():
        return False, f"missing JSON file: {path}"
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"invalid JSON in {path}: {exc}"

    if not isinstance(obj, (dict, list)) or len(obj) == 0:
        return False, f"empty or non-container JSON in {path}"

    if isinstance(obj, dict):
        if "all_pass" in obj and obj["all_pass"] is not True:
            return False, f"{path}: all_pass={obj['all_pass']!r} (expected True)"
        if "overall_status" in obj and obj["overall_status"] != "PASS":
            return False, f"{path}: overall_status={obj['overall_status']!r} (expected 'PASS')"
        if "all_full_passed" in obj and obj["all_full_passed"] is not True:
            return False, f"{path}: all_full_passed={obj['all_full_passed']!r} (expected True)"
        if "all_canonical_paths_resolved" in obj and obj["all_canonical_paths_resolved"] is not True:
            return False, f"{path}: all_canonical_paths_resolved is not True"
        if "all_within_2s_single" in obj and obj["all_within_2s_single"] is not True:
            return False, f"{path}: all_within_2s_single is not True"
        if isinstance(obj.get("assertion_counts"), dict):
            ac = obj["assertion_counts"]
            if ac.get("failed", 0) != 0 or ac.get("total", 0) <= 0:
                return False, f"{path}: assertion_counts failed={ac.get('failed')} total={ac.get('total')}"
        if isinstance(obj.get("persona_auto_override"), dict):
            pao = obj["persona_auto_override"]
            if not (pao.get("beat2_stays_clinical") and pao.get("beat3_stays_clinical")):
                return False, f"{path}: persona_auto_override clinical check failed"
    return True, "OK"


def validate_systemd_leaf(path: Path) -> tuple[bool, str]:
    """Validate that a systemd unit file defines `[Service]` and core QM hardening knobs."""
    if not path.is_file():
        return False, f"missing systemd unit: {path}"
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    cp.optionxform = str
    try:
        cp.read(path, encoding="utf-8")
    except configparser.Error as exc:
        return False, f"systemd unit parse error in {path}: {exc}"
    if "Service" not in cp:
        return False, f"{path}: missing [Service] section"
    svc = cp["Service"]
    missing = [k for k in ("NoNewPrivileges", "MemoryMax", "MemorySwapMax", "RestrictAddressFamilies") if k not in svc]
    if missing:
        return False, f"{path}: missing hardening keys {missing}"
    if svc.get("NoNewPrivileges") != "yes" or svc.get("MemorySwapMax") != "0":
        return False, f"{path}: unexpected NoNewPrivileges/MemorySwapMax values"
    return True, "OK"


def verify_gsn(
    gsn_path: Path,
    repo_root: Path = DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    """Run full GSN evidence verification and return a structured report dict."""
    errors: list[str] = []
    if not gsn_path.is_file():
        return {
            "passed": False,
            "gsn_path": str(gsn_path),
            "leaves_checked": 0,
            "json_leaves_validated": 0,
            "ast_rx_only_checked": 0,
            "inline_paths_checked": 0,
            "strategies_covered": [],
            "errors": [f"GSN document not found: {gsn_path}"],
        }

    md_text = gsn_path.read_text(encoding="utf-8")
    rows = parse_evidence_table(md_text)
    if not rows:
        errors.append("No rows found in Machine-Parseable Evidence Traceability Table")

    strategies = sorted({r.strategy for r in rows})
    for req_strat in ("S1", "S2", "S3", "S4", "S5"):
        if req_strat not in strategies:
            errors.append(f"Missing required strategy {req_strat} in evidence table")

    json_validated = 0
    rx_only_checked: set[str] = set()

    for row in rows:
        target = repo_root / row.artifact_path
        if not target.is_file():
            errors.append(f"[{row.leaf_id}] missing artifact: {row.artifact_path}")
            continue

        ctype = row.check_type
        if ctype == "json" or row.artifact_path.endswith(".json"):
            ok, msg = validate_json_leaf(target)
            if ok:
                json_validated += 1
            else:
                errors.append(f"[{row.leaf_id}] JSON check failed: {msg}")
        elif ctype == "ast_rx_only":
            ok, viols = check_ast_rx_only(target)
            rx_only_checked.add(row.artifact_path)
            if not ok:
                errors.append(f"[{row.leaf_id}] AST RX-only check failed on {row.artifact_path}: {viols}")
        elif ctype == "systemd":
            ok, msg = validate_systemd_leaf(target)
            if not ok:
                errors.append(f"[{row.leaf_id}] systemd check failed: {msg}")
        elif ctype == "python":
            try:
                ast.parse(target.read_text(encoding="utf-8"), filename=str(target))
            except (OSError, SyntaxError) as exc:
                errors.append(f"[{row.leaf_id}] Python parse failed on {row.artifact_path}: {exc}")
        elif ctype in ("text", "doc"):
            try:
                content = target.read_text(encoding="utf-8")
                if not content.strip():
                    errors.append(f"[{row.leaf_id}] empty file: {row.artifact_path}")
            except OSError as exc:
                errors.append(f"[{row.leaf_id}] unreadable file {row.artifact_path}: {exc}")
        else:
            errors.append(f"[{row.leaf_id}] unsupported check_type: {row.check_type!r}")

    # Mandatory AST RX-only verification on canonical receive-only capture modules.
    for mod_rel in REQUIRED_RX_ONLY_MODULES:
        mod_path = repo_root / mod_rel
        ok, viols = check_ast_rx_only(mod_path)
        rx_only_checked.add(mod_rel)
        if not ok:
            errors.append(f"[REQUIRED_RX_ONLY] {mod_rel} failed AST check: {viols}")

    # Verify every inline backticked repository file path cited anywhere in the GSN document.
    inline_paths = extract_inline_repo_paths(md_text)
    for rel in inline_paths:
        if not (repo_root / rel).is_file():
            errors.append(f"[INLINE_PATH] cited path does not exist: {rel}")

    return {
        "passed": len(errors) == 0,
        "gsn_path": str(gsn_path),
        "leaves_checked": len(rows),
        "json_leaves_validated": json_validated,
        "ast_rx_only_checked": len(rx_only_checked),
        "ast_rx_only_modules": sorted(rx_only_checked),
        "inline_paths_checked": len(inline_paths),
        "strategies_covered": strategies,
        "rows": [asdict(r) for r in rows],
        "errors": errors,
    }


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify all evidence leaves cited in docs/r2/SAFETY_CASE_GSN.md")
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--gsn", type=Path, default=None, help="Path to SAFETY_CASE_GSN.md")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON summary output path")
    args = ap.parse_args(argv)

    repo_root = args.repo_root.resolve()
    gsn_path = args.gsn.resolve() if args.gsn is not None else (repo_root / DEFAULT_GSN_REL)
    report = verify_gsn(gsn_path, repo_root=repo_root)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if report["passed"]:
        print(
            f"GSN EVIDENCE VERIFY PASS: "
            f"{report['leaves_checked']} evidence leaves, "
            f"{report['json_leaves_validated']} JSON artifacts validated, "
            f"{report['inline_paths_checked']} inline repo paths verified, "
            f"{report['ast_rx_only_checked']} RX-only AST modules clean "
            f"({', '.join(report['ast_rx_only_modules'])}), "
            f"strategies={','.join(report['strategies_covered'])}."
        )
        return 0

    for err in report["errors"]:
        print(f"ERROR: {err}", file=sys.stderr)
    print(f"GSN EVIDENCE VERIFY FAIL: {len(report['errors'])} error(s) found.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
