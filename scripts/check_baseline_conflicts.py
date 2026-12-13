#!/usr/bin/env python3
"""Exit 1 if any conflict in docs/r2/BASELINE_TABLE.md is not RESOLVED, or a flagged string is still in a scoped doc.

Reads only committed files: the conflicts table in BASELINE_TABLE.md, scripts/baseline/claims.json and
the scoped docs (build_baseline_table.SCOPE). Run it after scripts/build_baseline_table.py.
"""

import json
import sys
from pathlib import Path

WT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WT))
from scripts import build_baseline_table as bt  # noqa: E402  (after the path tweak)

TABLE = WT / "docs" / "r2" / "BASELINE_TABLE.md"
HEADER = "| ID | Doc location(s) |"


def conflict_rows(table: Path) -> list[dict[str, str]]:
    """The K-rows of the conflicts table, keyed by its header cells."""
    header: list[str] | None = None
    rows: list[dict[str, str]] = []
    for ln in table.read_text(encoding="utf-8").splitlines():
        if ln.startswith(HEADER):
            header = [c.strip() for c in ln.strip().strip("|").split("|")]
        elif header and ln.startswith("| K"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            rows.append(dict(zip(header, cells, strict=False)))
        elif header and not ln.startswith("|"):
            header = None  # the table has ended
    return rows


def problems(table: Path = TABLE, docs_dir: Path | None = None,
             claims: Path = bt.DATA / "claims.json") -> list[str]:
    docs_dir = docs_dir or table.parent
    found: list[str] = []
    rows = conflict_rows(table)
    if not rows:
        found.append(f"{table.name}: no conflicts table found")
    listed = {r.get("ID", "") for r in rows}
    spec = json.loads(claims.read_text(encoding="utf-8"))["claims"]
    for c in spec:
        if c["id"] not in listed:
            found.append(f"{c['id']}: missing from the conflicts table")
    for r in rows:
        if r.get("Status") != "RESOLVED":
            found.append(f"{r.get('ID')}: status {r.get('Status')!r}, expected RESOLVED")
    for c in spec:  # independent of the builder: the flagged string must be gone from each scoped doc
        for name in bt.SCOPE:
            path = docs_dir / name
            if path.exists() and c["needle"] in path.read_text(encoding="utf-8", errors="ignore"):
                found.append(f"{c['id']}: flagged string {c['needle']!r} still in {name}")
    return found


def main() -> int:
    found = problems()
    for p in found:
        print(p, file=sys.stderr)
    print(f"baseline conflicts: {'OK' if not found else str(len(found)) + ' problem(s)'}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
