"""Shared Brief 5 fixture: one replayed demo store per process, built in a temp folder.

Not a test module (no test_ prefix). Used by tests/test_brief5_*.py.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scenarios import engine as E  # noqa: E402
from scenarios import replay_store as RS  # noqa: E402
from scenarios import to_ingest as TI  # noqa: E402

NAME = "brief5_demo"
_TMP = None
_INFO = None


def replay_db() -> dict:
    """Build (once) the store through the ingest replay. Returns the replay_store.build() info."""
    global _TMP, _INFO
    if _INFO is None:
        _TMP = tempfile.mkdtemp(prefix="b5-db-")
        scn = E.load_scenario(os.path.join(ROOT, "scenarios", "yaml", f"{NAME}.yaml"))
        recs = E.simulate(scn)["records"]
        scenario_jsonl = os.path.join(_TMP, f"{NAME}.jsonl")
        with open(scenario_jsonl, "w", encoding="utf-8") as fh:
            for rec in recs:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        ingest_records, _report = TI.convert(recs)
        ingest = os.path.join(_TMP, f"{NAME}.ingest.jsonl")
        with open(ingest, "w", encoding="utf-8") as fh:
            for rec in ingest_records:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        db = os.path.join(_TMP, f"{NAME}.sqlite")
        _INFO = RS.build(NAME, ingest_path=ingest, db_path=db, can_mode="udp")
        _INFO["scenario_jsonl"] = scenario_jsonl
        from demo import physics_cache as PC
        conn = sqlite3.connect(db)
        try:
            PC.build(conn, _INFO["source_id"])
        finally:
            conn.close()
    return _INFO


def cleanup() -> None:
    global _TMP, _INFO
    if _TMP and os.path.isdir(_TMP):
        shutil.rmtree(_TMP, ignore_errors=True)
    _TMP = _INFO = None
