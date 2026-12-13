"""Shared fixtures: build a fresh demo store in a temp folder and audit rendered numbers."""
from __future__ import annotations

import os
import re
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo import store  # noqa: E402
from demo.render import fmt_num  # noqa: E402

_TMP = None
_DB = None


def demo_db() -> str:
    """Path to a store built in a temp folder by the real build code (created once)."""
    global _TMP, _DB
    if _DB is None:
        _TMP = tempfile.mkdtemp(prefix="vgpt-test-")
        _DB = os.path.join(_TMP, "vehicle_demo.sqlite")
        store.build_store(_DB)
    return _DB


def cleanup():
    global _TMP, _DB
    if _TMP and os.path.isdir(_TMP):
        shutil.rmtree(_TMP, ignore_errors=True)
    _TMP = _DB = None


# ---------- number audit ------------------------------------------------------------

TIMING_KEYS = {"timings", "query_ms", "model_ms", "total_ms", "covered_seconds_unused"}


def _walk(obj, strings, numbers):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, str):
        strings.append(obj)
        for run in re.findall(r"\d+", obj):
            numbers.add(str(int(run)))
        return
    if isinstance(obj, int):
        numbers.update({str(obj), fmt_num(obj)})
        return
    if isinstance(obj, float):
        for dp in (0, 1, 2):
            numbers.add(str(round(obj, dp)))
            numbers.add(f"{round(obj, dp):,.{dp}f}")
        numbers.add(str(int(round(obj))))
        numbers.add(fmt_num(obj, "%"))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k not in TIMING_KEYS:  # latency is shown in the UI, not in the answer text
                _walk(v, strings, numbers)
        return
    if isinstance(obj, (list, tuple)):
        numbers.add(str(len(obj)))  # counts of list items ("over 5 days")
        for v in obj:
            _walk(v, strings, numbers)


def allowed_numbers(source_obj):
    """Every number a rendered text may show: derived from the result object only."""
    strings, numbers = [], set()
    _walk(source_obj, strings, numbers)
    return strings, numbers


def unexplained_numbers(text: str, source_obj) -> list[str]:
    """Digit runs in ``text`` that do not come from ``source_obj``. Empty list means clean.

    Thousands separators are removed first. A run is explained when it equals a formatted
    number or an integer from the source, or when it is 3+ digits and sits inside an identifier
    string of the source (ids, revisions, hashes, dates).
    """
    strings, numbers = allowed_numbers(source_obj)
    clean = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    bad = []
    for m in re.finditer(r"\d+(?:\.\d+)?", clean):
        tok = m.group(0)
        if tok in numbers or (str(int(tok.split(".")[0])) in numbers and "." not in tok):
            continue
        if len(tok) >= 3 and any(tok in s for s in strings):
            continue
        bad.append(tok)
    return bad
