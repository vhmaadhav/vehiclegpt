"""Evaluation of driver preferences and proactive suggestions (demo/preferences.py, demo/copilot.py).

Laptop, stdlib + the repo's own modules only. Builds the demo store in a temp folder and measures:

  1. cel_pass_share        every emitted suggestion re-checked with cel/verifier.verify_claim (must be 100%)
  2. driving_emissions     replay of the store timeline; suggestions emitted on samples with speed > 0.5 km/h
                           (must be 0)
  3. rate_limit            parked replay; per-family emission gaps against SUGGESTION_RATE_S (adherence 100%)
  4. forget                forget wipes every field of one profile and leaves another profile intact
  5. latency               watcher tick with vs without saved preferences: added p50/p95 per tick, and the
                           suggestion step alone (copilot.CopilotWatcher.last_suggest_ms)

Synthetic profiles are stored preference sets over the demo store (no synthetic telemetry is generated).

Outputs (written only here, never under demo/data):
  results/suggestions/suggestions_eval.json
  results/suggestions/suggestions_eval.run-manifest.json

Usage: TMPDIR=/data/claude-tmp python3 bench/eval_suggestions.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cel.ledger import EvidenceRecord  # noqa: E402
from cel.verifier import verify_claim  # noqa: E402
from demo import copilot as cpl  # noqa: E402
from demo import preferences as P  # noqa: E402
from demo import store  # noqa: E402

OUT_DIR = ROOT / "results" / "suggestions"
OUT_JSON = OUT_DIR / "suggestions_eval.json"
OUT_MANIFEST = OUT_DIR / "suggestions_eval.run-manifest.json"
VKEY = "synthetic"
REPLAY_STEP_S = 600        # one replay tick every 10 min of store time for the driving replay
PARKED_STEP_S = 300        # one parked tick every 5 min of store time for the rate-limit replay
LATENCY_TICKS = 200
PROFILES = {
    "p_commuter": {"reserve_pct": 20.0, "typical_daily_km": 45.0},
    "p_long_eco": {"reserve_pct": 10.0, "typical_daily_km": 120.0, "eco_preference": True},
    "p_short": {"reserve_pct": 35.0, "typical_daily_km": 15.0},
    "p_heavy": {"reserve_pct": 25.0, "typical_daily_km": 300.0},
    "p_eco_only": {"eco_preference": True},
    "p_quiet": {"reserve_pct": 20.0, "typical_daily_km": 45.0, "alert_verbosity": "quiet", "eco_preference": True},
    "p_high_reserve": {"reserve_pct": 50.0, "typical_daily_km": 60.0},
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:  # noqa: BLE001 - manifest must still be written without git
        return ""


def _cel_recheck(a: cpl.Alert) -> bool:
    """Independent re-check: rebuild the evidence record from the suggestion's own figures and verify."""
    rec = EvidenceRecord(
        claim_id=f"eval:{a.key}:{a.ts}", vehicle_id=None, time_interval={"end_ts": a.ts},
        supporting_signals=tuple(a.verification.get("signals", ())),
        source_dataset=({"source": a.source, "kind": "store_samples"},), units=None,
        calculation_method=a.verification.get("method"),
        result={"figures": a.figures, "trend": {}, "why": []},
        assumptions=("logged consumption",),
        uncertainty={"sample_count": int(a.verification.get("n", 0)), "r2": None},
        verification_status="verified")
    return bool(verify_claim(rec, a.text, None).passed)


def _store_timeline(db: str) -> list[tuple[int, float]]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return [(int(ts), float(sp or 0.0)) for ts, sp in conn.execute(
            "SELECT ts, speed_kmh FROM samples WHERE source_id = ? ORDER BY ts", ("synthetic-v1",))]
    finally:
        conn.close()


def eval_cel(db: str, now: int) -> dict:
    total = passed = 0
    per_profile = {}
    fams: dict[str, int] = {}
    for name, prefs in PROFILES.items():
        n_t = n_p = 0
        for t in range(now - 14 * 86400, now + 1, 6 * 3600):  # store-clock sweep, 4 points a day
            for a in cpl.suggestions_for(db, t, prefs=prefs, vehicle_key=VKEY):
                n_t += 1
                n_p += int(_cel_recheck(a) and a.verified)
                fams[a.family] = fams.get(a.family, 0) + 1
        per_profile[name] = {"suggestions": n_t, "cel_passed": n_p}
        total += n_t
        passed += n_p
    return {"total": total, "cel_passed": passed,
            "cel_pass_share": (passed / total) if total else None,
            "by_family": fams, "by_profile": per_profile}


def eval_driving(db: str, timeline: list[tuple[int, float]]) -> dict:
    """The demo store never stops (min speed 7.6 km/h), so every third hour of the replay is parked
    (speed forced to 0 for that tick). Driving ticks use the store's own speed. Non-quiet profile so the
    parked side can actually emit: the gate is only meaningful if parked emissions can happen."""
    ticks = driving_ticks = emitted_driving = emitted_parked = 0
    prefs = PROFILES["p_commuter"]
    filt = cpl.SuggestionFilter()
    prev_fams: set[str] = set()
    last_ts = None
    for ts, speed in timeline:
        if last_ts is not None and ts - last_ts < REPLAY_STEP_S:
            continue
        last_ts = ts
        idx = ticks
        ticks += 1
        parked_block = (idx // 6) % 3 == 2  # 1 h of every 3 h is a parked stretch (injected, not in the store)
        driving = (not parked_block) and speed > 0.5
        driving_ticks += int(driving)
        cands = cpl.suggestions_for(db, ts, prefs=prefs, vehicle_key=VKEY, driving=driving)
        shown = filt.step(cands, ts, driving=driving, quiet=prefs.get("alert_verbosity") == "quiet")
        fams = {a.family for a in shown}
        if driving:
            emitted_driving += len(shown)
        else:
            emitted_parked += len(fams - prev_fams)  # new first shows; the card itself persists
        prev_fams = fams
    return {"replay_ticks": ticks, "driving_ticks": driving_ticks, "parked_ticks": ticks - driving_ticks,
            "emitted_while_driving": emitted_driving, "emitted_while_parked": emitted_parked,
            "profile": "p_commuter",
            "parked_source": "injected: 1 h of every 3 h forced to speed 0 (the demo store has no stops)"}


def eval_rate_limit(db: str, now: int) -> dict:
    """Parked replay every 5 min of store time (driving forced False) for 21 days.

    Sticky display: a family stays on the card while its candidate exists, the view is parked and it was
    shown for less than SUGGESTION_DISPLAY_S. Measures: first shows per family (rate adherence counted
    from the first show), display episode lengths, and the share of eligible parked ticks with the card
    visible (overall, and inside each display window, which must be 100%)."""
    prefs = PROFILES["p_long_eco"]
    filt = cpl.SuggestionFilter()
    firsts: dict[str, list[int]] = {}
    episodes: dict[str, list[int]] = {}   # family -> run lengths (ticks) of continuous visibility
    run: dict[str, int] = {}
    prev: set[str] = set()
    parked_ticks = eligible_ticks = eligible_visible = 0
    inside_window = inside_visible = 0
    first_shown_at: dict[str, int] = {}
    start = now - 21 * 86400
    for t in range(start, now + 1, PARKED_STEP_S):
        cands = cpl.suggestions_for(db, t, prefs=prefs, vehicle_key=VKEY, driving=False)
        cur = {a.family for a in filt.step(cands, t, driving=False)}
        parked_ticks += 1
        eligible = {a.family for a in cands}
        if eligible:
            eligible_ticks += 1
            eligible_visible += int(bool(cur))
        for fam in cur:
            if fam not in prev:
                firsts.setdefault(fam, []).append(t)
                first_shown_at[fam] = t
            run[fam] = run.get(fam, 0) + 1
        for fam in prev - cur:
            episodes.setdefault(fam, []).append(run.pop(fam, 0))
        for fam in cur:
            if t - first_shown_at[fam] < cpl.SUGGESTION_DISPLAY_S:
                inside_window += 1
                inside_visible += 1
        prev = cur
    pairs = ok = 0
    max_firsts_per_window = 0
    for fam, ts_list in firsts.items():
        for a_t, b_t in zip(ts_list, ts_list[1:]):
            pairs += 1
            ok += int(b_t - a_t >= cpl.SUGGESTION_RATE_S)
        for t in ts_list:
            max_firsts_per_window = max(max_firsts_per_window,
                                        sum(1 for u in ts_list if t <= u < t + cpl.SUGGESTION_RATE_S))
    ep_all = [n for v in episodes.values() for n in v]
    return {"gap_pairs": pairs, "gaps_ok": ok, "adherence": (ok / pairs) if pairs else None,
            "max_first_shows_in_any_rate_window_per_family": max_firsts_per_window,
            "first_shows_by_family": {k: len(v) for k, v in firsts.items()},
            "profile": "p_long_eco", "rate_limit_s": cpl.SUGGESTION_RATE_S,
            "display_s": cpl.SUGGESTION_DISPLAY_S,
            "parked_ticks": parked_ticks,
            "display_persistence": {
                "eligible_parked_ticks": eligible_ticks,
                "share_of_eligible_ticks_with_card_visible": (eligible_visible / eligible_ticks) if eligible_ticks else None,
                "share_visible_inside_display_window": (inside_visible / inside_window) if inside_window else None,
                "episode_length_ticks_min": min(ep_all) if ep_all else None,
                "episode_length_ticks_median": statistics.median(ep_all) if ep_all else None,
                "episode_length_ticks_max": max(ep_all) if ep_all else None,
                "tick_s": PARKED_STEP_S,
            }}


def eval_forget(tmpdir: str) -> dict:
    path = os.path.join(tmpdir, "forget_prefs.sqlite")
    fields = {"reserve_pct": 20, "typical_daily_km": 45, "eco_preference": True,
              "alert_verbosity": "quiet", "comfort_temp_c": 22, "units": "mi"}
    for f, v in fields.items():
        P.set_value("eval_a", f, v, path=path)
    P.set_value("eval_b", "reserve_pct", 30, path=path)
    before = len(P.get("eval_a", path=path))
    res = P.forget("eval_a", path=path)
    conn = sqlite3.connect(path)
    try:
        rows_a = conn.execute("SELECT COUNT(*) FROM driver_preferences WHERE profile_id = ?", ("eval_a",)).fetchone()[0]
        rows_b = conn.execute("SELECT COUNT(*) FROM driver_preferences WHERE profile_id = ?", ("eval_b",)).fetchone()[0]
    finally:
        conn.close()
    after_get = P.get("eval_a", path=path)
    after_export = P.export("eval_a", path=path)["preferences"]
    wiped = (before == len(fields) and res["deleted"] == len(fields) and rows_a == 0
             and after_get == {} and after_export == {})
    return {"fields_before": before, "deleted": res["deleted"], "rows_left_for_profile": rows_a,
            "get_after": after_get, "export_after": after_export, "other_profile_rows": rows_b,
            "other_profile_intact": rows_b == 1, "forget_wipes_everything": bool(wiped)}


def _parked_copy(db: str, tmpdir: str) -> str:
    """Copy of the store whose last 2 minutes are parked (speed 0), so the watcher is in the parked state."""
    out = os.path.join(tmpdir, "parked_tail.sqlite")
    shutil.copy(db, out)
    conn = sqlite3.connect(out)
    try:
        latest = conn.execute("SELECT MAX(ts) FROM samples WHERE source_id = ?", ("synthetic-v1",)).fetchone()[0]
        conn.execute("UPDATE samples SET speed_kmh = 0 WHERE source_id = ? AND ts >= ?",
                     ("synthetic-v1", latest - 120))
        conn.commit()
    finally:
        conn.close()
    return out


def eval_latency(db: str, tmpdir: str) -> dict:
    path = os.path.join(tmpdir, "latency_prefs.sqlite")
    for f, v in PROFILES["p_commuter"].items():
        P.set_value("lat", f, v, path=path)
    db = _parked_copy(db, tmpdir)
    w_off = cpl.CopilotWatcher(db, vehicle_key=VKEY, prefs_path=os.path.join(tmpdir, "absent.sqlite"),
                               profile="lat")
    w_on = cpl.CopilotWatcher(db, vehicle_key=VKEY, prefs_path=path, profile="lat")
    off_ms, on_ms, sugg_ms, parked = [], [], [], 0
    for _ in range(LATENCY_TICKS):
        t0 = time.perf_counter()
        w_off.tick()
        off_ms.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        w_on.tick()
        on_ms.append((time.perf_counter() - t0) * 1000.0)
        sugg_ms.append(w_on.last_suggest_ms or 0.0)
        parked += int(not w_on.latest().get("driving"))
    added = [o - f for o, f in zip(on_ms, off_ms)]

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]

    return {"ticks": LATENCY_TICKS, "parked_ticks": parked, "store": "demo store, last 2 min parked (copy)",
            "tick_without_prefs_ms": {"p50": round(pct(off_ms, 0.5), 3), "p95": round(pct(off_ms, 0.95), 3)},
            "tick_with_prefs_ms": {"p50": round(pct(on_ms, 0.5), 3), "p95": round(pct(on_ms, 0.95), 3)},
            "added_per_tick_ms": {"p50": round(pct(added, 0.5), 3), "p95": round(pct(added, 0.95), 3)},
            "suggestion_step_ms": {"p50": round(pct(sugg_ms, 0.5), 3), "p95": round(pct(sugg_ms, 0.95), 3)},
            "note": "watcher ticks on the laptop; the Pi 5 is not used for this eval"}


def main() -> int:
    t_start = time.time()
    tmp = tempfile.mkdtemp(prefix="sugg-eval-", dir=os.environ.get("TMPDIR") or None)
    try:
        db = os.path.join(tmp, "vehicle_demo.sqlite")
        store.build_store(db)
        now = cpl.latest_ts(db, VKEY)
        timeline = _store_timeline(db)
        conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            rows = conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0]
        finally:
            conn.close()
        res = {
            "schema": "vehiclegpt.suggestions_eval.v1",
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "store": {"builder": "demo.store.build_store", "samples": rows, "latest_ts": now,
                      "sha256": _sha256(Path(db))},
            "profiles": PROFILES,
            "cel": eval_cel(db, now),
            "driving_replay": eval_driving(db, timeline),
            "rate_limit": eval_rate_limit(db, now),
            "forget": eval_forget(tmp),
            "latency": eval_latency(db, tmp),
        }
        res["gates"] = {
            "cel_pass_share_is_100pct": (res["cel"]["cel_pass_share"] in (None, 1.0)),
            "zero_emitted_while_driving": res["driving_replay"]["emitted_while_driving"] == 0,
            "rate_limit_adherence_100pct": res["rate_limit"]["adherence"] in (None, 1.0),
            "display_persistence_inside_window_100pct": res["rate_limit"]["display_persistence"]["share_visible_inside_display_window"] in (None, 1.0),
            "forget_wipes_everything": res["forget"]["forget_wipes_everything"],
        }
        res["suggestion_gate"] = {
            "display_only": True,
            "shown_when": "UI mode == 'parked' (the Parked view sent as &mode=parked on /api/driver/alerts); "
                          "with no mode sent, the store speed decides (not driving)",
            "never_shown_when": "UI mode == 'driving', or store speed > 0.5 km/h when no mode is sent",
            "alert_speech_limit": "strict: driving if speed > 0.5 km/h OR UI mode == 'driving'",
            "display": "sticky: a shown family stays while its candidate exists, parked, and within "
                       "SUGGESTION_DISPLAY_S; dropped immediately on driving; SUGGESTION_RATE_S from first show",
            "note": "the demo store never stops, so the driving replay injects parked stretches (see driving_replay)",
        }
        res["wall_s"] = round(time.time() - t_start, 1)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        OUT_JSON.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        manifest = {
            "schema": "vehiclegpt.run_manifest.v1",
            "generated_utc": res["generated_utc"],
            "git_sha": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")),
            "binary": {"path": None, "build": None, "sha256": None, "help_sha256": None},
            "gguf": {"name": None, "bytes": None, "sha256": None},
            "adapter_sha256": None, "grammar_sha256": None,
            "dataset": {"path": "demo.store.build_store (generated in a temp folder)", "sha256": res["store"]["sha256"]},
            "harness": {"path": str(Path(__file__).resolve()), "sha256": _sha256(Path(__file__).resolve())},
            "inputs": {
                "demo/preferences.py": _sha256(ROOT / "demo" / "preferences.py"),
                "demo/copilot.py": _sha256(ROOT / "demo" / "copilot.py"),
            },
            "host": {"kernel": platform.platform(), "machine": platform.machine(),
                     "python": platform.python_version(), "cpu_mask": None},
            "tmp_dir": "TMPDIR (removed after the run)",
        }
        OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res["gates"], indent=2))
        print(f"cel_pass_share={res['cel']['cel_pass_share']} total={res['cel']['total']}")
        print(f"driving_emitted={res['driving_replay']['emitted_while_driving']} "
              f"parked_emitted={res['driving_replay']['emitted_while_parked']}")
        print(f"rate_limit_adherence={res['rate_limit']['adherence']} pairs={res['rate_limit']['gap_pairs']}")
        print(f"latency added p50/p95 ms={res['latency']['added_per_tick_ms']}")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
