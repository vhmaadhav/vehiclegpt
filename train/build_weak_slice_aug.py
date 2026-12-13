#!/usr/bin/env python3
"""Weak-slice augmentation items for the fast_call model (AI-capability fix, Step 2).

Generic sources ONLY. No held-out text (ood_v1, robust, heldout_r2) is read or used:
this module hand-authorships glossaries, templates and frames from general automotive
and Hinglish usage, seeded from the public bench families (data/queries.jsonl is NOT
read either; seeds are synthesised from the tool catalogue itself).

Slices built (the three weak ood slices):
  technician  service-engineer jargon (DTC, slog, SOME/IP, freeze frame, pre-trigger,
               BMS, pack temp, DTE, SoC, kWh/100 km, compressor load) mapped to our
               catalogue signals/events/tools, across all 12 tools
  hinglish     Roman-script Hindi-English code-mixing (batao, dikhao, kitna, kab, kyun,
               pichle hafte, kal, se ... tak word order), across the 8 most-used tools
  distractor   negation/correction frames ("not X, I mean Y", "forget X", "instead of X")
               and hard negatives (nearest-wrong tool and slot phrasings)

Every item is verified at build time: demo.agent.normalise.normalise(question, ref)
must produce exactly the gold dates (and no refusal), else the item is dropped and
counted. Items are split deterministically into train/dev (85/15 per slice+tool,
disjoint questions).

Usage: python3 train/build_weak_slice_aug.py [--out-dir /data/vgpt-train/weak_slice_data]
Writes: aug_items.jsonl (all), aug_train_items.jsonl, aug_dev_items.jsonl, aug_stats.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from demo.agent import normalise as norm_mod  # noqa: E402

REF_DAY = dt.date(2026, 10, 21)  # the synthetic store's reference day (F0)
DAY_MIN, DAY_MAX = dt.date(2026, 10, 1), dt.date(2026, 10, 20)
SEED = 4242

SIGNALS = ("battery_temp_c", "soc_pct", "speed_kmh", "range_km", "energy_kwh_100km", "compressor_power_w")
EVENTS = ("BATTERY_OVERHEAT_WARN", "ADAS_DISENGAGE", "CRUISE_STATE_CHANGE")
SERVICE_TOOLS = ("list_dtcs", "service_availability", "system_log_errors")
ALL_TOOLS = ("signal_daily_mean", "largest_daily_drop", "compare_modes", "explain_change",
             "find_events", "signal_before_event", "pre_event_replay", "list_anomalies",
             "trip_summary") + SERVICE_TOOLS

# ---- technician jargon glossary (generic automotive usage; hand-authored) -------------
# signal synonyms a technician uses
TECH_SIG = {
    "battery_temp_c": ("pack temperature", "BMS temperature reading", "cell temperature", "pack temp"),
    "soc_pct": ("state of charge", "SoC", "BMS reported charge level", "battery level"),
    "speed_kmh": ("vehicle speed", "wheel speed", "road speed", "speed"),
    "range_km": ("DTE", "distance to empty", "usable range", "estimated range"),
    "energy_kwh_100km": ("consumption per 100 km", "kWh per 100 km", "energy consumption figure", "efficiency number"),
    "compressor_power_w": ("compressor power draw", "HVAC compressor load", "compressor power", "coolant pump load"),
}
# event synonyms
TECH_EV = {
    "BATTERY_OVERHEAT_WARN": ("thermal warning", "overheat warning", "HVIL overtemp event", "battery overheat"),
    "ADAS_DISENGAGE": ("ADAS disengagement", "driver takeover", "disengagement event", "takeover"),
    "CRUISE_STATE_CHANGE": ("cruise state change", "ACC state transition", "cruise state"),
}
# service-tool phrasings (the under-trained families)
TECH_SERVICE = {
    "list_dtcs": (
        "Pull the DTCs logged between {s} and {e}.",
        "Read out the fault codes stored from {s} to {e}.",
        "Any trouble codes in the log between {s} and {e}?",
        "Give me the active fault codes for the window {s} to {e}.",
        "List the stored DTCs between {s} and {e}, code and status only.",
    ),
    "service_availability": (
        "Were there any SOME/IP service dropouts between {s} and {e}?",
        "Check ECU service availability from {s} to {e}.",
        "Any SOME/IP service outages in the window {s} to {e}?",
        "Did any ECU services go down between {s} and {e}?",
        "Service availability report, {s} to {e}.",
    ),
    "system_log_errors": (
        "Any error lines in the slog between {s} and {e}?",
        "Show the QNX log errors from {s} to {e}.",
        "Scan the system log for error entries between {s} and {e}.",
        "slog2 error readout for {s} to {e}.",
        "Were there error messages in the system log between {s} and {e}?",
    ),
}
# technician templates for the other nine tools (sig/ev slots are filled with TECH_SIG/TECH_EV)
TECH_TEMPLATES = {
    "signal_daily_mean": (
        "Day-by-day {sig} from {s} to {e}.",
        "Log the {sig} per day between {s} and {e}.",
        "{sig} daily average, {s} to {e}.",
    ),
    "largest_daily_drop": (
        "Biggest day-on-day fall in {sig} between {s} and {e}?",
        "Which date saw the sharpest {sig} drop from {s} to {e}?",
    ),
    "compare_modes": (
        "{sig} city versus highway, {s} to {e}.",
        "Compare {sig} between urban and highway driving from {s} to {e}.",
    ),
    "explain_change": (
        "Attribute the {sig} change between {s} and {e}.",
        "Why did {sig} move between {s} and {e}? Break it down.",
    ),
    "find_events": (
        "Every {ev} between {s} and {e}, with timestamps.",
        "Log all {ev} events from {s} to {e}.",
    ),
    "signal_before_event": (
        "Pre-trigger readout: {sig} for the {n} minutes before the first {ev} on {d}.",
        "Mean {sig} in the {n}-minute pre-trigger window before the {ev} on {d}.",
        "{sig} {n} minutes ahead of the first {ev} on {d}.",
    ),
    "pre_event_replay": (
        "Freeze-frame style replay of the {m}-minute pre-trigger buffer before the {ev} on {d}.",
        "Replay the {m} minutes leading into the {ev} on {d}.",
    ),
    "list_anomalies": (
        "Any anomalies or drift flags between {s} and {e}?",
        "Anomaly and CUSUM drift readout for {s} to {e}.",
    ),
    "trip_summary": (
        "Trip segmentation summary from {s} to {e}.",
        "Break down the trips between {s} and {e}, highway-like versus urban-like.",
    ),
}

# ---- hinglish lexicon and templates (generic code-mixing; hand-authored) -------------
HI_SIG = {
    "battery_temp_c": ("battery temperature", "battery ka temperature", "pack temperature"),
    "soc_pct": ("battery level", "charge kitna bacha", "state of charge"),
    "speed_kmh": ("speed", "raftaar"),
    "range_km": ("estimated range", "range", "kitna challegi"),
    "energy_kwh_100km": ("energy consumption", "100 km mein kitni bijli"),
    "compressor_power_w": ("compressor power", "AC compressor ka load"),
}
HI_EV = {
    "BATTERY_OVERHEAT_WARN": ("overheating warning", "battery garam ho gaya wala warning", "overheat warning"),
    "ADAS_DISENGAGE": ("ADAS takeover", "driver takeover"),
    "CRUISE_STATE_CHANGE": ("cruise state change", "cruise ka state change"),
}
HI_TEMPLATES = {
    "signal_daily_mean": (
        "{s} se {e} tak {sig} ka daily average batao.",
        "{s} se {e} tak {sig} day wise dikhao.",
        "Dekho {s} se {e} tak {sig} kitna tha, per day.",
    ),
    "largest_daily_drop": (
        "{s} se {e} ke beech {sig} sabse zyada kab gira?",
        "{s} se {e} tak {sig} ka biggest drop kis din hua?",
    ),
    "compare_modes": (
        "{s} se {e} tak city aur highway mein {sig} compare karo.",
        "City vs highway {sig}, {s} se {e}, batao.",
    ),
    "find_events": (
        "{s} se {e} tak {ev} kitni baar hua? List dikhao.",
        "{s} se {e} ke beech {ev} kab kab hua?",
    ),
    "signal_before_event": (
        "{d} ko {ev} se pehle {n} minute ka {sig} average kitna tha?",
        "{ev} se {n} minute pehle {sig} kya tha, {d} ko?",
    ),
    "pre_event_replay": (
        "{d} ko {ev} ke pehle {m} minute ka replay dikhao.",
    ),
    "list_dtcs": (
        "{s} se {e} tak ke saare fault codes batao.",
        "DTC list dikhao {s} se {e} tak.",
        "{s} se {e} ke beech trouble codes the kya?",
    ),
    "service_availability": (
        "{s} se {e} tak SOME/IP service down hua kya?",
        "Koi service outage tha {s} se {e} ke beech?",
    ),
    "system_log_errors": (
        "{s} se {e} tak system log mein errors dikhao.",
        "slog mein koi error lines thi {s} se {e} tak?",
    ),
    "explain_change": (
        "{s} se {e} tak {sig} kyun gira? Samjhao.",
    ),
}

# ---- distractor: negation/correction frames + hard negatives -------------------------
# Frame: the wrong-tool reading is negated, the corrected intent is the gold.
# gold is always stated LAST in the correction frame (the corrected intent).
NEGATION_FRAMES = {
    "list_dtcs": "Not the system log errors — the fault codes. Pull the DTCs logged between {s} and {e}.",
    "system_log_errors": "I do not mean the fault codes, I mean the slog errors between {s} and {e}.",
    "service_availability": "Forget the DTC readout; were there any SOME/IP service dropouts between {s} and {e}?",
    "signal_daily_mean": "Instead of the city-versus-highway split, just the day-by-day {sig} from {s} to {e}.",
    "compare_modes": "Not the daily average — {sig} city versus highway from {s} to {e}.",
    "largest_daily_drop": "I don't want the daily mean, I mean the biggest single-day fall in {sig} between {s} and {e}.",
    "find_events": "No signal values — just the {ev} events between {s} and {e}.",
    "trip_summary": "Not the anomaly list — the trip summary from {s} to {e}.",
    "list_anomalies": "Not the DTCs — the anomaly and drift flags between {s} and {e}.",
    "pre_event_replay": "Don't give me the daily average; replay the {m} minutes before the {ev} on {d}.",
}
# Hard negatives: one cue word flips the tool. The gold is the careful reading.
HARD_NEG = {
    # "average ... before an event" looks like signal_daily_mean; gold is the pre-trigger tool
    "signal_before_event": (
        "What was the average {sig} in the {n} minutes before the first {ev} on {d}?",
        "Mean {sig} over the {n} minutes leading up to the {ev} on {d}.",
    ),
    # "consumption/energy" phrasings that must NOT become soc_pct
    "signal_daily_mean_energy": (
        "Daily average energy consumption, kWh per 100 km, from {s} to {e}.",
        "How much energy per 100 km did the car use each day between {s} and {e}?",
    ),
    "signal_daily_mean_soc": (
        "How much charge did the battery hold on average each day between {s} and {e}?",
        "Daily average battery level from {s} to {e}.",
    ),
    # compare vs daily confusion
    "compare_modes": (
        "City driving versus highway: {sig} from {s} to {e}.",
        "Split {sig} by driving mode, city and highway, {s} to {e}.",
    ),
    "signal_daily_mean": (
        "Show {sig} for each day from {s} to {e}.",
        "{sig}, day by day, {s} to {e}.",
    ),
    # trip_summary looks like find_events/daily; largest_daily_drop vs daily mean
    "trip_summary": (
        "Summarise the trips taken between {s} and {e}.",
        "How many trips between {s} and {e}, and how were they driven?",
    ),
    "largest_daily_drop": (
        "On which single day between {s} and {e} did {sig} fall the most?",
        "The biggest one-day decline in {sig}, {s} to {e} — which date?",
    ),
    # service-family confusions phrased with the discriminating keyword present
    "list_dtcs": (
        "List the diagnostic trouble codes between {s} and {e}.",
        "Any active fault codes between {s} and {e}?",
    ),
    "service_availability": (
        "Did any ECU services drop out between {s} and {e}?",
        "SOME/IP service availability between {s} and {e}.",
    ),
    "system_log_errors": (
        "Errors in the system log between {s} and {e}.",
        "QNX slog error lines from {s} to {e}.",
    ),
}


def _day(rng: random.Random, back: int = 0) -> str:
    lo = (DAY_MIN - dt.timedelta(days=back)).toordinal()
    hi = DAY_MAX.toordinal() - back
    return dt.date.fromordinal(rng.randint(lo, hi)).isoformat()


def _window(rng: random.Random, span: tuple[int, int] = (3, 10)) -> tuple[str, str]:
    a = _day(rng)
    d1 = dt.date.fromisoformat(a)
    d2 = d1 + dt.timedelta(days=rng.randint(*span))
    if d2 > DAY_MAX:
        d1, d2 = d2, d1
        if d1 > DAY_MAX:
            d1 = DAY_MAX
    if d1 == d2:
        return d1.isoformat(), d1.isoformat()
    return min(d1, d2).isoformat(), max(d1, d2).isoformat()


def _mk(vtype: str, tool: str, args: dict, question: str, rng: random.Random) -> dict:
    return {"id": f"aug-{vtype}-{tool}-{rng.getrandbits(48):012x}", "vtype": vtype,
            "family": tool, "question": question, "gold_tool": tool, "gold_args": args,
            "source": "generic_glossary_v1"}


def gen_technician(rng: random.Random, per_tool: int = 40) -> list[dict]:
    out: list[dict] = []
    # service tools (the critical under-trained families)
    for tool in SERVICE_TOOLS:
        for i in range(per_tool):
            s, e = _window(rng)
            q = TECH_SERVICE[tool][i % len(TECH_SERVICE[tool])].format(s=s, e=e)
            out.append(_mk("technician", tool, {"start_day": s, "end_day": e}, q, rng))
    # the other nine tools with jargon signal/event names
    for tool, templates in TECH_TEMPLATES.items():
        for i in range(per_tool):
            tmpl = templates[i % len(templates)]
            if tool in ("signal_before_event",):
                sig = rng.choice(SIGNALS)
                ev = rng.choice(EVENTS)
                d, n = _day(rng), rng.choice([5, 10, 15, 20, 30, 45, 60])
                q = tmpl.format(sig=rng.choice(TECH_SIG[sig]), ev=rng.choice(TECH_EV[ev]), d=d, n=n)
                out.append(_mk("technician", tool, {"event_type": ev, "signal": sig,
                                                    "day": d, "minutes_before": n}, q, rng))
            elif tool == "pre_event_replay":
                ev = rng.choice(EVENTS)
                d, m = _day(rng), rng.choice([1, 2, 3, 5])
                q = tmpl.format(ev=rng.choice(TECH_EV[ev]), d=d, m=m)
                out.append(_mk("technician", tool, {"event_type": ev, "day": d, "window_s": m * 60}, q, rng))
            elif tool == "find_events":
                ev = rng.choice(EVENTS)
                s, e = _window(rng)
                q = tmpl.format(ev=rng.choice(TECH_EV[ev]), s=s, e=e)
                out.append(_mk("technician", tool, {"event_type": ev, "start_day": s, "end_day": e}, q, rng))
            elif tool in ("signal_daily_mean", "largest_daily_drop", "compare_modes", "explain_change"):
                sig = rng.choice(SIGNALS)
                s, e = _window(rng)
                q = tmpl.format(sig=rng.choice(TECH_SIG[sig]), s=s, e=e)
                out.append(_mk("technician", tool, {"signal": sig, "start_day": s, "end_day": e}, q, rng))
            else:  # list_anomalies, trip_summary
                s, e = _window(rng)
                q = tmpl.format(s=s, e=e)
                out.append(_mk("technician", tool, {"start_day": s, "end_day": e}, q, rng))
    return out


def gen_hinglish(rng: random.Random, total: int = 300) -> list[dict]:
    out: list[dict] = []
    tools = list(HI_TEMPLATES)
    per_tool = max(1, total // len(tools))
    for tool in tools:
        templates = HI_TEMPLATES[tool]
        for i in range(per_tool):
            tmpl = templates[i % len(templates)]
            if tool in ("signal_daily_mean", "largest_daily_drop", "compare_modes", "explain_change"):
                sig = rng.choice(list(HI_SIG))
                s, e = _window(rng)
                q = tmpl.format(sig=rng.choice(HI_SIG[sig]), s=s, e=e)
                out.append(_mk("hinglish", tool, {"signal": sig, "start_day": s, "end_day": e}, q, rng))
            elif tool == "find_events":
                ev = rng.choice(list(HI_EV))
                s, e = _window(rng)
                q = tmpl.format(ev=rng.choice(HI_EV[ev]), s=s, e=e)
                out.append(_mk("hinglish", tool, {"event_type": ev, "start_day": s, "end_day": e}, q, rng))
            elif tool == "signal_before_event":
                sig = rng.choice(list(HI_SIG))
                ev = rng.choice(list(HI_EV))
                d, n = _day(rng), rng.choice([10, 15, 20, 30])
                q = tmpl.format(sig=rng.choice(HI_SIG[sig]), ev=rng.choice(HI_EV[ev]), d=d, n=n)
                out.append(_mk("hinglish", tool, {"event_type": ev, "signal": sig,
                                                  "day": d, "minutes_before": n}, q, rng))
            elif tool == "pre_event_replay":
                ev = rng.choice(list(HI_EV))
                d, m = _day(rng), rng.choice([1, 2, 3])
                q = tmpl.format(ev=rng.choice(HI_EV[ev]), d=d, m=m)
                out.append(_mk("hinglish", tool, {"event_type": ev, "day": d, "window_s": m * 60}, q, rng))
            elif tool in SERVICE_TOOLS:
                s, e = _window(rng)
                q = tmpl.format(s=s, e=e)
                out.append(_mk("hinglish", tool, {"start_day": s, "end_day": e}, q, rng))
    return out


def gen_distractor(rng: random.Random, total: int = 420) -> list[dict]:
    out: list[dict] = []
    # negation/correction frames over all ten framed tools
    for tool, tmpl in NEGATION_FRAMES.items():
        for i in range(30):
            if "{d}" in tmpl and "{m}" in tmpl:
                ev = rng.choice(EVENTS)
                d, m = _day(rng), rng.choice([1, 2, 3])
                q = tmpl.format(ev=rng.choice(TECH_EV[ev]), d=d, m=m)
                out.append(_mk("distractor", tool, {"event_type": ev, "day": d, "window_s": m * 60}, q, rng))
            else:
                s, e = _window(rng)
                if tool == "find_events":
                    ev = rng.choice(EVENTS)
                    q = tmpl.format(ev=rng.choice(TECH_EV[ev]), s=s, e=e)
                    out.append(_mk("distractor", tool, {"event_type": ev, "start_day": s, "end_day": e}, q, rng))
                    continue
                sig = rng.choice(SIGNALS)
                q = tmpl.format(sig=rng.choice(TECH_SIG[sig]), s=s, e=e)
                args = {"signal": sig, "start_day": s, "end_day": e}
                if tool in SERVICE_TOOLS or tool in ("list_anomalies", "trip_summary"):
                    args = {"start_day": s, "end_day": e}
                out.append(_mk("distractor", tool, args, q, rng))
    # hard negatives
    hn_plan = [
        ("signal_before_event", HARD_NEG["signal_before_event"], 30, "pair"),
        ("signal_daily_mean", HARD_NEG["signal_daily_mean_energy"] + HARD_NEG["signal_daily_mean_soc"]
         + HARD_NEG["signal_daily_mean"], 45, "energy_soc_daily"),
        ("compare_modes", HARD_NEG["compare_modes"], 30, "pair"),
        ("largest_daily_drop", HARD_NEG["largest_daily_drop"], 30, "pair"),
        ("trip_summary", HARD_NEG["trip_summary"], 15, "plain"),
        ("list_dtcs", HARD_NEG["list_dtcs"], 15, "plain"),
        ("service_availability", HARD_NEG["service_availability"], 15, "plain"),
        ("system_log_errors", HARD_NEG["system_log_errors"], 15, "plain"),
    ]
    for tool, tmpls, n, kind in hn_plan:
        for i in range(n):
            tmpl = tmpls[i % len(tmpls)]
            if kind == "pair" and tool == "signal_before_event":
                sig = rng.choice(SIGNALS)
                ev = rng.choice(EVENTS)
                d, nn = _day(rng), rng.choice([5, 10, 15, 20, 30])
                q = tmpl.format(sig=rng.choice(TECH_SIG[sig]), ev=rng.choice(TECH_EV[ev]), d=d, n=nn)
                out.append(_mk("distractor", tool, {"event_type": ev, "signal": sig,
                                                    "day": d, "minutes_before": nn}, q, rng))
            elif kind in ("pair", "energy_soc_daily"):
                sig = "energy_kwh_100km" if "energy per 100 km" in tmpl or "kWh per 100 km" in tmpl \
                    else ("soc_pct" if ("charge" in tmpl or "battery level" in tmpl) else rng.choice(SIGNALS))
                s, e = _window(rng)
                q = tmpl.format(sig=rng.choice(TECH_SIG[sig]), s=s, e=e)
                out.append(_mk("distractor", tool, {"signal": sig, "start_day": s, "end_day": e}, q, rng))
            else:
                s, e = _window(rng)
                q = tmpl.format(s=s, e=e)
                out.append(_mk("distractor", tool, {"start_day": s, "end_day": e}, q, rng))
    return out


def verify_item(item: dict) -> str | None:
    """Return None when the item's question normalises to exactly its gold args, else the reason."""
    nq = norm_mod.normalise(item["question"], reference=REF_DAY)
    if nq.refusal:
        return f"refusal: {nq.refusal[:80]}"
    gold, pred = item["gold_args"], {}
    days = sorted(set(nq.dates))
    if not days:
        return "no dates normalised"
    if "day" in gold:
        if days[-1] != gold["day"]:
            return f"day mismatch {days[-1]} != {gold['day']}"
        pred = {"day": gold["day"]}
    else:
        if days[0] != gold.get("start_day") or days[-1] != gold.get("end_day"):
            return f"window mismatch {days} != [{gold.get('start_day')}, {gold.get('end_day')}]"
        pred = {"start_day": gold["start_day"], "end_day": gold["end_day"]}
    for k in ("signal", "event_type", "minutes_before", "window_s"):
        if k in gold:
            pred[k] = gold[k]
    if item.get("gold_tool") == "pre_event_replay" and "window_s" in gold:
        from demo.agent import fast_call as fc_mod

        m_sec = fc_mod._SECONDS_RE.search(nq.text)
        m_min = fc_mod._MINUTES_RE.search(nq.text)
        expected_win = int(m_sec.group(1)) if m_sec else (int(m_min.group(1)) * 60 if m_min else 180)
        expected_win = max(10, min(3600, expected_win))
        if int(gold["window_s"]) != expected_win:
            return f"window_s unit mismatch: gold={gold['window_s']} != parsed={expected_win}"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default="/data/vgpt-train/weak_slice_data")
    ap.add_argument("--dev-frac", type=float, default=0.15)
    args = ap.parse_args(argv)
    rng = random.Random(SEED)

    items = []
    items += gen_technician(rng)
    items += gen_hinglish(rng)
    items += gen_distractor(rng)

    # verify against the real normaliser; drop and count failures
    kept, dropped = [], {}
    for it in items:
        reason = verify_item(it)
        if reason is None:
            kept.append(it)
        else:
            dropped[it["vtype"]] = dropped.get(it["vtype"], 0) + 1
            if len(dropped) < 200:
                dropped.setdefault("_examples", []).append(f"{it['id']}: {reason}")
    # dedupe on question text
    seen, deduped = set(), []
    for it in kept:
        key = " ".join(it["question"].lower().split())
        if key not in seen:
            seen.add(key)
            deduped.append(it)

    # deterministic train/dev split per (vtype, tool), no shared questions
    buckets: dict[tuple, list[dict]] = {}
    for it in deduped:
        buckets.setdefault((it["vtype"], it["family"]), []).append(it)
    train, dev = [], []
    for key in sorted(buckets):
        pool = buckets[key]
        pool.sort(key=lambda it: hashlib.sha256(it["id"].encode()).hexdigest())
        n_dev = max(1, int(round(len(pool) * args.dev_frac)))
        dev.extend(pool[:n_dev])
        train.extend(pool[n_dev:])

    out = os.path.abspath(args.out_dir)
    os.makedirs(out, exist_ok=True)
    for name, rows in (("aug_items.jsonl", deduped), ("aug_train_items.jsonl", train),
                       ("aug_dev_items.jsonl", dev)):
        with open(os.path.join(out, name), "w", encoding="utf-8") as fh:
            for it in rows:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")

    def _counts(rows):
        c: dict[str, int] = {}
        for it in rows:
            c[it["vtype"]] = c.get(it["vtype"], 0) + 1
        return dict(sorted(c.items()))

    stats = {
        "generated": len(items), "verified_kept": len(kept), "dropped": {k: v for k, v in dropped.items() if k != "_examples"},
        "drop_examples": dropped.get("_examples", [])[:20],
        "deduped": len(deduped), "train": len(train), "dev": len(dev),
        "train_by_vtype": _counts(train), "dev_by_vtype": _counts(dev),
        "reference_day": REF_DAY.isoformat(), "seed": SEED,
        "sources": "hand-authored generic glossaries and templates; no ood/robust/heldout text read",
    }
    with open(os.path.join(out, "aug_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
