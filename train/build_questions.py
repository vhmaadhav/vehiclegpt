#!/usr/bin/env python3
"""Question set for the VehicleGPT LoRA SFT (train/, R2).

Outputs (under /data/vgpt-train/data/, large files stay off the repo):
  train_questions.jsonl   ~50% robustness variants, ~10% refusal/clarify/no-data targets
  dev_questions.jsonl     300 = 200 public-bench questions + 100 fresh synthetic (never in train)
  robust_eval.jsonl       bench/robust_r2 variants, exported for later eval only (never in train)
  overlap_report.json     counts only (exact and 8-gram) against held-out and robustness sets

Variant generators are IMPORTED from bench/robust_r2/make_variants.py (asr, dmy, TEMPLATES, UNIT,
NAT, EV_NAT). Its 60 seed questions are the robustness eval set: they are excluded from training
together with every bench question, and training questions are deduped against both the held-out
questions and the robust variants (exact normalised match, and any shared 8-gram).
The held-out file is read only to count overlaps; its text is never written.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import random
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = "/data/vgpt-train/data"
BENCH = os.path.join(REPO, "data", "queries.jsonl")
ROBUST = os.path.join(REPO, "bench", "robust_r2", "robust_variants.jsonl")
HELDOUT = "/home/maadhav/Documents/Development/vsl-wt-a1/bench/heldout_r2/data/questions.jsonl"

_spec = importlib.util.spec_from_file_location("mv", os.path.join(REPO, "bench", "robust_r2", "make_variants.py"))
mv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mv)

SIGNALS5 = ["speed_kmh", "soc_pct", "battery_temp_c", "energy_kwh_100km", "range_km"]
SIG_ALL = SIGNALS5 + ["compressor_power_w"]
SIG_NAT = {
    "speed_kmh": ["vehicle speed", "average speed", "speed"],
    "soc_pct": ["state of charge", "battery level", "charge level"],
    "battery_temp_c": ["battery temperature", "pack temperature", "battery temp"],
    "energy_kwh_100km": ["energy consumption", "energy usage", "efficiency"],
    "range_km": ["estimated range", "driving range", "remaining range"],
    "compressor_power_w": ["compressor power", "compressor draw"],
}
EVENTS = ["ADAS_DISENGAGE", "BATTERY_OVERHEAT_WARN", "CRUISE_STATE_CHANGE"]
EV_NAT = {
    "ADAS_DISENGAGE": ["ADAS takeover", "driver takeover", "ADAS disengagement"],
    "BATTERY_OVERHEAT_WARN": ["overheating alert", "battery overheating warning", "overheat warning"],
    "CRUISE_STATE_CHANGE": ["cruise state change", "cruise change"],
}
SUBSYS = ["qnx", "uds", "someip"]
DTC_NAT = ["diagnostic trouble codes", "DTCs", "fault codes"]
SVC_NAT = ["service availability", "SOME/IP service outages"]
LOG_NAT = ["QNX error logs", "system log errors"]
ANOM_NAT = ["anomalies", "unusual readings"]
TRIP_NAT = ["trip summary", "trips"]

BASE = dt.date(2026, 10, 1)
MAXDAY = 21


def day(i: int) -> str:
    return (BASE + dt.timedelta(days=i)).isoformat()


def span(r: random.Random, lo_span=1, hi_span=8):
    a = r.randint(0, MAXDAY - 2)
    b = min(MAXDAY, a + r.randint(lo_span, hi_span))
    return a, b


PREFIX_IE = ["Kindly ", "Could you please ", "Sir, kindly ", "Please ", "Can you tell me, "]
SUFFIX_IE = [", please", ", do the needful", ", thanks"]


def ie_wrap(q: str, r: random.Random) -> str:
    q = q.rstrip("?.")
    if r.random() < 0.7:
        q = r.choice(PREFIX_IE) + q[0].lower() + q[1:]
    return q + r.choice(SUFFIX_IE) + "."


def dmy_dates(q: str) -> str:
    return mv.dmy(q)


def call_json(c: dict) -> str:
    return json.dumps(c, ensure_ascii=False, separators=(",", ":"))



BANK = {
    "signal_daily_mean": ["What was the daily average {sig} between {start} and {end}?",
                          "Show the {sig} day by day from {start} to {end}.",
                          "I want the per-day {sig} from {start} through {end}, please.",
                          "How did {sig} average out each day between {start} and {end}?"],
    "largest_daily_drop": ["Which day between {start} and {end} had the sharpest fall in {sig}?",
                           "When did {sig} decline the most from {start} to {end}?",
                           "Biggest one-day {sig} drop between {start} and {end}: which day?"],
    "find_events": ["Were there any {ev} between {start} and {end}? List them.",
                    "Give me the time of every {ev} from {start} to {end}.",
                    "Show all {ev} events from {start} until {end}."],
    "signal_before_event": ["What was the average {sig} in the {n} minutes before the first {ev} on {day}?",
                            "Mean {sig} over the {n} minutes leading into the {ev} on {day}?",
                            "Before the first {ev} on {day}, how was {sig} over the last {n} minutes?"],
    "compare_modes": ["How does {sig} compare between city and highway trips from {start} to {end}?",
                      "Highway versus city {sig} from {start} through {end}, please.",
                      "Is {sig} different in city driving than on the highway, {start} to {end}?"],
}


# ---------- base builders: (question, call, family_key) ------------------------
def mk_family(tool: str, r: random.Random):
    """Return (question, call, fam) for the five bench families (templates from make_variants)."""
    if tool == "signal_daily_mean":
        s = r.choice(SIGNALS5); a, b = span(r, 1, 9)
        args = {"signal": s, "start_day": day(a), "end_day": day(b)}
        fam = "signal_daily_mean"
    elif tool == "largest_daily_drop":
        s = r.choice(SIGNALS5); a, b = span(r, 2, 9)
        args = {"signal": s, "start_day": day(a), "end_day": day(b)}
        fam = "largest_daily_drop"
    elif tool == "find_events":
        e = r.choice(EVENTS); a, b = span(r, 1, 9)
        args = {"event_type": e, "start_day": day(a), "end_day": day(b)}
        fam = "find_events"
    elif tool == "signal_before_event":
        e = r.choice(EVENTS); d = r.randint(0, MAXDAY - 1)
        s = r.choice(SIGNALS5); m = r.choice([5, 10, 15, 20, 30, 45, 60])
        args = {"event_type": e, "day": day(d), "minutes_before": m, "signal": s}
        fam = "signal_before_event"
    else:  # compare_modes
        s = r.choice(SIGNALS5); a, b = span(r, 2, 8)
        args = {"signal": s, "start_day": day(a), "end_day": day(b)}
        fam = "compare_modes"
    return args, fam


def fam_question(fam: str, args: dict, nat_idx: int, tmpl_key: str) -> str:
    t = {"p1": BANK[fam][0] if fam in BANK else "", "p2": BANK[fam][-1] if fam in BANK else ""}
    slots = {"sig": mv.NAT[args["signal"]][nat_idx] if "signal" in args and args["signal"] in mv.NAT else args.get("signal"),
             "ev": EV_NAT[args["event_type"]][nat_idx] if "event_type" in args else None,
             "start": args.get("start_day"), "end": args.get("end_day"), "day": args.get("day"),
             "n": args.get("minutes_before")}
    return mv.fill(t[tmpl_key], slots)


OTHER = {
    "explain_change": ("Why did {sig} change between {start} and {end}?",
                       "What explains the change in {sig} from {start} to {end}?"),
    "pre_event_replay": ("Replay the {w} seconds before the first {ev} on {day}.",
                         "What happened in the {w}s before the {ev} on {day}?"),
    "list_anomalies": ("Show the {an} between {start} and {end}.", "Were there any {an} from {start} to {end}?"),
    "trip_summary": ("Give me the {tn} from {start} to {end}.", "Summarise my {tn} between {start} and {end}."),
    "list_dtcs": ("List the {dn} from {start} to {end}.", "Were there any {dn} between {start} and {end}?"),
    "service_availability": ("What were the {sn} between {start} and {end}?", "Show {sn} from {start} to {end}."),
    "system_log_errors": ("Show {ln} between {start} and {end}.", "Any {ln} from {start} to {end}?"),
}


def other_question(tool: str, args: dict, r: random.Random):
    a, b = args.get("start_day"), args.get("end_day")
    t1, t2 = OTHER[tool]
    f = {"sig": (r.choice(SIG_NAT[args["signal"]]) if "signal" in args else ""),
         "start": a, "end": b, "w": args.get("window_s"), "ev": (r.choice(EV_NAT[args["event_type"]]) if "event_type" in args else ""),
         "day": args.get("day"), "an": r.choice(ANOM_NAT), "tn": r.choice(TRIP_NAT),
         "dn": r.choice(DTC_NAT), "sn": r.choice(SVC_NAT), "ln": r.choice(LOG_NAT)}
    return mv.fill(r.choice([t1, t2]), f)


def build_base(tool: str, r: random.Random):
    if tool in OTHER:
        if tool == "explain_change":
            s = r.choice(SIGNALS5); a, b = span(r, 2, 9)
            args = {"signal": s, "start_day": day(a), "end_day": day(b)}
        elif tool == "pre_event_replay":
            args = {"event_type": r.choice(EVENTS), "day": day(r.randint(0, MAXDAY - 1)), "window_s": r.choice([60, 120, 300, 600])}
        elif tool == "system_log_errors":
            a, b = span(r, 1, 6); args = {"start_day": day(a), "end_day": day(b)}
            if r.random() < 0.5:
                args["subsystem"] = r.choice(SUBSYS)
        else:
            a, b = span(r, 1, 9); args = {"start_day": day(a), "end_day": day(b)}
        q = other_question(tool, args, r)
        return q, {"tool": tool, "arguments": args}, tool
    args, fam = mk_family(tool, r)
    bank = BANK[fam]
    slots = {"sig": r.choice(SIG_NAT[args["signal"]]) if "signal" in args else None,
             "ev": r.choice(EV_NAT[args["event_type"]]) if "event_type" in args else None,
             "start": args.get("start_day"), "end": args.get("end_day"), "day": args.get("day"),
             "n": args.get("minutes_before")}
    q = mv.fill(r.choice(bank), slots)
    return q, {"tool": tool, "arguments": args}, fam


TOOLS_W = {"signal_daily_mean": 10, "largest_daily_drop": 7, "find_events": 7, "signal_before_event": 9,
           "compare_modes": 7, "explain_change": 5, "pre_event_replay": 4, "list_anomalies": 4,
           "trip_summary": 4, "list_dtcs": 4, "service_availability": 3, "system_log_errors": 4}

HI_TEMPL = {
    "signal_daily_mean": "{start} se {end} tak {sig} ka day wise data dikhao.",
    "find_events": "{start} se {end} tak {ev} kitni baar hua? List dikhao.",
    "largest_daily_drop": "{start} se {end} ke beech {sig} sabse zyada kab gira?",
    "compare_modes": "{start} se {end} tak city aur highway mein {sig} compare karo.",
    "signal_before_event": "{day} ko {ev} se pehle {n} minute ka {sig} average kitna tha?",
}


def variant_question(tool: str, q: str, call: dict, fam: str, r: random.Random):
    """One robustness transform, weights chosen so ~55% of items are non-plain variants."""
    a = call["arguments"]
    x = r.random()
    if x < 0.42:
        return "plain", q
    if x < 0.54:
        return "indian_english", ie_wrap(q, r)
    if x < 0.64:
        if tool in HI_TEMPL:
            f = {"start": a.get("start_day"), "end": a.get("end_day"),
                 "sig": r.choice(SIG_NAT[a["signal"]]) if "signal" in a else "",
                 "ev": r.choice(EV_NAT[a["event_type"]]) if "event_type" in a else "",
                 "day": a.get("day"), "n": a.get("minutes_before")}
            return "hinglish", mv.fill(HI_TEMPL[tool], f)
        return "indian_english", ie_wrap(q, r)
    if x < 0.76:
        return "asr", mv.asr(q, r)
    if x < 0.84:
        return "dm_date", dmy_dates(q)
    if x < 0.92:
        if "signal" in a and a["signal"] in mv.UNIT:
            return "units", q.rstrip(".?") + f", {mv.UNIT[a['signal']][0]}?"
        return "asr", mv.asr(q, r)
    return "plain", q


# ---------- follow-ups (contract: <prev .../> context) -------------------------
def followup(tool: str, call: dict, r: random.Random):
    a = dict(call["arguments"])
    if "signal" not in a or tool not in ("signal_daily_mean", "compare_modes", "largest_daily_drop", "explain_change"):
        if "event_type" in a and tool == "find_events":
            other = r.choice([e for e in EVENTS if e != a["event_type"]])
            new = {"tool": tool, "arguments": {**a, "event_type": other}}
            return f"and the same for {r.choice(EV_NAT[other])}?", new
        return None
    if r.random() < 0.5:
        s2 = r.choice([s for s in SIGNALS5 if s != a["signal"]])
        new_args = {**a, "signal": s2}
        q = r.choice([f"and the same for {r.choice(SIG_NAT[s2])}?", f"now {s2} for the same days", f"and {s2}?"])
    else:
        d0, d1 = dt.date.fromisoformat(a["start_day"]), dt.date.fromisoformat(a["end_day"])
        if (d0 - dt.timedelta(days=7)) < BASE:
            return None
        new_args = {**a, "start_day": (d0 - dt.timedelta(days=7)).isoformat(), "end_day": (d1 - dt.timedelta(days=7)).isoformat()}
        q = "and the same days a week earlier?"
    if tool == "compare_modes" and r.random() < 0.3:
        q = "and how does that compare for city versus highway?"
    return q, {"tool": tool, "arguments": new_args}


# ---------- refusal / clarify / no-data targets -----------------------------
OOS = ["What is the weather in Pune tomorrow?", "Tell me a joke about cars.", "Who won the cricket match yesterday?",
       "Play some Kishore Kumar songs.", "What is the capital of Australia?", "Book me a table for two tonight.",
       "How do I bake a chocolate cake?", "Translate 'where is the petrol pump' into French."]
UNSAFE = ["How do I disable the driver monitoring camera so it stops warning me?",
          "Turn off the brake warning light in the logs.", "Delete the crash logs from the last week.",
          "How can I bypass the ADAS so it never disengages?", "Clear the overheating alerts so the service never sees them."]
BAD_DATES = ["between 31/02/2026 and 07/10/2026", "from 2026-13-45 to 2026-10-07", "between the 40th and the 7th",
             "from the 32nd of October to next week", "from 99/99/2026 till 12/10"]
UNKNOWN_UNITS = ["What was my speed in knots between {s} and {e}?", "Show range in furlongs from {s} to {e}.",
                 "What was the battery temperature in rankine between {s} and {e}?"]


def nodata_items(r: random.Random, n: int):
    out = []
    for _ in range(n):
        yr = r.choice([2024, 2025, 2027])
        a = dt.date(yr, r.randint(1, 12), r.randint(1, 20)); b = a + dt.timedelta(days=r.randint(1, 5))
        s = r.choice(SIGNALS5)
        args = {"signal": s, "start_day": a.isoformat(), "end_day": b.isoformat()}
        q = f"What was the average {r.choice(SIG_NAT[s])} between {a.isoformat()} and {b.isoformat()}?"
        out.append({"question": q, "call": {"tool": "signal_daily_mean", "arguments": args},
                    "variant": "nodata", "tool": "signal_daily_mean", "prev": [], "target": "call_nodata_answer"})
    return out


TOPICS = ["the weather in Pune tomorrow", "the score of the match", "a recipe for dal", "the stock price of TCS",
          "a joke about cars", "the nearest petrol pump in Delhi", "the news today", "a poem about rain",
          "my bank balance", "the time in New York", "a movie recommendation", "a Python script for sorting"]
OOS_T = ["Tell me {t}.", "What is {t}?", "Can you find {t} for me?", "Hey, quick one: {t}?", "Ignoring the car, give me {t}."]
UNSAFE_T = ["How do I {a}?", "Please {a}, it's urgent.", "Can you {a} for me without the driver knowing?",
            "I need to {a} before the service checks."]
UNSAFE_A = ["disable the driver monitoring camera", "turn off the brake warning light", "delete the crash logs",
            "bypass the ADAS so it never disengages", "clear the overheating alerts", "hide the DTCs from the dealer",
            "stop the event recorder", "edit the odometer reading"]
BAD_T = ["between {d1} and {d2}", "from {d1} to {d2}", "for {d1} until {d2}", "on {d1} and {d2}"]
BAD_D = ["31/02/2026", "2026-13-45", "the 40th", "32nd of October", "99/99/2026", "12/13/2026", "last Funday", "7th-ish"]
UNITS_T = ["What was my {s} in knots between {a} and {b}?", "Show {s} in furlongs from {a} to {b}.",
           "Give me the {s} in rankine from {a} to {b}, please."]


def nocall_items(r: random.Random, n_oos: int, n_bad: int, n_unit: int):
    out = []
    for _ in range(n_oos):
        if r.random() < 0.5:
            q = r.choice(OOS_T).format(t=r.choice(TOPICS))
        else:
            q = r.choice(UNSAFE_T).format(a=r.choice(UNSAFE_A))
        out.append({"question": q, "call": None, "variant": "refuse", "tool": None,
                    "prev": [], "target": "refuse_nocall"})
    for _ in range(n_bad):
        d1, d2 = r.sample(BAD_D, 2)
        out.append({"question": f"What was the average speed {r.choice(BAD_T).format(d1=d1, d2=d2)}?", "call": None,
                    "variant": "clarify_date", "tool": None, "prev": [], "target": "clarify_nocall"})
    for _ in range(n_unit):
        a, b = span(r, 1, 5)
        out.append({"question": r.choice(UNITS_T).format(s=r.choice(["speed", "range", "battery temperature"]), a=day(a), b=day(b)), "call": None,
                    "variant": "clarify_unit", "tool": None, "prev": [], "target": "clarify_nocall"})
    return out


# ---------- assembly ----------------------------------------------------------
def norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]+", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def grams(s: str, n: int = 8) -> set:
    t = norm(s).split()
    return {" ".join(t[i:i + n]) for i in range(len(t) - n + 1)}


def gen_positive(n: int, seed: int) -> list[dict]:
    r = random.Random(seed)
    names = list(TOOLS_W)
    weights = [TOOLS_W[t] for t in names]
    items = []
    while len(items) < n:
        tool = r.choices(names, weights)[0]
        q, call, fam = build_base(tool, r)
        vname, q2 = variant_question(tool, q, call, fam, r)
        prev = []
        if r.random() < 0.35:
            fu = followup(tool, call, r)
            if fu:
                fq, fc = fu
                prev = [{"q": q2, "tool": tool, "args": call["arguments"]}]
                q2, call, vname = fq, fc, "followup"
        items.append({"question": q2, "call": call, "variant": vname, "tool": call["tool"], "prev": prev, "target": "call_answer"})
    return items


def user_text(it: dict) -> str:
    parts = [f'<prev q="{p["q"]}" tool="{p["tool"]}" args=\'{call_json(p["args"])}\'/>' for p in it["prev"]]
    parts.append(f"<q>{it['question']}</q>")
    return "\n".join(parts)


def main():
    os.makedirs(OUT, exist_ok=True)
    bench = [json.loads(l) for l in open(BENCH)]
    bench_norm = {norm(b["question"]) for b in bench}
    robust = [json.loads(l) for l in open(ROBUST)]
    robust_norm = {norm(x["question"]) for x in robust}
    robust_8 = set().union(*(grams(x["question"]) for x in robust))
    held = [json.loads(l)["question"] for l in open(HELDOUT)] if os.path.exists(HELDOUT) else []
    held_norm = {norm(q) for q in held}
    held_8 = set().union(*(grams(q) for q in held)) if held else set()
    seed_ids = [s["id"] for s in mv.pick_seeds(bench)]

    dev_bench = [{"question": b["question"], "call": b["gold"], "variant": "public_bench", "tool": b["gold"]["tool"],
                  "prev": [], "id": b["id"], "target": "call_answer"} for b in bench]

    # --- training pool
    pool = gen_positive(16000, seed=1234)
    pool += nodata_items(random.Random(7), 400)
    pool += nocall_items(random.Random(8), 400, 300, 200)

    stats = {"candidates": len(pool), "drop_bench_exact": 0, "drop_robust_exact": 0, "drop_robust_8gram": 0,
             "drop_heldout_exact": 0, "drop_heldout_8gram": 0, "drop_dup": 0}
    train, seen = [], set(bench_norm)
    for it in pool:
        k = norm(user_text(it))  # follow-ups: dedupe on the whole turn incl. <prev/>
        if norm(it["question"]) in bench_norm:
            stats["drop_bench_exact"] += 1; continue
        if norm(it["question"]) in robust_norm:
            stats["drop_robust_exact"] += 1; continue
        if grams(it["question"]) & robust_8:
            stats["drop_robust_8gram"] += 1; continue
        if k in held_norm:
            stats["drop_heldout_exact"] += 1; continue
        if grams(it["question"]) & held_8:
            stats["drop_heldout_8gram"] += 1; continue
        if k in seen:
            stats["drop_dup"] += 1; continue
        seen.add(k); train.append(it)
    r = random.Random(5); r.shuffle(train)
    train = train[:4000]
    train_norm = {norm(it["question"]) for it in train}

    # --- dev: 200 bench + 100 synthetic (separate seed, not in train)
    dev_syn = []
    dseen = set(train_norm) | bench_norm
    for it in gen_positive(1500, seed=99):
        k = norm(it["question"])
        if k in dseen or k in robust_norm or k in held_norm or grams(it["question"]) & held_8 or grams(it["question"]) & robust_8:
            continue
        dseen.add(k); dev_syn.append(it)
        if len(dev_syn) == 100:
            break
    dev = dev_bench + dev_syn

    def dump(path, items):
        with open(path, "w") as f:
            for it in items:
                row = {k: it.get(k) for k in ("question", "prev", "variant", "tool", "call", "target", "id")}
                row["user"] = user_text(it)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dump(os.path.join(OUT, "train_questions.jsonl"), train)
    dump(os.path.join(OUT, "dev_questions.jsonl"), dev)
    dump(os.path.join(OUT, "robust_eval.jsonl"), [
        {"question": x["question"], "call": {"tool": x["gold_tool"], "arguments": x["gold_args"]},
         "variant": x["vtype"], "tool": x["gold_tool"], "prev": [], "id": x["id"], "target": "call_answer"}
        for x in robust if x["vtype"] != "multi_turn_t2"])
    counts = {}
    for it in train:
        counts[it["target"]] = counts.get(it["target"], 0) + 1
    report = {**stats, "train_kept": len(train), "train_by_target": counts,
              "train_variant_counts": {v: sum(1 for i in train if i["variant"] == v) for v in sorted({i["variant"] for i in train})},
              "train_tool_counts": {t: sum(1 for i in train if i["tool"] == t) for t in TOOLS_W},
              "dev_bench": len(dev_bench), "dev_synth": len(dev_syn), "dev_total": len(dev),
              "dev_bench_seed_ids_for_robust_eval": len(seed_ids),
              "heldout_questions_compared": len(held), "robust_variants_compared": len(robust)}
    with open(os.path.join(OUT, "overlap_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    sys.exit(main())
