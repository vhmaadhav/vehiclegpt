#!/usr/bin/env python3
"""Deterministic robustness variants for VehicleGPT (bench/robust_r2).

Seeds: 60 questions from the public bench data/queries.jsonl (12 per family, chosen in crc32
order). Every variant keeps the seed's gold tool and arguments. Unit variants convert the gold
numbers. Templates and rules are written by hand; there is no external API, and no held-out
text is read or used.

Variant types per seed:
  seed           the bench question, unchanged (baseline)
  paraphrase     two rewordings (p1, p2), natural signal and event names
  indian_english kindly / do the needful / what is X dropping why style
  hinglish       Roman-script Hindi-English code-mixing
  asr            lower case, no punctuation, spoken minutes, "s o c", spaced dates, homophones
  dm_date        DD/MM/YYYY dates instead of ISO
  units          convertible signals only: miles, mph, fahrenheit, kWh per 100 miles
  time12         signal_before_event only: 12-hour clock time of the seed's first event
Multi-turn: 10 two-turn dialogues. Only turn 2 is emitted (the pipeline has no state); its gold
is the resolved turn-2 tool and arguments. Values are not scored for turn 2.

Usage: python3 bench/robust_r2/make_variants.py
Writes: bench/robust_r2/robust_variants.jsonl
"""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import re
import zlib

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "data", "queries.jsonl")
OUT = os.path.join(ROOT, "bench", "robust_r2", "robust_variants.jsonl")
SEED = 42
PER_FAMILY = 12
FAMILIES = ("signal_daily_mean", "largest_daily_drop", "find_events", "signal_before_event", "compare_modes")
SIGNALS = ("range_km", "soc_pct", "battery_temp_c", "speed_kmh", "energy_kwh_100km")

NAT = {  # natural names for each signal: index 0 for p1/ie/hi, index 1 for p2
    "range_km": ("estimated range", "driving range"),
    "soc_pct": ("state of charge", "battery level"),
    "battery_temp_c": ("battery temperature", "pack temperature"),
    "speed_kmh": ("average speed", "speed"),
    "energy_kwh_100km": ("energy consumption", "energy usage per 100 km"),
}
EV_NAT = {
    "BATTERY_OVERHEAT_WARN": ("overheating warning", "overheat alert"),
    "ADAS_DISENGAGE": ("ADAS disengagement", "driver takeover"),
}
# spoken forms a small-model ASR tends to emit for the raw signal identifiers
ASR_SIG = {
    "soc_pct": "s o c",
    "range_km": "range k m",
    "speed_kmh": "speed k m h",
    "battery_temp_c": "battery temp c",
    "energy_kwh_100km": "energy k w h per 100 k m",
}
# (phrase added to the question, factor a, offset b): value = a * x + b; drops use a only
UNIT = {
    "range_km": ("in miles", 0.621371, 0.0),
    "speed_kmh": ("in mph", 0.621371, 0.0),
    "battery_temp_c": ("in fahrenheit", 1.8, 32.0),
    "energy_kwh_100km": ("in kWh per 100 miles", 1.609344, 0.0),
}
HOMOPHONES = (("to", "too"), ("for", "four"), ("two", "to"))
FILLERS = ("the", "daily", "per")

TEMPLATES = {
    "signal_daily_mean": {
        "p1": "Give me the day-by-day {sig} from {start} to {end}.",
        "p2": "Show {sig} for each day between {start} and {end}.",
        "ie": "Kindly show the {sig} day wise from {start} to {end}, please.",
        "hi": "{start} se {end} tak {sig} ka day wise data dikhao.",
    },
    "largest_daily_drop": {
        "p1": "Which day from {start} to {end} saw the sharpest fall in {sig}?",
        "p2": "Between {start} and {end}, on what date did {sig} decline the most?",
        "ie": "What is the {sig} dropping, why? Which day was the biggest fall between {start} and {end}?",
        "hi": "{start} se {end} ke beech {sig} sabse zyada kab gira?",
    },
    "find_events": {
        "p1": "Were there any {ev} between {start} and {end}? List them.",
        "p2": "Give me the timestamp of every {ev} from {start} to {end}.",
        "ie": "Kindly list all the {ev} which happened between {start} and {end}, please.",
        "hi": "{start} se {end} tak {ev} kitni baar hua? List dikhao.",
    },
    "signal_before_event": {
        "p1": "In the {n} minutes ahead of the first {ev} on {day}, what was the average {sig}?",
        "p2": "Tell me the mean {sig} over the {n} minutes leading into the {ev} on {day}.",
        "ie": "Kindly tell the average {sig} for last {n} minutes only, before the {ev} on {day}, please.",
        "hi": "{day} ko {ev} se pehle {n} minute ka {sig} average kitna tha?",
    },
    "compare_modes": {
        "p1": "How does {sig} compare between city and highway trips from {start} to {end}?",
        "p2": "Highway versus city: {sig} from {start} through {end}, please.",
        "ie": "Kindly do the comparison of {sig} in city and highway, from {start} to {end}, do the needful.",
        "hi": "{start} se {end} tak city aur highway mein {sig} compare karo.",
    },
}

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
        "fourteen fifteen sixteen seventeen eighteen nineteen").split()
TENS = {20: "twenty", 30: "thirty", 40: "forty", 50: "fifty", 60: "sixty"}


def number_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    tens, ones = divmod(n, 10)
    head = TENS.get(tens * 10, str(tens * 10))
    return head if ones == 0 else f"{head} {ONES[ones]}"


def dmy(text: str) -> str:
    """ISO dates in text to DD/MM/YYYY."""
    return re.sub(r"(\d{4})-(\d{2})-(\d{2})", lambda m: f"{m.group(3)}/{m.group(2)}/{m.group(1)}", text)


def clock12(event_time: str) -> str:
    """'2026-10-19 18:25' to '6:25 pm'."""
    hh, mm = event_time.split(" ")[1].split(":")
    hour = int(hh)
    suffix = "am" if hour < 12 else "pm"
    return f"{hour % 12 or 12}:{mm} {suffix}"


def convert(value, factor: float, offset: float, delta: bool):
    if isinstance(value, bool):
        return value
    if isinstance(value, float):
        out = value * factor if delta else value * factor + offset
        return round(out, 4)
    if isinstance(value, list):
        return [convert(v, factor, offset, delta) for v in value]
    if isinstance(value, dict):
        return {k: convert(v, factor, offset, delta) for k, v in value.items()}
    return value


def asr(question: str, rng: random.Random) -> str:
    s = question
    s = re.sub(r"\b(\d{1,2}) minutes?\b", lambda m: f"{number_words(int(m.group(1)))} minutes", s)
    s = re.sub(r"\d{4}-\d{2}-\d{2}", lambda m: m.group(0).replace("-", " ") if rng.random() < 0.5 else m.group(0), s)
    for raw, spoken in ASR_SIG.items():
        s = re.sub(rf"\b{re.escape(raw)}\b", spoken, s)
    for word, homo in HOMOPHONES:
        if rng.random() < 0.5:
            s = re.sub(rf"\b{word}\b", homo, s, count=1)
    for filler in FILLERS:
        if rng.random() < 0.3:
            s = re.sub(rf"\b{filler} ", "", s, count=1)
    s = s.lower()
    s = re.sub(r"[?.,!]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def fill(template: str, slots: dict) -> str:
    return template.format(**{k: ("" if v is None else v) for k, v in slots.items()})


def gold_slots(seed: dict) -> dict:
    a = seed["gold"]["arguments"]
    return {"sig": a.get("signal"), "ev": a.get("event_type"), "start": a.get("start_day"),
            "end": a.get("end_day"), "day": a.get("day"), "n": a.get("minutes_before")}


def pick_seeds(rows: list[dict]) -> list[dict]:
    seeds = []
    for fam in FAMILIES:
        pool = [r for r in rows if r["family"] == fam]
        pool.sort(key=lambda r: zlib.crc32(f"{SEED}:{r['id']}".encode()))
        seeds.extend(pool[:PER_FAMILY])
    return seeds


def base_record(seed: dict, vtype: str, question: str, turn: int = 1) -> dict:
    a = seed["gold"]
    return {"id": f"{seed['id']}::{vtype}", "seed_id": seed["id"], "family": seed["family"],
            "vtype": vtype, "turn": turn, "question": question,
            "gold_tool": a["tool"], "gold_args": a["arguments"],
            "gold_value": seed.get("gold_result"), "value_tol": None}


def variants_for(seed: dict) -> list[dict]:
    rng = random.Random(SEED ^ zlib.crc32(seed["id"].encode()))
    fam = seed["family"]
    sl = gold_slots(seed)
    sig, ev = sl["sig"], sl["ev"]
    out = [base_record(seed, "seed", seed["question"])]

    def slots_for(nat_idx: int) -> dict:
        s = dict(sl)
        s["sig"] = NAT[sig][nat_idx] if sig else None
        s["ev"] = EV_NAT[ev][nat_idx] if ev else None
        return s

    t = TEMPLATES[fam]
    out.append(base_record(seed, "paraphrase", fill(t["p1"], slots_for(0))))
    out.append(base_record(seed, "paraphrase", fill(t["p2"], slots_for(1))))

    ie_slots = slots_for(0)
    if sig == "range_km":
        ie_slots["sig"] = "mileage"  # the Indian English "mileage" for an EV is the estimated range
    out.append(base_record(seed, "indian_english", fill(t["ie"], ie_slots)))
    out.append(base_record(seed, "hinglish", fill(t["hi"], slots_for(0))))
    out.append(base_record(seed, "asr", asr(seed["question"], rng)))
    out.append(base_record(seed, "dm_date", dmy(fill(t["p1"], slots_for(0)))))

    if sig in UNIT:
        phrase, factor, offset = UNIT[sig]
        q = fill(t["p1"], slots_for(0)).rstrip("?.") + f", {phrase}?"
        rec = base_record(seed, "units", q)
        rec["gold_value"] = convert(seed["gold_result"], factor, offset, delta=(fam == "largest_daily_drop"))
        rec["value_tol"] = 0.05
        out.append(rec)

    if fam == "signal_before_event":
        q = (f"What was the {slots_for(0)['sig']} in the {sl['n']} minutes before the first "
             f"{slots_for(0)['ev']} on {sl['day']} at {clock12(seed['gold_result']['event_time'])}?")
        out.append(base_record(seed, "time12", q))
    return out


def dialogues(seeds: list[dict]) -> list[dict]:
    rng = random.Random(SEED)
    sdm = [s for s in seeds if s["family"] == "signal_daily_mean" and s["gold"]["arguments"]["start_day"] >= "2026-10-08"]
    fev = [s for s in seeds if s["family"] == "find_events"]
    rng.shuffle(sdm)
    rng.shuffle(fev)
    plan = ["signal_swap"] * 3 + ["window_shift"] * 3 + ["event_swap"] * 2 + ["mode_swap"] * 2
    out = []
    for k, kind in enumerate(plan):
        seed = fev[k % len(fev)] if kind == "event_swap" else sdm[k % len(sdm)]
        a = dict(seed["gold"]["arguments"])
        if kind == "signal_swap":
            sig2 = rng.choice([s for s in SIGNALS if s != a["signal"]])
            text = f"and the same for {NAT[sig2][0]}?"
            tool, args = "signal_daily_mean", {"signal": sig2, "start_day": a["start_day"], "end_day": a["end_day"]}
        elif kind == "window_shift":
            shift = lambda d: (dt.date.fromisoformat(d) - dt.timedelta(days=7)).isoformat()  # noqa: E731
            text = "and the same days a week earlier?"
            tool, args = "signal_daily_mean", {"signal": a["signal"], "start_day": shift(a["start_day"]),
                                               "end_day": shift(a["end_day"])}
        elif kind == "event_swap":
            other = [e for e in EV_NAT if e != a["event_type"]][0]
            text = f"and the same for {EV_NAT[other][0]}?"
            tool, args = "find_events", {"event_type": other, "start_day": a["start_day"], "end_day": a["end_day"]}
        else:  # mode_swap
            text = "and how does that compare for city versus highway?"
            tool, args = "compare_modes", {"signal": a["signal"], "start_day": a["start_day"], "end_day": a["end_day"]}
        turn1 = seed["question"]
        rec = {"id": f"dialogue-{k:02d}::turn2", "seed_id": seed["id"], "family": tool, "vtype": "multi_turn_t2",
               "turn": 2, "dialogue_id": f"dialogue-{k:02d}", "kind": kind, "turn1": turn1, "question": text,
               "gold_tool": tool, "gold_args": args, "gold_value": None, "value_tol": None}
        out.append(rec)
    return out


def main() -> None:
    with open(SRC, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    seeds = pick_seeds(rows)
    variants = []
    for seed in seeds:
        variants.extend(variants_for(seed))
    variants.extend(dialogues(seeds))
    with open(OUT, "w", encoding="utf-8") as fh:
        for v in variants:
            fh.write(json.dumps(v, ensure_ascii=False) + "\n")
    counts = {}
    for v in variants:
        counts[v["vtype"]] = counts.get(v["vtype"], 0) + 1
    print(f"seeds={len(seeds)} variants={len(variants)} -> {OUT}")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
