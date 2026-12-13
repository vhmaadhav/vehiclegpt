#!/usr/bin/env python3
"""Mechanically render written English queries into natural spoken-form English for TTS synthesis.

Used in Stage 3b to avoid Matcha-TTS lexicon OOV drops on written syntax (dates like "12/10/2026",
day ranges like "13-17 October", ordinals like "8th", acronyms like "BMS"/"DTC"/"QNX", and unit
symbols like "kWh/100 km" or "%") without changing any gold labels or touching frozen ood_v1.jsonl.

Usage:
  python3 -m bench.render_spoken_ood \
    --in bench/ood_r2/ood_v1.jsonl \
    --out bench/ood_r2/ood_v1_spoken_en.jsonl \
    --exclude-slices asr_noise hinglish
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from demo import voice

_ORDINALS: dict[int, str] = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth",
    6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth",
    11: "eleventh", 12: "twelfth", 13: "thirteenth", 14: "fourteenth", 15: "fifteenth",
    16: "sixteenth", 17: "seventeenth", 18: "eighteenth", 19: "nineteenth", 20: "twentieth",
    21: "twenty first", 22: "twenty second", 23: "twenty third", 24: "twenty fourth",
    25: "twenty fifth", 26: "twenty sixth", 27: "twenty seventh", 28: "twenty eighth",
    29: "twenty ninth", 30: "thirtieth", 31: "thirty first",
}

_MONTH_NUM: dict[int, str] = {
    1: "January", 2: "February", 3: "March", 4: "April",
    5: "May", 6: "June", 7: "July", 8: "August",
    9: "September", 10: "October", 11: "November", 12: "December",
}

_MONTH_ABBR: dict[str, str] = {
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "may": "May", "jun": "June", "jul": "July", "aug": "August",
    "sep": "September", "sept": "September", "oct": "October",
    "nov": "November", "dec": "December",
}

# Generic automotive / telemetry acronyms spelled out as space-separated letters for English TTS
_ACRONYMS: tuple[tuple[str, str], ...] = (
    (r"\bBMS\b", "B M S"),
    (r"\bDTCs\b", "D T Cs"),
    (r"\bDTC\b", "D T C"),
    (r"\bQNX\b", "Q N X"),
    (r"\bCAN-FD\b", "C A N F D"),
    (r"\bCAN\b", "C A N"),
    (r"\bADAS\b", "A D A S"),
    (r"\bSoC\b", "S O C"),
    (r"\bSOC\b", "S O C"),
    (r"\bDTE\b", "D T E"),
    (r"\bUDS\b", "U D S"),
    (r"\bOBD-II\b", "O B D two"),
    (r"\bOBD2\b", "O B D two"),
    (r"\bOBD\b", "O B D"),
    (r"\bECU\b", "E C U"),
    (r"\bEV\b", "E V"),
    (r"\bVHAL\b", "V H A L"),
    (r"\bHVAC\b", "H V A C"),
    (r"\bRPM\b", "R P M"),
    (r"\bABS\b", "A B S"),
    (r"\bESC\b", "E S C"),
    (r"\bTPMS\b", "T P M S"),
    (r"\bHV\b", "H V"),
    (r"\bLV\b", "L V"),
)


def _ord_words(n: int) -> str:
    return _ORDINALS.get(n, voice._int_to_words(n))


def _year_words(y: int) -> str:
    return voice._year_to_words(y)


def render_spoken_en(text: str) -> str:
    """Mechanically convert a written English query into natural spoken English for TTS."""
    s = (text or "").strip()
    if not s:
        return ""

    # 1. Units & compound symbols first
    s = re.sub(r"kWh\s*/\s*100\s*km", "kilowatt hours per hundred kilometers", s, flags=re.I)
    s = re.sub(r"Wh\s*/\s*km", "watt hours per kilometer", s, flags=re.I)
    s = re.sub(r"km\s*/\s*h", "kilometers per hour", s, flags=re.I)
    s = re.sub(r"\bkWh\b", "kilowatt hours", s, flags=re.I)
    s = re.sub(r"\bkW\b", "kilowatts", s)
    s = s.replace("°C", " degrees Celsius").replace("deg C", " degrees Celsius")
    s = re.sub(r"(\d)\s*%", r"\1 percent", s)
    s = re.sub(r"\b(\d+)\s*km\b", r"\1 kilometers", s, flags=re.I)
    s = re.sub(r"\b(\d+)\s*min(?:s)?\b", r"\1 minutes", s, flags=re.I)
    s = re.sub(r"\b(\d+)\s*sec(?:s)?\b", r"\1 seconds", s, flags=re.I)
    s = re.sub(r"\b(\d+)\s*s\b", r"\1 seconds", s)
    s = re.sub(r"\b(\d+)\s*V\b", r"\1 volts", s)
    s = re.sub(r"\b(\d+)\s*A\b", r"\1 amps", s)
    s = re.sub(r"\b(\d+)\s*C\b", r"\1 degrees Celsius", s)

    # 2. ISO dates YYYY-MM-DD -> "October 12 twenty twenty six"
    def _iso_sub(m: re.Match) -> str:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        mname = _MONTH_NUM.get(mo, str(mo))
        return f"{mname} {voice._int_to_words(d)} {_year_words(y)}"

    s = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", _iso_sub, s)

    # 3. Slash dates DD/MM/YYYY or DD/MM/YY (Indian/UK DMY convention used across VehicleGPT)
    def _dmy_sub(m: re.Match) -> str:
        d, mo, y_s = int(m.group(1)), int(m.group(2)), m.group(3)
        y = int(y_s) if len(y_s) == 4 else (2000 + int(y_s))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{_ord_words(d)} of {_MONTH_NUM[mo]} {_year_words(y)}"
        return m.group(0)

    s = re.sub(r"\b(\d{1,2})/(\d{1,2})/(\d{2,4})\b", _dmy_sub, s)

    # 4. Short slash dates DD/MM -> "twelfth of October"
    def _dm_sub(m: re.Match) -> str:
        d, mo = int(m.group(1)), int(m.group(2))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{_ord_words(d)} of {_MONTH_NUM[mo]}"
        return m.group(0)

    s = re.sub(r"\b(\d{1,2})/(\d{1,2})\b", _dm_sub, s)

    # 5. Numeric ranges with hyphen/en-dash: "13-17" or "13–17" -> "thirteen to seventeen"
    def _range_sub(m: re.Match) -> str:
        a, b = int(m.group(1)), int(m.group(2))
        return f"{voice._int_to_words(a)} to {voice._int_to_words(b)}"

    s = re.sub(r"\b(\d{1,2})\s*[-–—]\s*(\d{1,2})\b", _range_sub, s)

    # 6. Ordinals: "1st", "2nd", "3rd", "8th", "21st" -> "first", "eighth", "twenty first"
    def _ord_sub(m: re.Match) -> str:
        return _ord_words(int(m.group(1)))

    s = re.sub(r"\b(\d{1,2})(?:st|nd|rd|th)\b", _ord_sub, s, flags=re.I)

    # 7. Month abbreviations: "Oct" -> "October"
    s = re.sub(
        r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?\b",
        lambda m: _MONTH_ABBR[m.group(1).lower()],
        s,
        flags=re.I,
    )

    # 8. Acronyms spelled out for English TTS
    for pat, repl in _ACRONYMS:
        s = re.sub(pat, repl, s)

    # 9. Standalone 4-digit years 2000-2099 -> "twenty twenty six"
    s = re.sub(r"\b(20\d{2})\b", lambda m: _year_words(int(m.group(1))), s)

    # 10. Slashes between words ("city/highway" -> "city or highway") and hyphens ("pre-trigger" -> "pre trigger")
    s = re.sub(r"(?<=[A-Za-z])/(?=[A-Za-z])", " or ", s)
    s = re.sub(r"(?<=[A-Za-z])[-–—](?=[A-Za-z])", " ", s)
    s = s.replace("&", " and ")

    # 11. Expand common English contractions so lexicon-based TTS never drops them as OOV
    for pat, repl in (
        (r"\bwhat's\b", "what is"),
        (r"\bthat's\b", "that is"),
        (r"\bit's\b", "it is"),
        (r"\bthere's\b", "there is"),
        (r"\bhere's\b", "here is"),
        (r"\bdon't\b", "do not"),
        (r"\bdidn't\b", "did not"),
        (r"\bdoesn't\b", "does not"),
        (r"\bwasn't\b", "was not"),
        (r"\bweren't\b", "were not"),
        (r"\bisn't\b", "is not"),
        (r"\baren't\b", "are not"),
        (r"\bcan't\b", "cannot"),
        (r"\bwon't\b", "will not"),
        (r"\bi'm\b", "I am"),
        (r"\bi've\b", "I have"),
    ):
        s = re.sub(pat, repl, s, flags=re.I)

    # 12. Remaining numbers -> words (avoids TTS lexicon OOVs on bare digits)
    s = re.sub(r"\b\d+(?:\.\d+)?\b", lambda m: voice._num_to_words(m.group(0)), s)

    # 13. Clean whitespace and stray quotes/brackets
    s = re.sub(r"[\"()\[\]]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render English ood_v1 items to natural spoken form for TTS.")
    ap.add_argument("--in", dest="in_path", default="bench/ood_r2/ood_v1.jsonl")
    ap.add_argument("--out", dest="out_path", default="bench/ood_r2/ood_v1_spoken_en.jsonl")
    ap.add_argument("--exclude-slices", nargs="*", default=["asr_noise", "hinglish"])
    args = ap.parse_args(argv)

    in_p = Path(args.in_path)
    out_p = Path(args.out_path)
    exclude = set(args.exclude_slices)

    rows: list[dict[str, Any]] = []
    for ln in in_p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        it = json.loads(ln)
        sl = str(it.get("slice") or it.get("vtype") or "")
        if sl in exclude:
            continue
        spoken = render_spoken_en(str(it["question"]))
        out_it = dict(it)
        out_it["spoken_for_tts"] = spoken
        rows.append(out_it)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    in_sha = hashlib.sha256(in_p.read_bytes()).hexdigest()
    out_sha = hashlib.sha256(out_p.read_bytes()).hexdigest()
    print(f"Rendered {len(rows)} items from {in_p} (sha256={in_sha[:12]}) -> {out_p} (sha256={out_sha})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
