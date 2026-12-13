"""Offline voice layer: Moonshine Tiny ASR + Matcha-TTS (MIT/Apache via Sherpa-ONNX).

Pure Python stdlib helpers (WAV PCM16 encode/decode, resampling, sentence splitting,
automotive unit & number/date speech normalization) work with zero dependencies;
``sherpa_onnx`` is imported lazily so the demo and its core tests run even when voice
dependencies are absent.
"""
from __future__ import annotations

import io
import math
import os
import re
import struct
import threading
import time
import wave

DEFAULT_VOICE_DIR = (
    os.environ.get("VEHICLEGPT_VOICE_MODELS")
    or os.environ.get("VEHICLEGPT_VOICE_DIR")
    or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "voice", "models")
)

_MATCHA_DIR = "matcha-icefall-en_US-ljspeech"
_VOCODER_FILE = "vocos-22khz-univ.onnx"
_LEXICON_FILE = "lexicon-en-us.txt"
_MOONSHINE_DIR = "sherpa-onnx-moonshine-tiny-en-int8"
_ZIPFORMER_DIR = "sherpa-onnx-zipformer-en-2023-06-26"
_PIPER_VITS_DIR = "vits-piper-en_GB-alba-medium"
_SILERO_VAD_FILE = "silero_vad.onnx"
_GENERIC_AUTOMOTIVE_HOTWORDS = (
    "BATTERY :1.5",
    "TEMPERATURE :1.5",
    "OVERHEATING :2.0",
    "DISENGAGEMENT :2.0",
    "TAKEOVER :2.0",
    "CONSUMPTION :1.5",
    "KILOWATT :1.5",
    "HIGHWAY :1.2",
    "ANOMALIES :1.8",
    "WARNING :1.5",
    "FAULT :1.5",
    "CHARGE :1.2",
    "RANGE :1.2",
    "SPEED :1.2",
    # issue #17 B4: cabin-diagnostic hotwords tuned before the human-voice eval
    "SUSPENSION :2.2",
    "FAULT CODES :2.5",
    "THERMAL :1.6",
    "COOLING :1.8",
)


def build_catalogue_hotwords() -> tuple[str, ...]:
    """Build generic automotive contextual-biasing hotwords strictly from catalogue & domain glossary.

    Includes signal/event vocabulary, DTC prefixes/letters/digits, 'regen', 'SOC', protocol
    acronyms (SOME/IP, QNX, ADAS, BMS, ECU, CAN), and catalogue Hinglish query terms.
    Never mines any held-out or OOD evaluation set.
    """
    from demo import catalogue as cat

    entries: dict[str, float] = {}
    # 1. Catalogue signal & event labels
    for sig in cat.SIGNALS:
        for tok in re.findall(r"[A-Za-z]{3,}", sig.label):
            entries[tok.upper()] = max(entries.get(tok.upper(), 0.0), 1.6)
    for ev in cat.EVENTS:
        for tok in re.findall(r"[A-Za-z]{3,}", ev.label):
            entries[tok.upper()] = max(entries.get(tok.upper(), 0.0), 2.0)

    # 2. Core automotive acronyms, DTC letters, units, and diagnostic terms
    core_terms = (
        ("B M S", 2.5), ("D T C", 2.5), ("D T C S", 2.5), ("Q N X", 2.5),
        ("A D A S", 2.2), ("S O C", 2.5), ("E C U", 2.0), ("C A N", 1.8),
        ("V I N", 2.0), ("H V A C", 2.0), ("S L O G", 2.2), ("S O M E I P", 2.5),
        ("SOME I P", 2.5), ("REGEN", 2.0), ("REGENERATIVE", 1.8),
        ("COMPRESSOR", 1.8), ("KILOWATT", 1.6), ("KILOMETERS", 1.5),
        ("OVERHEATING", 2.2), ("OVERHEAT", 2.0), ("DISENGAGEMENT", 2.2),
        ("DISENGAGEMENTS", 2.2), ("TAKEOVER", 2.0), ("TAKEOVERS", 2.0),
        ("CRUISE", 1.8), ("ANOMALY", 1.8), ("ANOMALIES", 1.8), ("CUSUM", 2.0),
        ("DRIFT", 1.6), ("OUTAGE", 2.0), ("OUTAGES", 2.0), ("DROPOUT", 2.0),
        ("DROPOUTS", 2.0), ("FAULT", 1.8), ("FAULTS", 1.8), ("TROUBLE", 1.8),
        ("CODES", 1.8), ("REPLAY", 1.8), ("FREEZE", 1.6), ("FRAME", 1.6),
        # issue #17 B4: cabin-diagnostic hotwords tuned before the human-voice eval
        ("SUSPENSION", 2.2), ("FAULT CODES", 2.5), ("THERMAL", 1.6), ("COOLING", 1.8),
        ("HIGHWAY", 1.4), ("CITY", 1.4), ("URBAN", 1.4), ("CONSUMPTION", 1.6),
        ("EFFICIENCY", 1.6), ("TEMPERATURE", 1.6), ("BATTERY", 1.6),
        ("RANGE", 1.4), ("SPEED", 1.4), ("CHARGE", 1.4), ("WARNING", 1.6),
        # DTC letter prefixes (ISO 15031 / SAE J2012) & digits
        ("P ZERO", 2.0), ("C ZERO", 1.8), ("B ZERO", 1.8), ("U ZERO", 2.0),
        # Catalogue Hinglish query terms
        ("BATAO", 1.8), ("DIKHAO", 1.8), ("KITNA", 1.8), ("KYUN", 1.8),
        ("KAB", 1.6), ("PEHLE", 1.8), ("BEECH", 1.6), ("GIRA", 1.8),
    )
    for phrase, score in core_terms:
        entries[phrase] = max(entries.get(phrase, 0.0), score)
    return tuple(f"{k} :{v:.1f}" for k, v in sorted(entries.items()))


# Static number-free spoken prefixes pre-synthesized at boot (ZERO digits/numbers in cached audio;
# every quantitative result is always synthesized live).
STATIC_TOOL_PREFIXES: dict[str, str] = {
    "signal_daily_mean": "Checking daily average.",
    "largest_daily_drop": "Checking largest daily drop.",
    "compare_modes": "Comparing city and highway.",
    "explain_change": "Checking range attribution.",
    "find_events": "Checking logged events.",
    "signal_before_event": "Checking pre-event signal.",
    "pre_event_replay": "Replaying pre-event buffer.",
    "list_anomalies": "Checking detected anomalies.",
    "trip_summary": "Summarizing recorded trips.",
    "list_dtcs": "Checking fault codes.",
    "service_availability": "Checking service availability.",
    "system_log_errors": "Checking system log errors.",
    "default": "Checking vehicle telemetry.",
}


def generate_ack_earcon_wav(*, sample_rate: int = 22050, duration_s: float = 0.14) -> bytes:
    """Generate a deterministic 140 ms soft two-tone acknowledgement earcon WAV (no external assets)."""
    import math

    n = int(sample_rate * duration_s)
    samples: list[float] = []
    half = n // 2
    for i in range(n):
        t = i / float(sample_rate)
        freq = 587.33 if i < half else 880.0  # D5 -> A5 gentle chime
        env = math.sin(math.pi * (i / float(max(1, n - 1)))) ** 0.7
        samples.append(0.18 * env * math.sin(2.0 * math.pi * freq * t))
    return encode_wav_pcm16(samples, sample_rate)


def score_asr_hypothesis_parseability(
    hypothesis: str,
    *,
    reference_day=None,
) -> tuple[float, dict]:
    """Score an ASR hypothesis by deterministic normaliser + fast_call / rules parseability.

    Used to rescore multi-hypothesis / n-best ASR candidates without retraining.
    """
    import datetime as _dt
    from demo.agent import normalise as norm_mod

    ref = reference_day or _dt.date(2026, 10, 21)
    norm_txt = normalize_asr_transcript(hypothesis)
    if not norm_txt:
        return -10.0, {"norm": "", "dates": [], "refusal": "empty", "parseable": False}

    nq = norm_mod.normalise(norm_txt, reference=ref)
    score = 0.0
    if nq.refusal:
        score -= 5.0
    else:
        score += 1.0
    if nq.dates:
        score += 3.0 + min(1.0, 0.5 * len(nq.dates))
    if is_parseable_asr_partial(norm_txt):
        score += 2.0
    # Bonus for clean automotive cue tokens (avoiding mangled words)
    cues = _PARTIAL_PARSE_CUE_RE.findall(norm_txt)
    score += min(2.0, 0.5 * len(set(c.lower() for c in cues)))
    return round(score, 3), {
        "norm": norm_txt,
        "dates": list(nq.dates),
        "refusal": nq.refusal,
        "parseable": bool(not nq.refusal and is_parseable_asr_partial(norm_txt)),
        "cue_count": len(set(c.lower() for c in cues)),
    }


def rescore_asr_hypotheses(
    hypotheses: list[str],
    *,
    reference_day=None,
) -> tuple[str, dict]:
    """Pick the highest-scoring parseable ASR hypothesis from an n-best or multi-beam list.

    Preserves original order on ties (first/highest-prior hypothesis wins ties).
    """
    if not hypotheses:
        return "", {"best_idx": -1, "candidates": []}
    scored = []
    for idx, hyp in enumerate(hypotheses):
        sc, meta = score_asr_hypothesis_parseability(hyp, reference_day=reference_day)
        scored.append((sc, -idx, idx, hyp, meta))
    scored.sort(reverse=True)
    best_sc, _, best_idx, best_hyp, best_meta = scored[0]
    return best_meta["norm"], {
        "best_idx": best_idx,
        "best_score": best_sc,
        "best_raw": best_hyp,
        "switched_from_top1": best_idx != 0 and best_meta["norm"] != normalize_asr_transcript(hypotheses[0]),
        "candidates": [{"idx": idx, "score": sc, "norm": m["norm"], "dates": m["dates"]} for sc, _, idx, _, m in scored],
    }

_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_MONTHS = {
    "01": "January", "02": "February", "03": "March", "04": "April",
    "05": "May", "06": "June", "07": "July", "08": "August",
    "09": "September", "10": "October", "11": "November", "12": "December",
    "jan": "January", "feb": "February", "mar": "March", "apr": "April",
    "may": "May", "jun": "June", "jul": "July", "aug": "August",
    "sep": "September", "oct": "October", "nov": "November", "dec": "December",
}


def _int_to_words(n: int) -> str:
    if n < 0:
        return "minus " + _int_to_words(-n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return _TENS[t] if r == 0 else f"{_TENS[t]} {_ONES[r]}"
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{_ONES[h]} hundred" if r == 0 else f"{_ONES[h]} hundred {_int_to_words(r)}"
    if n < 1_000_000:
        th, r = divmod(n, 1000)
        return f"{_int_to_words(th)} thousand" if r == 0 else f"{_int_to_words(th)} thousand {_int_to_words(r)}"
    return " ".join(_ONES[int(d)] for d in str(n))


def _year_to_words(y: int) -> str:
    if 2000 <= y <= 2009:
        return "two thousand" if y == 2000 else f"two thousand {_ONES[y - 2000]}"
    if 2010 <= y <= 2099:
        return f"twenty {_int_to_words(y - 2000)}"
    return _int_to_words(y)


def _num_to_words(tok: str) -> str:
    neg = tok.startswith("-")
    s = tok.lstrip("-+").replace(",", "")
    prefix = "minus " if neg else ""
    if "." in s:
        whole_s, frac_s = s.split(".", 1)
        whole = _int_to_words(int(whole_s)) if whole_s else "zero"
        frac = " ".join(_ONES[int(d)] for d in frac_s if d.isdigit())
        return f"{prefix}{whole} point {frac}".strip()
    return prefix + _int_to_words(int(s))


def _try_import_sherpa():
    try:
        import sherpa_onnx  # type: ignore
        return sherpa_onnx
    except ImportError:
        return None


def normalize_for_speech(text: str) -> str:
    """Expand automotive units, dates, times, and numbers into spoken English words."""
    s = (text or "").strip()
    # Expand units and acronyms before number conversion
    s = re.sub(r"kWh\s*/\s*100\s*km", " kilowatt hours per 100 kilometers", s)
    s = re.sub(r"km\s*/\s*h", " kilometers per hour", s)
    s = s.replace("°C", " degrees Celsius")
    s = re.sub(r"\bR²\b", "R squared", s)
    s = re.sub(r"(\d)\s*%", r"\1 percent", s)
    s = re.sub(r"(\d)\s*kW\b", r"\1 kilowatts", s)
    s = re.sub(r"(\d)\s*W\b", r"\1 watts", s)
    s = re.sub(r"(\d)\s*km\b", r"\1 kilometers", s)
    s = re.sub(r"\b(\d+)\s+s\b", r"\1 seconds", s)
    s = re.sub(r"\bMach-E\b", "Mach E", s)
    s = re.sub(r"\bADAS\b", "A D A S", s)
    s = re.sub(r"\bSOC\b", "S O C", s, flags=re.I)
    s = re.sub(r"\bCUSUM\b", "cusum", s)
    s = re.sub(r"\bOLS\b", "O L S", s)
    s = re.sub(r"\b([a-z]+)_([a-z0-9_]+)\b", lambda m: m.group(0).replace("_", " "), s)

    # ISO dates YYYY-MM-DD -> "October 3 2026"
    def _iso_sub(m: re.Match) -> str:
        y, mo, d = m.group(1), m.group(2), int(m.group(3))
        month_name = _MONTHS.get(mo, mo)
        return f"{month_name} {_int_to_words(d)} {_year_to_words(int(y))}"

    s = re.sub(r"\b(\d{4})-(\d{2})-(\d{2})\b", _iso_sub, s)

    # Short month names like "3 Oct" or "Oct 2026"
    s = re.sub(
        r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\b",
        lambda m: _MONTHS[m.group(1).lower()],
        s,
    )

    # Clock times HH:MM -> "eighteen twenty five"
    def _time_sub(m: re.Match) -> str:
        hh, mm = int(m.group(1)), int(m.group(2))
        mm_w = "oh " + _ONES[mm] if 1 <= mm <= 9 else ("o'clock" if mm == 0 else _int_to_words(mm))
        return f"{_int_to_words(hh)} {mm_w}"

    s = re.sub(r"\b(\d{1,2}):(\d{2})\b", _time_sub, s)

    # Hyphens between words -> spaces (e.g. "highway-like" -> "highway like")
    s = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", " ", s)

    # Numbers (including thousands commas, negatives, decimals)
    s = re.sub(r"(?<![A-Za-z0-9])-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?", lambda m: _num_to_words(m.group(0)), s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences(text: str) -> list[str]:
    """Split on sentence-ending punctuation followed by whitespace (preserving decimals)."""
    clean = (text or "").strip()
    if not clean:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", clean)
    return [p.strip() for p in parts if p.strip()]


def split_clauses(text: str, *, min_words: int = 4, max_first_words: int = 8) -> list[str]:
    """Split templated speech into short playable clauses for low-TTFA streaming TTS.

    Preserves decimal numbers (e.g. 48.2 °C) and splits on sentence endings or major
    clause delimiters (`;`, `:`, `—`, `, `) once a clause has at least `min_words` words.
    If the opening clause still exceeds `max_first_words`, splits it once at a natural
    phrase boundary so the first TTS audio chunk streams promptly.
    """
    sentences = split_sentences(text)
    clauses: list[str] = []
    for sent in sentences:
        # Split on ; : — or comma followed by space (never inside thousands like 1,234)
        pieces = re.split(r"(?<=[;:—])\s+|(?<!\d),\s+", sent)
        buf = ""
        for piece in pieces:
            p = piece.strip()
            if not p:
                continue
            cand = f"{buf}, {p}" if buf else p
            if len(cand.split()) >= min_words:
                clauses.append(cand)
                buf = ""
            else:
                buf = cand
        if buf:
            if clauses:
                clauses[-1] = f"{clauses[-1]} {buf}"
            else:
                clauses.append(buf)
    if clauses and max_first_words > 0:
        words = clauses[0].split()
        if len(words) > max_first_words:
            # Prefer a natural preposition/conjunction boundary between min_words and max_first_words
            split_at = None
            for idx in range(min(max_first_words, len(words) - 1), max(min_words - 1, 2), -1):
                if words[idx].lower() in ("from", "between", "over", "before", "after", "with", "during", "on", "at", "in", "for", "and", "versus", "vs"):
                    split_at = idx
                    break
            if split_at is None:
                split_at = max_first_words
                # Avoid splitting a number from its immediately following unit token
                if split_at < len(words) and re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?", words[split_at - 1]):
                    split_at = min(len(words) - 1, split_at + 1)
            if 0 < split_at < len(words):
                clauses = [" ".join(words[:split_at]), " ".join(words[split_at:])] + clauses[1:]
    return clauses or ([text.strip()] if (text or "").strip() else [])


_ASR_MONTHS = (
    "january|february|march|april|may|june|july|august|september|october|november|december|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec"
)
_ASR_DAY_WORDS: dict[str, int] = {
    "first": 1, "one": 1, "second": 2, "two": 2, "third": 3, "three": 3, "fourth": 4, "four": 4,
    "fifth": 5, "five": 5, "sixth": 6, "six": 6, "seventh": 7, "seven": 7, "eighth": 8, "eight": 8,
    "ninth": 9, "nine": 9, "tenth": 10, "ten": 10, "eleventh": 11, "eleven": 11,
    "twelfth": 12, "twelve": 12, "thirteenth": 13, "thirteen": 13, "fourteenth": 14, "fourteen": 14,
    "fifteenth": 15, "fifteen": 15, "sixteenth": 16, "sixteen": 16, "seventeenth": 17, "seventeen": 17,
    "eighteenth": 18, "eighteen": 18, "nineteenth": 19, "nineteen": 19, "twentieth": 20, "twenty": 20,
    "twenty first": 21, "twenty one": 21, "twenty-first": 21, "twenty-one": 21,
    "twenty second": 22, "twenty two": 22, "twenty-second": 22, "twenty-two": 22,
    "twenty third": 23, "twenty three": 23, "twenty-third": 23, "twenty-three": 23,
    "twenty fourth": 24, "twenty four": 24, "twenty-fourth": 24, "twenty-four": 24,
    "twenty fifth": 25, "twenty five": 25, "twenty-fifth": 25, "twenty-five": 25,
    "twenty sixth": 26, "twenty six": 26, "twenty-sixth": 26, "twenty-six": 26,
    "twenty seventh": 27, "twenty seven": 27, "twenty-seventh": 27, "twenty-seven": 27,
    "twenty eighth": 28, "twenty eight": 28, "twenty-eighth": 28, "twenty-eight": 28,
    "twenty ninth": 29, "twenty nine": 29, "twenty-ninth": 29, "twenty-nine": 29,
    "thirtieth": 30, "thirty": 30, "thirty first": 31, "thirty one": 31, "thirty-first": 31, "thirty-one": 31,
}
_ASR_DAY_ALT = "|".join(sorted(_ASR_DAY_WORDS, key=len, reverse=True))
_ASR_YEAR_TAIL = {
    "one": 1, "first": 1, "1": 1, "two": 2, "second": 2, "2": 2, "three": 3, "third": 3, "3": 3,
    "four": 4, "fourth": 4, "4": 4, "five": 5, "fifth": 5, "5": 5, "six": 6, "sixth": 6, "6": 6,
    "seven": 7, "seventh": 7, "7": 7, "eight": 8, "eighth": 8, "8": 8, "nine": 9, "ninth": 9, "9": 9,
}
_ASR_YR_ALT = "|".join(sorted(_ASR_YEAR_TAIL, key=len, reverse=True))
_ASR_DATE_YEAR_RX = re.compile(
    rf"\b(?P<mon>{_ASR_MONTHS})\s+(?P<day>\d{{1,2}}(?:st|nd|rd|th)?|{_ASR_DAY_ALT})\s*"
    rf"(?:[,?.]\s*|\s+)(?:twenty[\s,]+twenty[\s,]+(?P<y1>{_ASR_YR_ALT})"
    rf"|two thousand(?:\s+and)?\s+twenty[\s,-]+(?P<y2>{_ASR_YR_ALT})"
    rf"|2020[?,.\s]+(?P<y3>{_ASR_YR_ALT}))\b",
    re.I,
)
_ASR_GLUED_SPLIT_YEAR_RX = re.compile(
    rf"\b(?P<mon>{_ASR_MONTHS})\s+(?P<day>\d{{1,2}})20[,\s]+(?P<yy>\d{{2}})(?:st|nd|rd|th)?\b",
    re.I,
)
_ASR_WORD_DAY_RX = re.compile(
    rf"\b(?P<mon>{_ASR_MONTHS})\s+(?P<day>{_ASR_DAY_ALT})\b",
    re.I,
)


def _asr_day_int(tok: str) -> str:
    low = tok.lower().strip()
    if low in _ASR_DAY_WORDS:
        return str(_ASR_DAY_WORDS[low])
    return re.sub(r"(?:st|nd|rd|th)$", "", low)


def normalize_asr_transcript(text: str) -> str:
    """Clean common speech-recognition formatting artifacts while keeping user wording intact."""
    out = (text or "").strip()
    if not out:
        return ""
    out = re.sub(r"\bA\s+D\s+A\s+S\b", "ADAS", out, flags=re.I)
    out = re.sub(r"\btake[\s-]+over\b", "takeover", out, flags=re.I)

    def _sub_full_date(m: re.Match) -> str:
        ytok = (m.group("y1") or m.group("y2") or m.group("y3") or "").lower()
        yr = 2020 + _ASR_YEAR_TAIL.get(ytok, 6)
        return f"{m.group('mon')} {_asr_day_int(m.group('day'))}, {yr}"

    out = _ASR_DATE_YEAR_RX.sub(_sub_full_date, out)
    out = _ASR_GLUED_SPLIT_YEAR_RX.sub(lambda m: f"{m.group('mon')} {m.group('day')}, 20{m.group('yy')}", out)
    out = _ASR_WORD_DAY_RX.sub(lambda m: f"{m.group('mon')} {_asr_day_int(m.group('day'))}", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    try:
        from demo.agent import spoken_norm
        out = spoken_norm.normalize_spoken_input(out)
    except Exception:
        pass
    return out


def encode_wav_pcm16(samples, sample_rate: int) -> bytes:
    """Encode float [-1, 1] mono samples into PCM16 WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        ints = []
        for x in samples:
            v = float(x)
            if v > 1.0:
                v = 1.0
            elif v < -1.0:
                v = -1.0
            ints.append(int(round(v * 32767.0)))
        wf.writeframes(struct.pack(f"<{len(ints)}h", *ints))
    return buf.getvalue()


def _resample_linear(samples: list[float], src_sr: int, dst_sr: int) -> list[float]:
    if src_sr == dst_sr or len(samples) < 2:
        return samples
    n_out = max(1, int(round(len(samples) * (dst_sr / float(src_sr)))))
    ratio = (len(samples) - 1) / float(max(1, n_out - 1))
    out = []
    for i in range(n_out):
        pos = i * ratio
        lo = int(pos)
        hi = min(lo + 1, len(samples) - 1)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def decode_wav_mono_float(wav_bytes: bytes, target_sr: int = 16000) -> tuple[list[float], int]:
    """Decode PCM16 WAV bytes into mono float [-1, 1] samples resampled to ``target_sr``."""
    if not wav_bytes or len(wav_bytes) < 44:
        raise ValueError("WAV payload too short")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError) as exc:
        raise ValueError(f"invalid WAV audio: {exc}") from exc

    if sw != 2:
        raise ValueError(f"unsupported sample width {sw * 8}-bit; expected 16-bit PCM")
    if ch not in (1, 2):
        raise ValueError(f"unsupported channel count {ch}")
    if sr <= 0:
        raise ValueError(f"invalid sample rate {sr}")

    total_shorts = len(raw) // 2
    pcm = struct.unpack(f"<{total_shorts}h", raw[: total_shorts * 2])
    if ch == 1:
        mono = [s / 32768.0 for s in pcm]
    else:
        mono = [((pcm[i] + pcm[i + 1]) * 0.5) / 32768.0 for i in range(0, len(pcm) - 1, 2)]
    if sr != target_sr:
        mono = _resample_linear(mono, sr, target_sr)
    return mono, target_sr


def _drop_page_cache(paths) -> None:
    """Advise the OS kernel to drop clean file page cache after ONNX weights are loaded into heap.

    Pure user-space POSIX hint (zero privileges required); avoids double-counting ONNX file
    cache alongside ONNX Runtime anonymous heap inside tight cgroup v2 memory limits.
    """
    fadv = getattr(os, "posix_fadvise", None)
    dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fadv is None or dontneed is None:
        return
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                fadv(fd, 0, 0, dontneed)
            finally:
                os.close(fd)
        except OSError:
            pass


class MatchaTTS:
    """Matcha-TTS (MIT) + Vocos vocoder via Sherpa-ONNX (Apache-2.0)."""

    def __init__(self, voice_dir: str = DEFAULT_VOICE_DIR, num_threads: int = 2):
        sherpa = _try_import_sherpa()
        if sherpa is None:
            raise RuntimeError("sherpa_onnx is not installed")
        mdir = os.path.join(voice_dir, _MATCHA_DIR)
        acoustic = os.path.join(mdir, "model-steps-3.onnx")
        vocoder = os.path.join(voice_dir, _VOCODER_FILE)
        tokens = os.path.join(mdir, "tokens.txt")
        lexicon = os.path.join(voice_dir, _LEXICON_FILE)
        for p in (acoustic, vocoder, tokens, lexicon):
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing Matcha asset: {p}")

        matcha_cfg = sherpa.OfflineTtsMatchaModelConfig(
            acoustic_model=acoustic,
            vocoder=vocoder,
            lexicon=lexicon,
            tokens=tokens,
        )
        model_cfg = sherpa.OfflineTtsModelConfig(
            matcha=matcha_cfg,
            num_threads=num_threads,
            provider="cpu",
        )
        tts_cfg = sherpa.OfflineTtsConfig(model=model_cfg, max_num_sentences=1)
        self._tts = sherpa.OfflineTts(tts_cfg)
        _drop_page_cache((acoustic, vocoder, tokens, lexicon))
        self._lock = threading.Lock()
        self.sample_rate = int(self._tts.sample_rate)

    def synthesize_wav(self, text: str, *, speed: float = 1.0) -> tuple[bytes, dict]:
        # Split sentences BEFORE verbalization so decimal numbers don't break sentence boundaries,
        # then normalize each sentence cleanly for Matcha-TTS.
        raw_sentences = split_sentences(text) or [text]
        sentences = [normalize_for_speech(s) for s in raw_sentences]
        all_samples: list[float] = []
        ttfa_ms = None
        t0 = time.perf_counter()
        pause_samples = int(self.sample_rate * 0.12)

        with self._lock:
            for idx, sent in enumerate(sentences):
                audio = self._tts.generate(sent, sid=0, speed=float(speed))
                if ttfa_ms is None:
                    ttfa_ms = (time.perf_counter() - t0) * 1000.0
                all_samples.extend(audio.samples)
                if idx + 1 < len(sentences):
                    all_samples.extend([0.0] * pause_samples)

        total_ms = (time.perf_counter() - t0) * 1000.0
        audio_s = len(all_samples) / float(self.sample_rate or 22050)
        rtf = (total_ms / 1000.0) / max(audio_s, 1e-6)
        wav_bytes = encode_wav_pcm16(all_samples, self.sample_rate)
        return wav_bytes, {
            "ttfa_ms": round(ttfa_ms or total_ms, 1),
            "total_ms": round(total_ms, 1),
            "audio_s": round(audio_s, 2),
            "rtf": round(rtf, 3),
            "sample_rate": self.sample_rate,
            "n_sentences": len(sentences),
        }

    def stream_wav_clauses(self, text: str, *, speed: float = 1.0):
        """Yield ``(clause_idx, clause_text, wav_bytes, meta)`` clause by clause for low TTFA.

        Speaks the first templated clause immediately while subsequent clauses synthesize.
        """
        raw_clauses = split_clauses(text) or [text]
        t0 = time.perf_counter()
        for idx, raw_clause in enumerate(raw_clauses):
            spoken_clause = normalize_for_speech(raw_clause)
            c0 = time.perf_counter()
            with self._lock:
                audio = self._tts.generate(spoken_clause, sid=0, speed=float(speed))
            clause_ms = (time.perf_counter() - c0) * 1000.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            samples = list(audio.samples)
            audio_s = len(samples) / float(self.sample_rate or 22050)
            wav_bytes = encode_wav_pcm16(samples, self.sample_rate)
            yield idx, raw_clause, wav_bytes, {
                "clause_idx": idx,
                "n_clauses": len(raw_clauses),
                "clause_ms": round(clause_ms, 1),
                "elapsed_ms": round(elapsed_ms, 1),
                "audio_s": round(audio_s, 2),
                "sample_rate": self.sample_rate,
            }


class PiperVitsTTS:
    """Piper VITS offline English TTS (CC BY 4.0 Alba medium / MIT code) via Sherpa-ONNX.

    Faster first-clause synthesis than Matcha+Vocos on ARM CPU; can be used standalone or for
    low-TTFA first-clause playback inside the 2 GiB cap.
    """

    def __init__(self, voice_dir: str = DEFAULT_VOICE_DIR, num_threads: int = 2):
        sherpa = _try_import_sherpa()
        if sherpa is None:
            raise RuntimeError("sherpa_onnx is not installed")
        pdir = os.path.join(voice_dir, _PIPER_VITS_DIR)
        model_p = os.path.join(pdir, "en_GB-alba-medium.onnx")
        tokens_p = os.path.join(pdir, "tokens.txt")
        lex_p = os.path.join(voice_dir, _LEXICON_FILE)
        data_dir = os.path.join(pdir, "espeak-ng-data")
        for p in (model_p, tokens_p, lex_p):
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing Piper VITS asset: {p}")

        cfg = sherpa.OfflineTtsConfig(
            model=sherpa.OfflineTtsModelConfig(
                vits=sherpa.OfflineTtsVitsModelConfig(
                    model=model_p,
                    tokens=tokens_p,
                    lexicon=lex_p,
                    data_dir=data_dir if os.path.isdir(data_dir) else "",
                ),
                num_threads=num_threads,
                provider="cpu",
            ),
            max_num_sentences=1,
        )
        self._tts = sherpa.OfflineTts(cfg)
        self.sample_rate = int(self._tts.sample_rate)
        _drop_page_cache((model_p, tokens_p, lex_p))
        self._lock = threading.Lock()

    def synthesize_wav(self, text: str, *, speed: float = 1.0) -> tuple[bytes, dict]:
        spoken = normalize_for_speech(text)
        t0 = time.perf_counter()
        with self._lock:
            audio = self._tts.generate(spoken, sid=0, speed=float(speed))
        total_ms = (time.perf_counter() - t0) * 1000.0
        samples = list(audio.samples)
        audio_s = len(samples) / float(self.sample_rate or 22050)
        wav_bytes = encode_wav_pcm16(samples, self.sample_rate)
        return wav_bytes, {
            "ttfa_ms": round(total_ms, 1),
            "total_ms": round(total_ms, 1),
            "audio_s": round(audio_s, 2),
            "rtf": round((total_ms / 1000.0) / max(audio_s, 1e-6), 3),
            "sample_rate": self.sample_rate,
            "engine": "vits-piper-en_GB-alba-medium",
        }

    def stream_wav_clauses(self, text: str, *, speed: float = 1.0):
        raw_clauses = split_clauses(text) or [text]
        t0 = time.perf_counter()
        for idx, raw_clause in enumerate(raw_clauses):
            spoken_clause = normalize_for_speech(raw_clause)
            c0 = time.perf_counter()
            with self._lock:
                audio = self._tts.generate(spoken_clause, sid=0, speed=float(speed))
            clause_ms = (time.perf_counter() - c0) * 1000.0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            samples = list(audio.samples)
            audio_s = len(samples) / float(self.sample_rate or 22050)
            wav_bytes = encode_wav_pcm16(samples, self.sample_rate)
            yield idx, raw_clause, wav_bytes, {
                "clause_idx": idx,
                "n_clauses": len(raw_clauses),
                "clause_ms": round(clause_ms, 1),
                "elapsed_ms": round(elapsed_ms, 1),
                "audio_s": round(audio_s, 2),
                "sample_rate": self.sample_rate,
                "engine": "vits-piper-en_GB-alba-medium",
            }


class PreSynthPrefixCache:
    """Boot-time cache of static number-free tool prefixes + acknowledgement earcon.

    Guarantees ZERO numbers are ever stored in cached audio: every numeric value is always
    synthesized live from the verified tool envelope while the static prefix plays.
    """

    def __init__(self, tts_synth_fn=None, *, prefixes: dict[str, str] | None = None):
        self.earcon_wav: bytes = generate_ack_earcon_wav()
        self.prefixes_text: dict[str, str] = dict(prefixes or STATIC_TOOL_PREFIXES)
        for k, txt in self.prefixes_text.items():
            if re.search(r"\d", txt):
                raise ValueError(f"cached static prefix {k!r} must not contain numbers: {txt!r}")
        self._cache: dict[str, tuple[bytes, dict]] = {}
        self.boot_ms: float = 0.0
        if tts_synth_fn is not None:
            self.warm(tts_synth_fn)

    def warm(self, tts_synth_fn) -> dict:
        t0 = time.perf_counter()
        for key, txt in self.prefixes_text.items():
            wav_b, meta = tts_synth_fn(txt)
            self._cache[key] = (wav_b, dict(meta))
        self.boot_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"n_prefixes": len(self._cache), "boot_ms": self.boot_ms}

    def get_prefix(self, tool: str) -> tuple[bytes, dict] | None:
        return self._cache.get(tool) or self._cache.get("default")


def asr_confidence_from_result(result) -> tuple[float | None, str | None]:
    """Per-utterance ASR confidence from a sherpa-onnx recognizer result, or (None, None).

    Feature-detected with ``getattr``: ``ys_log_probs`` is read first (the attribute the live
    Pi 5 probe verified on sherpa-onnx 2.0.3 -- see results/pi5/voice/sherpa_ys_probs_probe.json),
    then ``ys_probs`` as a fallback; either is used only when it holds token log-probabilities
    (every value <= 0). The confidence is the geometric mean token probability,
    exp(mean(logprob)), in [0, 1]. A result with neither attribute (or with values that are not
    log-probabilities) gives None. No text heuristic is used: a text heuristic is not ASR confidence.
    """
    for attr in ("ys_log_probs", "ys_probs"):
        vals = getattr(result, attr, None)
        if vals is None:
            continue
        try:
            lp = [float(v) for v in vals]
        except (TypeError, ValueError):
            continue
        if not lp or any((not math.isfinite(v)) or v > 0.0 for v in lp):
            continue
        conf = math.exp(sum(lp) / len(lp))
        return round(min(1.0, max(0.0, conf)), 6), f"sherpa_onnx.result.{attr}.geomean_token_prob"
    return None, None


def asr_result_fields(norm_text: str, result) -> dict:
    """The per-request ASR fields returned by ``transcribe_wav``: confidence (or None), its source, and
    ``asr_parseable`` (from ``score_asr_hypothesis_parseability``, a separate signal)."""
    conf, source = asr_confidence_from_result(result)
    _, meta = score_asr_hypothesis_parseability(norm_text)
    return {
        "asr_confidence": conf,
        "asr_confidence_source": source,
        "asr_parseable": bool(meta.get("parseable")),
    }


class MoonshineASR:
    """Moonshine Tiny English INT8 ASR (MIT) via Sherpa-ONNX (Apache-2.0)."""

    def __init__(self, voice_dir: str = DEFAULT_VOICE_DIR, num_threads: int = 2):
        sherpa = _try_import_sherpa()
        if sherpa is None:
            raise RuntimeError("sherpa_onnx is not installed")
        adir = os.path.join(voice_dir, _MOONSHINE_DIR)
        pre = os.path.join(adir, "preprocess.onnx")
        enc = os.path.join(adir, "encode.int8.onnx")
        unc = os.path.join(adir, "uncached_decode.int8.onnx")
        cac = os.path.join(adir, "cached_decode.int8.onnx")
        tok = os.path.join(adir, "tokens.txt")
        for p in (pre, enc, unc, cac, tok):
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing Moonshine asset: {p}")

        self._rec = sherpa.OfflineRecognizer.from_moonshine(
            preprocessor=pre,
            encoder=enc,
            uncached_decoder=unc,
            cached_decoder=cac,
            tokens=tok,
            num_threads=num_threads,
            provider="cpu",
        )
        _drop_page_cache((pre, enc, unc, cac, tok))
        self._lock = threading.Lock()

    def transcribe_wav(self, wav_bytes: bytes) -> dict:
        samples, sr = decode_wav_mono_float(wav_bytes, target_sr=16000)
        audio_s = len(samples) / float(sr)
        t0 = time.perf_counter()
        with self._lock:
            stream = self._rec.create_stream()
            stream.accept_waveform(sr, samples)
            self._rec.decode_stream(stream)
            result_obj = stream.result
            text = (result_obj.text or "").strip()
        asr_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (asr_ms / 1000.0) / max(audio_s, 1e-6)
        norm = normalize_asr_transcript(text)
        return {
            "text": norm,
            "raw_text": text,
            "asr_ms": round(asr_ms, 1),
            "audio_s": round(audio_s, 2),
            "rtf": round(rtf, 3),
            **asr_result_fields(norm, result_obj),
        }


def _encode_zipformer_bpe_hotwords(tokens_path: str, out_path: str) -> str:
    """Encode generic automotive hotwords into SentencePiece BPE pieces from tokens.txt."""
    vocab: set[str] = set()
    with open(tokens_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if parts:
                vocab.add(parts[0])
    encoded: list[str] = []
    for raw in _GENERIC_AUTOMOTIVE_HOTWORDS:
        word_part, boost = raw.rsplit(":", 1)
        word_part, boost = word_part.strip().upper(), boost.strip()
        pieces: list[str] = []
        ok = True
        for w in word_part.split():
            s = "\u2581" + w
            i = 0
            while i < len(s):
                matched = None
                for j in range(len(s), i, -1):
                    cand = s[i:j]
                    if cand in vocab:
                        matched = cand
                        break
                if matched is None:
                    ok = False
                    break
                pieces.append(matched)
                i += len(matched)
            if not ok:
                break
        if ok and pieces:
            encoded.append(f"{' '.join(pieces)} :{boost}")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(encoded) + "\n")
    return out_path


class ZipformerASR:
    """Zipformer-EN INT8 ASR (Apache-2.0) + BPE automotive hotwords + optional Silero VAD v5 (MIT)."""

    def __init__(self, voice_dir: str = DEFAULT_VOICE_DIR, num_threads: int = 2):
        sherpa = _try_import_sherpa()
        if sherpa is None:
            raise RuntimeError("sherpa_onnx is not installed")
        zdir = os.path.join(voice_dir, _ZIPFORMER_DIR)
        enc = os.path.join(zdir, "encoder-epoch-99-avg-1.int8.onnx")
        dec = os.path.join(zdir, "decoder-epoch-99-avg-1.int8.onnx")
        joi = os.path.join(zdir, "joiner-epoch-99-avg-1.int8.onnx")
        tok = os.path.join(zdir, "tokens.txt")
        for p in (enc, dec, joi, tok):
            if not os.path.exists(p):
                raise FileNotFoundError(f"missing Zipformer asset: {p}")

        import tempfile
        hw_path = os.path.join(tempfile.gettempdir(), "vgpt_zipformer_hotwords.bpe.txt")
        _encode_zipformer_bpe_hotwords(tok, hw_path)
        self._rec = sherpa.OfflineRecognizer.from_transducer(
            encoder=enc,
            decoder=dec,
            joiner=joi,
            tokens=tok,
            num_threads=num_threads,
            sample_rate=16000,
            feature_dim=80,
            decoding_method="modified_beam_search",
            hotwords_file=hw_path,
            hotwords_score=2.0,
            provider="cpu",
        )
        _drop_page_cache((enc, dec, joi, tok))

        self._vad = None
        vad_path = os.path.join(voice_dir, _SILERO_VAD_FILE)
        if os.path.exists(vad_path):
            cfg = sherpa.VadModelConfig()
            cfg.silero_vad.model = vad_path
            cfg.silero_vad.threshold = 0.4
            cfg.silero_vad.min_silence_duration = 0.25
            cfg.silero_vad.min_speech_duration = 0.1
            cfg.sample_rate = 16000
            cfg.num_threads = 1
            cfg.provider = "cpu"
            self._vad = sherpa.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
            _drop_page_cache((vad_path,))
        self._lock = threading.Lock()

    @property
    def vad_enabled(self) -> bool:
        return self._vad is not None

    def transcribe_wav(self, wav_bytes: bytes) -> dict:
        samples, sr = decode_wav_mono_float(wav_bytes, target_sr=16000)
        audio_s = len(samples) / float(sr)
        vad_ms = 0.0
        with self._lock:
            if self._vad is not None:
                tv0 = time.perf_counter()
                self._vad.reset()
                win = 512
                for i in range(0, len(samples), win):
                    chunk = samples[i : i + win]
                    if len(chunk) < win:
                        chunk = chunk + [0.0] * (win - len(chunk))
                    self._vad.accept_waveform(chunk)
                self._vad.flush()
                while not self._vad.empty():
                    self._vad.pop()
                vad_ms = (time.perf_counter() - tv0) * 1000.0
            t0 = time.perf_counter()
            stream = self._rec.create_stream()
            stream.accept_waveform(sr, samples)
            self._rec.decode_stream(stream)
            result_obj = stream.result
            text = (result_obj.text or "").strip()
        asr_ms = (time.perf_counter() - t0) * 1000.0
        rtf = (asr_ms / 1000.0) / max(audio_s, 1e-6)
        if text and text == text.upper() and any(c.isalpha() for c in text):
            text = text.lower()
        norm = normalize_asr_transcript(text)
        return {
            "text": norm,
            "raw_text": text,
            "asr_ms": round(asr_ms, 1),
            "vad_ms": round(vad_ms, 1),
            "audio_s": round(audio_s, 2),
            "rtf": round(rtf, 3),
            "engine": "zipformer-en-int8+hotwords",
            **asr_result_fields(norm, result_obj),
        }


class VoiceEngine:
    """Lazy-loading coordinator for offline ASR + TTS (prefers Zipformer+SileroVAD, falls back to Moonshine)."""

    def __init__(self, voice_dir: str = DEFAULT_VOICE_DIR, num_threads: int = 2):
        self.voice_dir = voice_dir
        self.num_threads = num_threads
        self._asr: ZipformerASR | MoonshineASR | None = None
        self._asr_label: str = "off"
        self._tts: MatchaTTS | None = None
        self._init_error: dict[str, str] = {}
        self._probe()

    def _probe(self) -> None:
        if _try_import_sherpa() is None:
            self._init_error["asr"] = "sherpa_onnx not installed"
            self._init_error["tts"] = "sherpa_onnx not installed"
            return
        try:
            self._asr = ZipformerASR(self.voice_dir, self.num_threads)
            vad_tag = "+silero-vad-v5 (MIT)" if self._asr.vad_enabled else ""
            self._asr_label = f"zipformer-en-int8+hotwords (Apache-2.0){vad_tag}"
        except Exception:  # noqa: BLE001
            try:
                self._asr = MoonshineASR(self.voice_dir, self.num_threads)
                self._asr_label = "moonshine-tiny-en-int8 (MIT)"
            except Exception as exc:  # noqa: BLE001
                self._init_error["asr"] = str(exc)
        try:
            self._tts = MatchaTTS(self.voice_dir, self.num_threads)
        except Exception as exc:  # noqa: BLE001
            self._init_error["tts"] = str(exc)

    def status(self) -> dict:
        return {
            "asr": self._asr is not None,
            "tts": self._tts is not None,
            "vad": bool(isinstance(self._asr, ZipformerASR) and self._asr.vad_enabled),
            "engines": {
                "asr": self._asr_label if self._asr else self._init_error.get("asr", "off"),
                "tts": "matcha-icefall-en_US-ljspeech (MIT)" if self._tts else self._init_error.get("tts", "off"),
            },
        }

    def transcribe_wav(self, wav_bytes: bytes) -> dict:
        if self._asr is None:
            raise RuntimeError(self._init_error.get("asr", "ASR unavailable"))
        return self._asr.transcribe_wav(wav_bytes)

    def synthesize_wav(self, text: str, *, speed: float = 1.0) -> tuple[bytes, dict]:
        if self._tts is None:
            raise RuntimeError(self._init_error.get("tts", "TTS unavailable"))
        return self._tts.synthesize_wav(text, speed=speed)

    def stream_tts_clauses(self, text: str, *, speed: float = 1.0):
        if self._tts is None:
            raise RuntimeError(self._init_error.get("tts", "TTS unavailable"))
        yield from self._tts.stream_wav_clauses(text, speed=speed)


_PARTIAL_PARSE_CUE_RE = re.compile(
    r"\b(?:battery|temp|temperature|soc|charge|range|speed|energy|consumption|efficiency|"
    r"compressor|adas|takeover|disengage|overheat|cruise|fault|dtc|code|outage|someip|"
    r"error|log|qnx|anomal|trip|light|warning|drop|compare|city|highway|why)\b",
    re.I,
)


def is_parseable_asr_partial(partial_text: str) -> bool:
    """True when an ASR partial has enough semantic cues for fast_call / rules to start early."""
    norm = normalize_asr_transcript(partial_text)
    words = norm.split()
    if len(words) < 3:
        return False
    return bool(_PARTIAL_PARSE_CUE_RE.search(norm))


class SpeculativeVoiceRunner:
    """Overlap LLM inference with trailing ASR audio on a stable partial transcript, then stream TTS.

    Protocol:
      1. Feed incremental ``(ts_ms, partial_text)`` updates from streaming/chunked ASR.
      2. Once a parseable normalized partial stays unchanged for ``stable_ms`` (default 200 ms),
         speculatively launch ``ask_fn(partial)`` on a background thread.
      3. On ``finalize(final_text)``:
         - If normalized final equals the speculative transcript, await the in-flight future
           (zero wasted compute; saves ASR tail latency).
         - Otherwise cancel/discard the speculative result and rerun ``ask_fn(final_text)``
           (increments ``wasted_speculations`` for accurate wasted-compute telemetry).
      4. Optionally stream TTS clause-by-clause via ``tts_stream_fn(spoken_text)`` so
         time-to-first-audio (TTFA) triggers on the first short clause.
    """

    def __init__(self, ask_fn, *, tts_stream_fn=None, cancel_fn=None, stable_ms: float = 200.0):
        from concurrent.futures import ThreadPoolExecutor

        self.ask_fn = ask_fn
        self.tts_stream_fn = tts_stream_fn
        self.cancel_fn = cancel_fn
        self.stable_ms = float(stable_ms)
        self._pool = ThreadPoolExecutor(max_workers=2)
        self.total_queries = 0
        self.speculative_starts = 0
        self.speculative_hits = 0
        self.wasted_speculations = 0

    def close(self) -> None:
        self._pool.shutdown(wait=False)

    @property
    def wasted_compute_rate(self) -> float:
        if self.total_queries <= 0:
            return 0.0
        return round(self.wasted_speculations / float(self.total_queries), 4)

    def run_utterance(
        self,
        partials,
        final_text: str | None = None,
        *,
        final_ready_ms: float | None = None,
    ) -> dict:
        """Process one utterance's partial stream + final transcript and return timing + result.

        ``partials`` may be any iterable (list or live streaming generator) yielding
        ``(ts_ms, partial_text)``. If ``final_text`` is None, the last yielded partial is used.
        """
        self.total_queries += 1
        t_start = time.perf_counter()

        last_norm = ""
        last_raw = ""
        stable_since_ms: float | None = None
        spec_norm: str | None = None
        spec_fut = None
        spec_started_at: float | None = None

        for ts_ms, raw_partial in partials:
            last_raw = raw_partial
            norm = normalize_asr_transcript(raw_partial)
            if norm != last_norm:
                last_norm = norm
                stable_since_ms = float(ts_ms)
            elif (
                spec_fut is None
                and stable_since_ms is not None
                and (float(ts_ms) - stable_since_ms) >= self.stable_ms
                and is_parseable_asr_partial(norm)
            ):
                spec_norm = norm
                spec_started_at = time.perf_counter()
                spec_fut = self._pool.submit(self.ask_fn, norm)
                self.speculative_starts += 1

        t_final_arrived = time.perf_counter()
        final_norm = normalize_asr_transcript(last_raw if final_text is None else final_text)
        spec_hit = False
        wasted = False

        if spec_fut is not None and spec_norm == final_norm:
            ans = spec_fut.result()
            spec_hit = True
            self.speculative_hits += 1
        else:
            if spec_fut is not None:
                spec_fut.cancel()
                if callable(self.cancel_fn):
                    try:
                        self.cancel_fn()
                    except Exception:
                        pass
                wasted = True
                self.wasted_speculations += 1
            ans = self.ask_fn(final_norm)

        t_ans_done = time.perf_counter()
        post_final_llm_ms = round((t_ans_done - t_final_arrived) * 1000.0, 2)

        spoken = ans.get("spoken", "") if isinstance(ans, dict) else str(ans or "")
        ttfa_ms = post_final_llm_ms
        full_tts_ms = 0.0
        n_clauses = 0
        audio_chunks: list[bytes] = []
        if self.tts_stream_fn is not None and spoken:
            t_tts0 = time.perf_counter()
            first_seen = False
            for _idx, _clause, wav_bytes, _meta in self.tts_stream_fn(spoken):
                audio_chunks.append(wav_bytes)
                n_clauses += 1
                if not first_seen:
                    ttfa_ms = round((time.perf_counter() - t_final_arrived) * 1000.0, 2)
                    first_seen = True
            full_tts_ms = round((time.perf_counter() - t_tts0) * 1000.0, 2)

        full_post_final_e2e_ms = round((time.perf_counter() - t_final_arrived) * 1000.0, 2)
        return {
            "final_transcript": final_norm,
            "speculative_transcript": spec_norm,
            "speculative_started": spec_fut is not None,
            "speculative_hit": spec_hit,
            "wasted_compute": wasted,
            "answer": ans,
            "post_final_llm_ms": post_final_llm_ms,
            "ttfa_ms": ttfa_ms,
            "full_tts_ms": full_tts_ms,
            "full_post_final_e2e_ms": full_post_final_e2e_ms,
            "n_tts_clauses": n_clauses,
            "wall_total_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
            "spec_overlap_ms": round((t_final_arrived - spec_started_at) * 1000.0, 2) if spec_started_at else 0.0,
        }
