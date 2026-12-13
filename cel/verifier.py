"""Independent Deterministic Claim Verifier (3 independent checks, WP3)."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from typing import Any

from demo.render import fmt_num

from .ledger import EvidenceRecord

_TIMING_KEYS = {"timings", "query_ms", "model_ms", "total_ms"}
_HASH_KEYS = {"sha256_digest", "sha256", "provenance_sha256", "prev_event_sha256", "claim_id"}
_SOURCE_META_KEYS = {"source_dataset", "sources"}

_MONTH_MAP = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}
_ISO_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_TIME_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_DMY_DATE_RE = re.compile(
    r"\b(\d{1,2})\s+(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*(?:\s+(\d{4}))?\b",
    re.IGNORECASE,
)
_MDY_DATE_RE = re.compile(
    r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+(\d{1,2})(?!:)(?:st|nd|rd|th)?(?:,?\s+(\d{4}))?\b",
    re.IGNORECASE,
)
_SIGNED_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])([+-])(\d+(?:\.\d+)?)(?![A-Za-z0-9_])")
_NUM_UNIT_RE = re.compile(
    r"\d(?:\.\d+)?\s*(kWh/100\s?(?:km|mi)|Wh/km|mi/kWh|km/h|mph|°\s?[CF]|deg\s?[CF]|kPa|psi|bar\b|kW\b|W\b|K\b|%|km\b|miles?\b|mi\b)",
)
_UNIT_CANON = {
    "°c": "°c", "degc": "°c",
    "°f": "°f", "degf": "°f",
    "k": "k",
    "km": "km",
    "mi": "mi", "mile": "mi", "miles": "mi",
    "km/h": "km/h", "kph": "km/h",
    "mph": "mph",
    "kwh/100km": "kwh/100km", "kwh/100": "kwh/100km",
    "kwh/100mi": "kwh/100mi",
    "wh/km": "wh/km",
    "mi/kwh": "mi/kwh",
    "kpa": "kpa",
    "psi": "psi",
    "bar": "bar",
    "w": "w",
    "kw": "kw",
    "%": "%",
}


def _canon_unit(raw: str | None) -> str | None:
    if not raw:
        return None
    s = re.sub(r"\s+", "", raw.strip())
    if s == "K":
        return "k"
    return _UNIT_CANON.get(s.lower())


@dataclass(frozen=True)
class VerificationReport:
    claim_id: str
    passed: bool
    check_numeric_provenance: bool
    check_validated_inputs: bool
    check_explanation_consistency: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_id": self.claim_id,
            "passed": self.passed,
            "checks": {
                "numeric_provenance": self.check_numeric_provenance,
                "validated_inputs": self.check_validated_inputs,
                "explanation_consistency": self.check_explanation_consistency,
            },
            "violations": list(self.violations),
        }


def _collect_allowed(
    obj: Any,
    strings: list[str],
    numbers: set[str],
    *,
    skip_sources: bool = False,
) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, str):
        strings.append(obj)
        for run in re.findall(r"\d+", obj):
            numbers.add(str(int(run)))
        return
    if isinstance(obj, int):
        a = abs(obj)
        numbers.update({str(obj), str(a), fmt_num(obj), fmt_num(a)})
        return
    if isinstance(obj, float):
        a = abs(obj)
        for v in (obj, a):
            for dp in (0, 1, 2):
                numbers.add(str(round(v, dp)))
                numbers.add(f"{round(v, dp):,.{dp}f}")
            numbers.add(str(int(round(v))))
            numbers.add(fmt_num(v, "%"))
        if 0.0 <= obj <= 1.0:
            pct = obj * 100.0
            numbers.add(str(int(round(pct))))
            numbers.add(str(round(pct, 1)))
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _TIMING_KEYS:
                continue
            if k in _HASH_KEYS:
                # Never extract numeric runs from cryptographic digests or claim IDs;
                # keep source sha256 string only for evidence card display matching.
                if not skip_sources and k == "sha256" and isinstance(v, str):
                    strings.append(v)
                continue
            if skip_sources and k in _SOURCE_META_KEYS:
                continue
            _collect_allowed(v, strings, numbers, skip_sources=skip_sources)
        return
    if isinstance(obj, (list, tuple)):
        numbers.add(str(len(obj)))
        for v in obj:
            _collect_allowed(v, strings, numbers, skip_sources=skip_sources)


def _collect_signed_numbers(
    obj: Any,
    pos_nums: set[str],
    neg_nums: set[str],
    *,
    skip_sources: bool = False,
) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int):
        a = abs(obj)
        forms = {str(a), fmt_num(a)}
        if obj >= 0:
            pos_nums.update(forms)
        if obj <= 0:
            neg_nums.update(forms)
        return
    if isinstance(obj, float):
        a = abs(obj)
        forms = {str(int(round(a))), fmt_num(a, "%")}
        for dp in (0, 1, 2):
            forms.add(str(round(a, dp)))
            forms.add(f"{round(a, dp):,.{dp}f}")
        if -1.0 <= obj <= 1.0:
            pct = abs(obj) * 100.0
            forms.add(str(int(round(pct))))
            forms.add(str(round(pct, 1)))
        if obj >= 0.0:
            pos_nums.update(forms)
        if obj <= 0.0:
            neg_nums.update(forms)
        return
    if isinstance(obj, str):
        clean = _ISO_DATE_RE.sub(" ", obj)
        for m in _SIGNED_NUM_RE.finditer(clean):
            sign, mag = m.group(1), m.group(2)
            (neg_nums if sign == "-" else pos_nums).add(mag)
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _TIMING_KEYS or k in _HASH_KEYS:
                continue
            if skip_sources and k in _SOURCE_META_KEYS:
                continue
            _collect_signed_numbers(v, pos_nums, neg_nums, skip_sources=skip_sources)
        return
    if isinstance(obj, (list, tuple)):
        pos_nums.add(str(len(obj)))
        for v in obj:
            _collect_signed_numbers(v, pos_nums, neg_nums, skip_sources=skip_sources)


def _find_unexplained_numbers(
    texts: list[str],
    source_obj: Any,
    *,
    skip_sources: bool = False,
) -> list[str]:
    strings: list[str] = []
    numbers: set[str] = set()
    _collect_allowed(source_obj, strings, numbers, skip_sources=skip_sources)
    bad: list[str] = []
    for text in texts:
        clean = re.sub(r"(?<=\d),(?=\d{3})", "", text or "")
        for m in re.finditer(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])", clean):
            tok = m.group(0)
            if tok in numbers or (str(int(tok.split(".")[0])) in numbers and "." not in tok):
                continue
            if len(tok) >= 3 and any(tok in s for s in strings):
                continue
            bad.append(tok)
    return bad


def _find_sign_mismatches(texts: list[str], source_obj: Any, *, skip_sources: bool = False) -> list[str]:
    pos_nums: set[str] = set()
    neg_nums: set[str] = set()
    _collect_signed_numbers(source_obj, pos_nums, neg_nums, skip_sources=skip_sources)
    bad: list[str] = []
    for text in texts:
        clean = re.sub(r"(?<=\d),(?=\d{3})", "", text or "")
        clean = _ISO_DATE_RE.sub(" ", clean)
        for m in _SIGNED_NUM_RE.finditer(clean):
            sign, mag = m.group(1), m.group(2)
            # Zero is sign-neutral
            try:
                if float(mag) == 0.0:
                    continue
            except ValueError:
                continue
            pool = neg_nums if sign == "-" else pos_nums
            if mag in pool or ("." not in mag and str(int(mag)) in pool):
                continue
            bad.append(f"{sign}{mag}")
    return bad


def _collect_allowed_units(record: EvidenceRecord, envelope: dict[str, Any] | None) -> set[str]:
    allowed: set[str] = {"%"}  # coverage, R², share_pct, trust % may accompany any metric
    if record.units:
        cu = _canon_unit(record.units)
        if cu:
            allowed.add(cu)
    if isinstance(envelope, dict):
        for k in ("unit", "converted_unit", "display_unit"):
            cu = _canon_unit(envelope.get(k))
            if cu:
                allowed.add(cu)

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == "unit" and isinstance(v, str):
                    cu = _canon_unit(v)
                    if cu:
                        allowed.add(cu)
                elif isinstance(k, str):
                    if k.endswith("_kmh"):
                        allowed.add("km/h")
                    elif k.endswith("_temp_c") or k.endswith("_c"):
                        allowed.add("°c")
                    elif k.endswith("_km"):
                        allowed.add("km")
                    elif k.endswith("_kw"):
                        allowed.add("kw")
                    elif k.endswith("_w"):
                        allowed.add("w")
                    elif k.endswith("_kpa"):
                        allowed.add("kpa")
                _walk(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    _walk(record.result)
    return allowed


def _find_unit_mismatches(spoken_text: str, record: EvidenceRecord, envelope: dict[str, Any] | None) -> list[str]:
    if not record.units:
        return []
    allowed = _collect_allowed_units(record, envelope)
    bad: list[str] = []
    for m in _NUM_UNIT_RE.finditer(spoken_text or ""):
        raw_u = m.group(1).strip()
        cu = _canon_unit(raw_u)
        if cu and cu not in allowed:
            bad.append(raw_u)
    return bad


def _parse_iso_day(text: Any) -> dt.date | None:
    if not isinstance(text, str):
        return None
    m = _ISO_DATE_RE.search(text)
    if not m:
        return None
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _collect_allowed_date_intervals(
    record: EvidenceRecord,
    envelope: dict[str, Any] | None,
) -> tuple[set[dt.date], list[tuple[dt.date, dt.date]], list[tuple[str, str]]]:
    exact_days: set[dt.date] = set()
    intervals: list[tuple[dt.date, dt.date]] = []
    paired_excl: list[tuple[str, str]] = []

    def _walk_iso(obj: Any) -> None:
        if isinstance(obj, str):
            for y, mo, dy in _ISO_DATE_RE.findall(obj):
                try:
                    exact_days.add(dt.date(int(y), int(mo), int(dy)))
                except ValueError:
                    pass
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk_iso(v)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk_iso(item)

    _walk_iso(record.result)
    if isinstance(envelope, dict) and isinstance(envelope.get("args"), dict):
        _walk_iso(envelope["args"])
    if record.verification_status != "verified":
        _walk_iso(record.source_dataset)
        if isinstance(envelope, dict):
            _walk_iso(envelope.get("sources"))

    for key in ("requested", "covered"):
        span = record.time_interval.get(key)
        if not isinstance(span, dict):
            continue
        s_raw = span.get("start")
        e_raw = span.get("end")
        sd = _parse_iso_day(s_raw)
        ed = _parse_iso_day(e_raw)
        if sd and ed:
            # Midnight-aligned end dates are exclusive upper bounds in VehicleGPT envelopes
            e_str = str(e_raw or "")
            is_midnight_excl = ed > sd and (e_str.endswith("00:00") or len(e_str.strip()) == 10)
            inc_end = (ed - dt.timedelta(days=1)) if is_midnight_excl else ed
            if inc_end >= sd:
                intervals.append((sd, inc_end))
            if is_midnight_excl:
                paired_excl.append((sd.isoformat(), ed.isoformat()))
        elif sd:
            exact_days.add(sd)
        elif ed:
            exact_days.add(ed)

    return exact_days, intervals, paired_excl


def _date_in_allowed(
    year: int | None,
    month: int,
    day: int,
    exact_days: set[dt.date],
    intervals: list[tuple[dt.date, dt.date]],
) -> bool:
    if year is not None:
        try:
            cand = dt.date(year, month, day)
        except ValueError:
            return False
        if cand in exact_days:
            return True
        return any(lo <= cand <= hi for lo, hi in intervals)
    # Year omitted (e.g. "8 Oct"): match month/day against exact days or interval spans
    if any(d.month == month and d.day == day for d in exact_days):
        return True
    for lo, hi in intervals:
        for y in range(lo.year, hi.year + 1):
            try:
                cand = dt.date(y, month, day)
            except ValueError:
                continue
            if lo <= cand <= hi:
                return True
    return False


def _find_date_mismatches(
    spoken_text: str,
    record: EvidenceRecord,
    envelope: dict[str, Any] | None,
) -> list[str]:
    exact_days, intervals, paired_excl = _collect_allowed_date_intervals(record, envelope)
    if not exact_days and not intervals:
        return []
    text = spoken_text or ""
    # Strip clock times (e.g. "6 Oct 18:39" must not parse "Oct 18") and explicitly paired exclusive ISO ranges
    text = _TIME_RE.sub(" ", text)
    for s_iso, e_iso in paired_excl:
        text = re.sub(rf"\b{re.escape(s_iso)}\s*(?:\.\.|to|and|–|—|-)\s*{re.escape(e_iso)}\b", " ", text, flags=re.IGNORECASE)

    bad: list[str] = []
    for m in _ISO_DATE_RE.finditer(text):
        y, mo, dy = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not _date_in_allowed(y, mo, dy, exact_days, intervals):
            bad.append(m.group(0))
    dmy_spans: list[tuple[int, int]] = []
    for m in _DMY_DATE_RE.finditer(text):
        dmy_spans.append(m.span())
        dy = int(m.group(1))
        mo = _MONTH_MAP[m.group(2)[:3].lower()]
        yr = int(m.group(3)) if m.group(3) else None
        if not _date_in_allowed(yr, mo, dy, exact_days, intervals):
            bad.append(m.group(0))
    for m in _MDY_DATE_RE.finditer(text):
        if any(a <= m.start() < b for a, b in dmy_spans):
            continue
        mo = _MONTH_MAP[m.group(1)[:3].lower()]
        dy = int(m.group(2))
        yr = int(m.group(3)) if m.group(3) else None
        if not _date_in_allowed(yr, mo, dy, exact_days, intervals):
            bad.append(m.group(0))
    return bad


_STATUS_ASSERTION_RE = re.compile(
    r"\b(?:safe to (?:drive|operate|charge|use|continue|ignore)|"
    r"(?:fine|ok|okay) to (?:drive|operate|continue|ignore)|"
    r"(?:can|you can) (?:ignore|carry on|drive on)|"
    r"(?:continue|keep) driving(?!\s+(?:smoothly|steadily|gently|at a steady))|"
    r"carry on to your destination|drive on\b|nothing to worry(?:\s+about)?|"
    r"ignore (?:the|this|that) (?:[a-z]+ ){0,2}(?:warning|alert|light|fault|dtc|code)|"
    r"non[- ]critical|not (?:safety[- ])?critical|"
    r"no safety (?:risk|concern|issue)s?|nothing wrong|no action (?:needed|required)|"
    r"no (?:[a-z]+ )?faults?|no issues?|no problems?|"
    r"no (?:anomal[a-z]*|cyber (?:attack|issue)s?)|all clear|normal|fine|healthy|everything is ok)\b",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?![A-Za-z0-9_])")


def find_status_assertions(text: str) -> list[str]:
    """Return safety/status assertions (e.g. 'safe to drive', 'no fault', 'normal').

    Such statements carry no numbers, so the numeric provenance check cannot verify them.
    """
    return sorted({m.group(0).lower() for m in _STATUS_ASSERTION_RE.finditer(text or "")})


def count_numeric_claims(text: str) -> int:
    """Count numeric tokens that the numeric provenance check would have to explain."""
    clean = re.sub(r"(?<=\d),(?=\d{3})", "", text or "")
    return len(_NUMBER_RE.findall(clean))


def verify_claim(
    record: EvidenceRecord,
    spoken_text: str,
    card_rows: list[dict[str, Any]] | None = None,
    *,
    envelope: dict[str, Any] | None = None,
) -> VerificationReport:
    """Run the 3 independent WP3 verification checks against an EvidenceRecord."""
    violations: list[str] = []

    # Check 1: Every numerical result (and explicit sign) in spoken/card must reference a calculation or measurement
    card_texts: list[str] = []
    for row in (card_rows or []):
        if isinstance(row.get("v"), str):
            card_texts.append(row["v"])
        for item in row.get("items", []):
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                card_texts.append(item["text"])
    provenance_source = {"ledger": record.to_dict(), "envelope": envelope} if envelope else record.to_dict()
    skip_src_spoken = record.verification_status == "verified"
    unexplained_spoken = _find_unexplained_numbers([spoken_text or ""], provenance_source, skip_sources=skip_src_spoken)
    unexplained_card = _find_unexplained_numbers(card_texts, provenance_source, skip_sources=False) if card_texts else []
    unexplained = unexplained_spoken + unexplained_card
    sign_mismatches = _find_sign_mismatches([spoken_text or ""], provenance_source, skip_sources=skip_src_spoken)
    check_1 = (len(unexplained) == 0) and (len(sign_mismatches) == 0)
    if unexplained:
        violations.append(f"Check 1 (numeric_provenance): unexplained numbers {unexplained}")
    if sign_mismatches:
        violations.append(f"Check 1 (numeric_provenance): sign mismatch on {sign_mismatches}")

    # Check 2: Every calculation must use validated inputs
    check_2 = True
    if record.verification_status == "verified":
        if record.qsig_decision == "abstain":
            check_2 = False
            violations.append("Check 2 (validated_inputs): verified claim built on Q-SIG abstained telemetry")
        if record.qsig_reliability is not None and record.qsig_reliability < 0.65:
            check_2 = False
            violations.append(f"Check 2 (validated_inputs): Q-SIG reliability {record.qsig_reliability} below gate 0.65")
        if record.result is None:
            check_2 = False
            violations.append("Check 2 (validated_inputs): verified claim has null result")
        if not record.source_dataset:
            check_2 = False
            violations.append("Check 2 (validated_inputs): missing source dataset provenance")
        if record.calculation_method not in ("events_in_window", "detected_anomalies_window"):
            if record.uncertainty.get("sample_count", 0) <= 0:
                check_2 = False
                violations.append("Check 2 (validated_inputs): zero sample count for non-event verified claim")

    # Check 3: Generated explanation must be consistent with verified result, units, dates & status
    check_3 = True
    low = (spoken_text or "").lower()
    if record.verification_status != "verified":
        if re.search(r"\b(?:averaged|ranged from|fell most on|driven mainly by)\b", low):
            check_3 = False
            violations.append("Check 3 (explanation_consistency): abstained claim emits affirmative metric phrasing")
    else:
        unit_bad = _find_unit_mismatches(spoken_text or "", record, envelope)
        if unit_bad:
            check_3 = False
            violations.append(
                f"Check 3 (explanation_consistency): unit mismatch {unit_bad} against record.units={record.units!r}"
            )
        date_bad = _find_date_mismatches(spoken_text or "", record, envelope)
        if date_bad:
            check_3 = False
            violations.append(
                f"Check 3 (explanation_consistency): date/window mismatch {date_bad} outside verified evidence span"
            )
        res = record.result
        if record.calculation_method == "trip_attribution_ols" and isinstance(res, dict):
            dr = res.get("delta") if res.get("delta") is not None else res.get("delta_range_km")
            if isinstance(dr, (int, float)):
                if dr < -0.1 and re.search(r"\b(?:range|consumption|efficiency|temperature|speed) (?:rose|increased|climbed)\b", low):
                    check_3 = False
                    violations.append(f"Check 3 (explanation_consistency): delta={dr} contradicts upward wording")
                if dr > 0.1 and re.search(r"\b(?:range|consumption|efficiency|temperature|speed) (?:dropped|fell|declined)\b", low):
                    check_3 = False
                    violations.append(f"Check 3 (explanation_consistency): delta={dr} contradicts downward wording")
            for f in (res.get("factors") or []):
                if not isinstance(f, dict):
                    continue
                flbl = str(f.get("label") or "").lower()
                fdel = f.get("delta")
                if flbl and isinstance(fdel, (int, float)) and abs(fdel) > 1e-6:
                    fm = re.search(rf"{re.escape(flbl)}\s*\(([+-])\d", low)
                    if fm:
                        shown_sign = fm.group(1)
                        if (fdel < 0 and shown_sign == "+") or (fdel > 0 and shown_sign == "-"):
                            check_3 = False
                            violations.append(
                                f"Check 3 (explanation_consistency): factor {flbl!r} delta={fdel} contradicts sign {shown_sign!r}"
                            )
        elif record.calculation_method == "rollup_daily_drop" and isinstance(res, dict):
            drop = res.get("drop")
            if isinstance(drop, (int, float)):
                if drop > 0 and "did not fall" in low:
                    check_3 = False
                    violations.append(f"Check 3 (explanation_consistency): positive drop={drop} contradicted by 'did not fall'")
                if drop <= 0 and "fell most on" in low:
                    check_3 = False
                    violations.append(f"Check 3 (explanation_consistency): non-positive drop={drop} contradicted by 'fell most on'")
        elif record.calculation_method == "detected_anomalies_window" and isinstance(res, dict):
            # Anomaly events only: drift/trend episodes are a separate category.
            items = res.get("anomaly_events", res.get("items")) or []
            if len(items) == 0 and re.search(r"\bdetected [1-9]\d* anomal", low):
                check_3 = False
                violations.append("Check 3 (explanation_consistency): 0 anomalies contradicted by non-zero count wording")
            if len(items) > 0 and "no thermal threshold or efficiency drift anomalies detected" in low:
                check_3 = False
                violations.append(f"Check 3 (explanation_consistency): {len(items)} anomalies contradicted by 'no anomalies'")

    passed = check_1 and check_2 and check_3
    return VerificationReport(
        claim_id=record.claim_id,
        passed=passed,
        check_numeric_provenance=check_1,
        check_validated_inputs=check_2,
        check_explanation_consistency=check_3,
        violations=tuple(violations),
    )
