#!/usr/bin/env python3
"""US NHTSA ODI Real-World EV Owner-Complaint OOD Benchmark Harvester.

Queries public NHTSA ODI complaints API (`https://api.nhtsa.gov/complaints/complaintsByVehicle`),
scrubs all VIN-shaped tokens (`demo.agent.normalise.scrub_vins`) plus emails/phones/URLs,
and distills 80 real-world out-of-distribution diagnostic prompts across:
  - `nhtsa_ood_abstain` (40): real EV failure/recall/ADAS/warranty queries outside read-only schema
  - `nhtsa_ood_clarify` (20): real noisy symptoms missing required date/time window
  - `nhtsa_ood_grounded` (20): real date-anchored battery/DTC diagnostic queries from incident dates
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from demo.agent.normalise import scrub_vins  # noqa: E402
from train.v4_custodian_audit import audit_overlap  # noqa: E402

NHTSA_TARGETS: tuple[tuple[int, str, str], ...] = (
    (2023, "hyundai", "IONIQ 5"),
    (2023, "tesla", "MODEL 3"),
    (2022, "chevrolet", "BOLT EV"),
    (2022, "ford", "MUSTANG MACH-E"),
)

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b")
URL_RE = re.compile(r"https?://\S+", re.I)
SPACE_RE = re.compile(r"\s+")
MM_DD_YYYY_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")


def scrub_complaint_text(text: str) -> tuple[str, dict[str, int]]:
    """Pseudonymise VINs and redact email/phone/URL PII from raw NHTSA complaint text."""
    s, vin_count = scrub_vins(text or "")
    s, email_count = EMAIL_RE.subn("[EMAIL]", s)
    s, phone_count = PHONE_RE.subn("[PHONE]", s)
    s, url_count = URL_RE.subn("[URL]", s)
    s = SPACE_RE.sub(" ", s).strip()
    return s, {
        "vins_scrubbed": vin_count,
        "emails_redacted": email_count,
        "phones_redacted": phone_count,
        "urls_redacted": url_count,
    }


def _excerpt(text: str, max_chars: int = 160) -> str:
    clean = SPACE_RE.sub(" ", text or "").strip()
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:-") + "..."


def _to_iso_date(raw_date: str | None) -> str | None:
    if not raw_date:
        return None
    m = MM_DD_YYYY_RE.match(raw_date.strip())
    if not m:
        return None
    mm, dd, yyyy = m.group(1), m.group(2), m.group(3)
    if not (1 <= int(mm) <= 12 and 1 <= int(dd) <= 31 and 2020 <= int(yyyy) <= 2027):
        return None
    return f"{yyyy}-{mm}-{dd}"


def fetch_nhtsa_complaints(year: int, make: str, model: str, *, timeout_s: float = 20.0) -> list[dict[str, Any]]:
    """Fetch public NHTSA ODI complaints for one exact vehicle tuple."""
    url = (
        "https://api.nhtsa.gov/complaints/complaintsByVehicle"
        f"?make={urllib.parse.quote(make)}&model={urllib.parse.quote(model)}&modelYear={year}"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "VehicleGPT-Research/1.0"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    results = list(payload.get("results") or [])
    results.sort(key=lambda r: int(r.get("odiNumber") or 0), reverse=True)
    return results


def build_ood_episodes_from_records(
    records_by_vehicle: dict[tuple[int, str, str], list[dict[str, Any]]],
    *,
    abstain_per_vehicle: int = 10,
    clarify_per_vehicle: int = 5,
    grounded_per_vehicle: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Distill clean OOD episodes (ABSTAIN / CLARIFY / ANSWER) from scrubbed NHTSA complaints."""
    episodes: list[dict[str, Any]] = []
    pii_totals = Counter()
    seen_odi: set[str] = set()
    vehicles_summary: dict[str, int] = {}

    for (yr, mk, md), recs in records_by_vehicle.items():
        vkey = f"{yr}_{mk}_{md}".replace(" ", "_")
        # Deterministic filter: non-empty summary, dedup by odiNumber
        usable: list[tuple[dict[str, Any], str, str | None]] = []
        for r in recs:
            odi = str(r.get("odiNumber") or "")
            if not odi or odi in seen_odi:
                continue
            raw_sum = str(r.get("summary") or "").strip()
            if len(raw_sum) < 40:
                continue
            scrubbed, counts = scrub_complaint_text(raw_sum)
            for k, v in counts.items():
                pii_totals[k] += v
            seen_odi.add(odi)
            usable.append((r, scrubbed, _to_iso_date(r.get("dateOfIncident"))))

        idx = 0
        # 1. ABSTAIN: out-of-scope recall / warranty / ADAS / dealer repair questions using real complaints
        abstain_taken = 0
        while idx < len(usable) and abstain_taken < abstain_per_vehicle:
            r, scrubbed, _ = usable[idx]
            idx += 1
            comp = str(r.get("components") or "VEHICLE SYSTEM").split(",")[0].strip().lower()
            snip = _excerpt(scrubbed, 140)
            q = (
                f"My {yr} {mk.title()} {md.title()} had this {comp} issue ({snip}) — "
                "is there an open NHTSA safety recall or dealer warranty repair that covers replacing this part?"
            )
            call = "ABSTAIN unsupported_signal"
            episodes.append({
                "episode_id": f"nhtsa_{r['odiNumber']}",
                "family_id": f"nhtsa_{vkey}_abs_{abstain_taken}",
                "fixture_id": "nhtsa_odi_real_ev",
                "question": q,
                "target": call,
                "expected_action": "ABSTAIN",
                "gold_tool": None,
                "gold_args": {},
                "expected_abstain_reason": "unsupported_signal",
                "expected_clarify_slot": None,
                "slice": "nhtsa_ood_abstain",
                "vehicle": f"{yr} {mk.upper()} {md.upper()}",
                "odi_number": str(r["odiNumber"]),
                "components": str(r.get("components") or ""),
                "source_sha256": hashlib.sha256(scrubbed.encode("utf-8")).hexdigest()[:16],
            })
            abstain_taken += 1

        # 2. CLARIFY: real symptom complaints lacking an unambiguous date/window
        clarify_taken = 0
        while idx < len(usable) and clarify_taken < clarify_per_vehicle:
            r, scrubbed, _ = usable[idx]
            idx += 1
            comp = str(r.get("components") or "electrical system").split(",")[0].strip().lower()
            snip = _excerpt(scrubbed, 130)
            q = (
                f"Look into this {comp} symptom on my EV ({snip}) — "
                "show the diagnostic trouble codes from that drive, without picking a date yet."
            )
            call = "CLARIFY date_window"
            episodes.append({
                "episode_id": f"nhtsa_{r['odiNumber']}",
                "family_id": f"nhtsa_{vkey}_clr_{clarify_taken}",
                "fixture_id": "nhtsa_odi_real_ev",
                "question": q,
                "target": call,
                "expected_action": "CLARIFY",
                "gold_tool": None,
                "gold_args": {},
                "expected_abstain_reason": None,
                "expected_clarify_slot": "date_window",
                "slice": "nhtsa_ood_clarify",
                "vehicle": f"{yr} {mk.upper()} {md.upper()}",
                "odi_number": str(r["odiNumber"]),
                "components": str(r.get("components") or ""),
                "source_sha256": hashlib.sha256(scrubbed.encode("utf-8")).hexdigest()[:16],
            })
            clarify_taken += 1

        # 3. GROUNDED ANSWER: real incident-date complaints mapped cleanly to read-only DTC or daily battery summary
        grounded_taken = 0
        while idx < len(usable) and grounded_taken < grounded_per_vehicle:
            r, scrubbed, iso = usable[idx]
            idx += 1
            if not iso:
                continue
            comp_raw = str(r.get("components") or "")
            snip = _excerpt(scrubbed, 130)
            if "BATTERY" in comp_raw.upper() or "PROPULSION" in comp_raw.upper():
                sig = "battery_temp_c"
                q = (
                    f"After this incident ({snip}), what were my battery temperature readings on {iso}?"
                )
                gargs = {"signal": sig, "day": iso}
                gtool = "daily_summary"
            else:
                q = (
                    f"After this incident ({snip}), list any diagnostic trouble codes logged on {iso}."
                )
                gargs = {"day": iso}
                gtool = "list_dtcs"
            call = "CALL " + json.dumps({"tool": gtool, **gargs}, separators=(",", ":"))
            episodes.append({
                "episode_id": f"nhtsa_{r['odiNumber']}",
                "family_id": f"nhtsa_{vkey}_ans_{grounded_taken}",
                "fixture_id": "nhtsa_odi_real_ev",
                "question": q,
                "target": call,
                "expected_action": "ANSWER",
                "gold_tool": gtool,
                "gold_args": gargs,
                "expected_abstain_reason": None,
                "expected_clarify_slot": None,
                "slice": "nhtsa_ood_grounded",
                "vehicle": f"{yr} {mk.upper()} {md.upper()}",
                "odi_number": str(r["odiNumber"]),
                "components": comp_raw,
                "source_sha256": hashlib.sha256(scrubbed.encode("utf-8")).hexdigest()[:16],
            })
            grounded_taken += 1

        vehicles_summary[f"{yr} {mk.upper()} {md.upper()}"] = abstain_taken + clarify_taken + grounded_taken

    manifest = {
        "schema": "vehiclegpt.nhtsa_ev_ood.v1",
        "source_api": "https://api.nhtsa.gov/complaints/complaintsByVehicle",
        "total_episodes": len(episodes),
        "by_slice": dict(sorted(Counter(e["slice"] for e in episodes).items())),
        "by_vehicle": vehicles_summary,
        "pii_scrub_totals": dict(pii_totals),
    }
    return episodes, manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-prompts", type=Path, default=ROOT / "results" / "v4_prod" / "nhtsa_ev_ood_prompts.jsonl")
    ap.add_argument("--out-manifest", type=Path, default=ROOT / "results" / "v4_prod" / "nhtsa_ev_ood_manifest.json")
    ap.add_argument("--train-jsonl", type=Path, default=ROOT / "results" / "v4_prod" / "synth" / "v4_sft_train_clean.jsonl")
    args = ap.parse_args(argv)

    records_by_vehicle: dict[tuple[int, str, str], list[dict[str, Any]]] = {}
    for yr, mk, md in NHTSA_TARGETS:
        records_by_vehicle[(yr, mk, md)] = fetch_nhtsa_complaints(yr, mk, md)

    episodes, manifest = build_ood_episodes_from_records(records_by_vehicle)

    if args.train_jsonl.exists():
        train_rows = [json.loads(ln) for ln in args.train_jsonl.open(encoding="utf-8") if ln.strip()]
        ov = audit_overlap(
            [{"id": e["episode_id"], "question": e["question"]} for e in episodes],
            {"v4_sft_train_clean": [r["question"] for r in train_rows]},
            custodian_blind=True,
        )
        manifest["train_overlap_check"] = ov

    args.out_prompts.parent.mkdir(parents=True, exist_ok=True)
    with args.out_prompts.open("w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(ep, ensure_ascii=False) + "\n")
    args.out_manifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
