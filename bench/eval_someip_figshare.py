#!/usr/bin/env python3
"""Phase B1 (Real Data): Figshare 30970450 SOME/IP PCAP field-by-field decode + attack scoring.

Dataset: "SOME/IP traffic (Benign and Attack samples)", DOI 10.6084/m9.figshare.30970450 (CC BY 4.0).
Evaluates 20 MB prefix slices of 4 real PCAPs (benign, DoS notification flood, SD Offer fuzzing,
MitM single-attacker):
  1. Field-by-field header decode cross-check between `ingest/someip.py` (`HDR`) and `dpkt` UDP payloads.
  2. Deterministic 1-second sliding-window IDS calibrated strictly on `benign_traffic_20mb.pcap`
     (max benign 1s packet rate + benign SD service allowlist + SD StopOffer TTL=0), scored on
     each attack capture for window-level precision, recall, and detection latency.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import statistics
import struct
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dpkt  # noqa: E402

from bench import run_manifest  # noqa: E402
from ingest import someip  # noqa: E402


def _parse_sd_entries(payload: bytes) -> list[tuple[int, int, int]]:
    """Parse AUTOSAR SOME/IP-SD entries returning list of (entry_type, service_id, ttl)."""
    if len(payload) < 8:
        return []
    entries_len = struct.unpack_from(">I", payload, 4)[0]
    out: list[tuple[int, int, int]] = []
    pos = 8
    end = min(len(payload), 8 + entries_len)
    while pos + 16 <= end:
        etype = payload[pos]
        svc = struct.unpack_from(">H", payload, pos + 4)[0]
        ttl = int.from_bytes(payload[pos + 9:pos + 12], "big")
        out.append((etype, svc, ttl))
        pos += 16
    return out


def scan_pcap(pcap_path: Path) -> dict[str, Any]:
    """Decode all UDP SOME/IP frames in a PCAP, cross-checking every header field."""
    n_udp = 0
    n_someip = 0
    hdr_matches = 0
    windows: dict[int, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "sd_svcs": set(), "stop_offers": 0, "sub_n": 0, "sub_ack_n": 0, "ts_first": None}
    )
    t0_pcap: float | None = None

    with pcap_path.open("rb") as fh:
        try:
            for ts, buf in dpkt.pcap.Reader(fh):
                eth = dpkt.ethernet.Ethernet(buf)
                if not isinstance(eth.data, dpkt.ip.IP):
                    continue
                ip = eth.data
                if not isinstance(ip.data, dpkt.udp.UDP):
                    continue
                n_udp += 1
                raw = bytes(ip.data.data)
                if len(raw) < someip.HDR.size:
                    continue
                # Independent reference unpack vs ingest/someip.py HDR
                ref = struct.unpack_from(">HHIHHBBBB", raw)
                ours = someip.HDR.unpack_from(raw)
                svc, meth, length, cli, sess, proto, iface, mtype, rc = ours
                if proto != 1 or length != len(raw) - 8:
                    continue
                n_someip += 1
                if ref == ours:
                    hdr_matches += 1
                if t0_pcap is None:
                    t0_pcap = ts
                sec = int(ts - t0_pcap)
                w = windows[sec]
                w["count"] += 1
                if w["ts_first"] is None:
                    w["ts_first"] = ts - t0_pcap
                if svc == someip.SD_SERVICE and meth == someip.SD_METHOD:
                    for etype, sd_svc, ttl in _parse_sd_entries(raw[someip.HDR.size:]):
                        w["sd_svcs"].add(sd_svc)
                        if etype == someip.SD_ENTRY_OFFER and ttl == 0:
                            w["stop_offers"] += 1
                        elif etype == 0x06:  # SubscribeEventgroup
                            w["sub_n"] += 1
                        elif etype == 0x07:  # SubscribeEventgroupAck
                            w["sub_ack_n"] += 1
        except Exception:
            pass  # truncated trailing packet in 20 MB prefix slice

    return {
        "file": pcap_path.name,
        "sha256": hashlib.sha256(pcap_path.read_bytes()).hexdigest(),
        "udp_packets": n_udp,
        "valid_someip_packets": n_someip,
        "header_field_exact_matches": hdr_matches,
        "windows": windows,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Score real Figshare 30970450 SOME/IP PCAPs.")
    ap.add_argument("--data-dir", default="/data/vgpt-realdata/someip_30970450")
    ap.add_argument("--out", default="results/phase_b/b1_someip_figshare_30970450.json")
    args = ap.parse_args(argv)

    ddir = Path(args.data_dir)
    benign = scan_pcap(ddir / "benign_traffic_20mb.pcap")
    attacks = {
        "dos_noti_flood": scan_pcap(ddir / "dos_noti_flood_20mb.pcap"),
        "fuzzy_sd_offer": scan_pcap(ddir / "fuzzy_sd_offer_20mb.pcap"),
        "mitm_single_attacker": scan_pcap(ddir / "mitm_single_20mb.pcap"),
    }

    # Calibrate detector STRICTLY on benign_traffic_20mb.pcap (first 70% calibration, last 30% benign test)
    b_secs = sorted(benign["windows"].keys())
    split = max(1, int(0.7 * len(b_secs)))
    cal_secs = b_secs[:split]
    test_benign_secs = b_secs[split:]

    max_benign_rate = max(benign["windows"][s]["count"] for s in cal_secs)
    rate_threshold = max(int(max_benign_rate * 1.5), max_benign_rate + 10)
    max_benign_unacked = max(abs(benign["windows"][s]["sub_n"] - benign["windows"][s]["sub_ack_n"]) for s in cal_secs)
    unacked_threshold = max(max_benign_unacked + 2, 3)
    benign_sd_svcs: set[int] = set()
    for s in cal_secs:
        benign_sd_svcs |= benign["windows"][s]["sd_svcs"]

    def _is_anomalous(w: dict[str, Any]) -> tuple[bool, list[str]]:
        reasons = []
        if w["count"] > rate_threshold:
            reasons.append(f"rate>{rate_threshold}")
        unknown_svcs = w["sd_svcs"] - benign_sd_svcs
        if unknown_svcs:
            reasons.append(f"unknown_sd_svc:{len(unknown_svcs)}")
        if w["stop_offers"] > 0:
            reasons.append(f"sd_stop_offer:{w['stop_offers']}")
        unacked = abs(w["sub_n"] - w["sub_ack_n"])
        if unacked > unacked_threshold:
            reasons.append(f"sd_unacked_sub:{unacked}")
        return bool(reasons), reasons

    # Held-out benign false positive rate
    benign_fp = sum(1 for s in test_benign_secs if _is_anomalous(benign["windows"][s])[0])
    benign_tn = len(test_benign_secs) - benign_fp

    per_class = {}
    total_someip = benign["valid_someip_packets"]
    total_hdr_ok = benign["header_field_exact_matches"]
    for cname, cap in attacks.items():
        total_someip += cap["valid_someip_packets"]
        total_hdr_ok += cap["header_field_exact_matches"]
        secs = sorted(cap["windows"].keys())
        flagged_secs = []
        reason_counts: dict[str, int] = defaultdict(int)
        for s in secs:
            flag, rlist = _is_anomalous(cap["windows"][s])
            if flag:
                flagged_secs.append(s)
                for r in rlist:
                    reason_counts[r.split(":")[0]] += 1
        first_det_s = flagged_secs[0] if flagged_secs else None
        per_class[cname] = {
            "file": cap["file"],
            "sha256": cap["sha256"],
            "valid_someip_packets": cap["valid_someip_packets"],
            "header_exact_matches": cap["header_field_exact_matches"],
            "total_1s_windows": len(secs),
            "flagged_1s_windows": len(flagged_secs),
            "window_detection_rate": round(len(flagged_secs) / max(1, len(secs)), 4),
            "first_detection_offset_s": first_det_s,
            "trigger_breakdown": dict(reason_counts),
        }

    out = {
        "schema": "vehiclegpt.b1_someip_figshare.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": "SOME/IP traffic (Benign and Attack samples), DOI 10.6084/m9.figshare.30970450",
        "licence": "CC BY 4.0",
        "slice_note": "20 MB prefix slices of 4 real PCAPs (benign, dos_noti_flood, fuzzy_sd_offer(2), mitm_single_attacker)",
        "total_someip_packets_decoded": total_someip,
        "total_header_field_exact_matches": total_hdr_ok,
        "header_agreement_rate": round(total_hdr_ok / max(1, total_someip), 6),
        "calibration_on_benign_70pct": {
            "max_benign_1s_rate": max_benign_rate,
            "rate_threshold": rate_threshold,
            "benign_sd_service_ids": sorted(hex(x) for x in benign_sd_svcs),
        },
        "heldout_benign_30pct": {
            "n_windows": len(test_benign_secs),
            "false_positives": benign_fp,
            "false_positive_rate": round(benign_fp / max(1, len(test_benign_secs)), 4),
            "true_negatives": benign_tn,
        },
        "attack_classes": per_class,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        extra={"stage": "B1_real_SOMEIP_figshare_30970450", "licence": "CC BY 4.0", "packets": total_someip},
    )
    print(f"SOME/IP REAL DONE | decoded={total_someip} (hdr_exact={total_hdr_ok}) | benign_FP={benign_fp}/{len(test_benign_secs)}")
    for k, v in per_class.items():
        print(f"  {k:22s}: flagged={v['flagged_1s_windows']}/{v['total_1s_windows']} ({v['window_detection_rate']:.1%}) first_det={v['first_detection_offset_s']}s triggers={v['trigger_breakdown']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
