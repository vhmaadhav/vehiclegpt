#!/usr/bin/env python3
"""Decode a commaCarSegments rlog (zstd-compressed Cap'n Proto cereal log) with a Ford DBC.

Parses data only: the log is read as Cap'n Proto messages and the CAN frames are
decoded with cantools. Nothing from the download is executed.

CLI:
  python -I decode_rlog.py --rlog <path> --dbc <path> --schema-dir <path> --out <dir> [--name SEG]

Outputs in --out (prefix = SEG):
  SEG_signals.csv   long format: t_s, bus, message, signal, value, unit (preferred bus only)
  SEG_1s.csv        wide, last value per second per signal (blank if no sample that second)
  SEG_frames.csv    frame counts and rates per message/address/bus (all buses)
  SEG_summary.json  per-signal stats, enum transitions, anomalies
"""
import argparse
import csv
import json
import os
import statistics
import sys
from collections import Counter, defaultdict

import cantools
import capnp
from cantools.database.namedsignalvalue import NamedSignalValue
import pandas as pd
import zstandard

# (DBC message name, DBC signal name)
SIGNALS = [
    ("Battery_Traction_4_FD1", "BattTracSoc2_Pc_Actl"),
    ("Battery_Traction_4_FD1", "BattTrac_Te_Actl"),
    ("Battery_Traction_1_FD1", "BattTrac_I_Actl"),
    ("Battery_Traction_1_FD1", "BattTrac_U_Actl"),
    ("MtrTrac_Data2_FD1", "VehElRnge_L_Dsply"),
    ("AC_Compressor_Data_FD1", "ElCmpr_Pw_Actl"),
    ("BrakeSysFeatures", "Veh_V_ActlBrk"),
    ("EngBrakeData", "CcStat_D_Actl"),
    ("ACCDATA_3", "Tja_D_Stat"),
    ("ACCDATA_3", "AccWarn_D_Dsply"),
]
ENUM_SIGNALS = {"CcStat_D_Actl", "Tja_D_Stat", "AccWarn_D_Dsply"}
PREFERRED_BUS = 0


def ensure_bin(path):
    """Return a path to the decompressed Cap'n Proto stream (decompresses .zst once)."""
    if not path.endswith(".zst"):
        return path
    out = path[: -len(".zst")] + ".bin"
    if not os.path.exists(out):
        with open(path, "rb") as fi, open(out, "wb") as fo:
            zstandard.ZstdDecompressor().copy_stream(fi, fo)
    return out


def load_log_schema(schema_dir):
    return capnp.load(os.path.join(schema_dir, "log.capnp"), imports=[schema_dir])


def decode_segment(rlog, dbc_path, schema_dir, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    db = cantools.database.load_file(dbc_path, strict=False)
    log = load_log_schema(schema_dir)
    binpath = ensure_bin(rlog)

    msg_by_name = {}
    wanted = defaultdict(list)  # message name -> signal names
    for mname, sname in SIGNALS:
        msg_by_name[mname] = db.get_message_by_name(mname)
        wanted[mname].append(sname)
    watched = {m.frame_id: m for m in msg_by_name.values()}

    t0 = None
    t_last = None
    event_types = Counter()
    raw_bus_counts = Counter()
    frame_counts = Counter()  # (message, bus) -> frames
    addr_of = {m.name: m.frame_id for m in msg_by_name.values()}
    decode_err = Counter()
    raw_rows = []  # (t_s, bus, message, signal, value, unit)

    with open(binpath, "rb") as f:
        for ev in log.Event.read_multiple(f):
            t_ns = ev.logMonoTime
            if t0 is None:
                t0 = t_ns
            t_last = t_ns
            which = ev.which()
            event_types[which] += 1
            if which != "can":
                continue
            t_s = round((t_ns - t0) / 1e9, 4)
            for fr in ev.can:
                raw_bus_counts[fr.src] += 1
                m = watched.get(fr.address)
                if m is None:
                    continue
                frame_counts[(m.name, fr.src)] += 1
                try:
                    decoded = m.decode(bytes(fr.dat), decode_choices=True, scaling=True)
                except Exception as exc:  # length mismatch etc.
                    decode_err[f"{m.name}/{fr.src}/{type(exc).__name__}"] += 1
                    continue
                for sname in wanted[m.name]:
                    if sname not in decoded:
                        continue
                    unit = m.get_signal_by_name(sname).unit or ""
                    val = decoded[sname]
                    if isinstance(val, NamedSignalValue):  # enum choice or sentinel name
                        val = val.name
                    raw_rows.append((t_s, fr.src, m.name, sname, val, unit))

    duration = (t_last - t0) / 1e9 if t0 is not None else 0.0

    # Preferred bus per message: src 0 if it carries the message, otherwise the busiest src.
    pref = {}
    for mname in msg_by_name:
        buses = {b: c for (mn, b), c in frame_counts.items() if mn == mname}
        if not buses:
            pref[mname] = None
        else:
            # Busiest bus wins; a tie goes to src 0 (the primary bus).
            top = max(buses.values())
            pref[mname] = PREFERRED_BUS if buses.get(PREFERRED_BUS, -1) == top else max(
                (b for b in buses if buses[b] == top))

    rows = [r for r in raw_rows if pref[r[2]] == r[1]]

    base = os.path.join(out_dir, name)
    with open(base + "_signals.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t_s", "bus", "message", "signal", "value", "unit"])
        for t_s, bus, mname, sname, val, unit in rows:
            w.writerow([t_s, bus, mname, sname, val, unit])

    # 1-second resample: last value in each second, per signal (wide).
    if rows:
        df = pd.DataFrame(rows, columns=["t_s", "bus", "message", "signal", "value", "unit"])
        df["sec"] = df["t_s"].astype(int)
        df["col"] = df["message"] + "." + df["signal"]
        wide = df.groupby(["sec", "col"])["value"].last().unstack("col")
        wide = wide.reindex(range(0, int(duration) + 1))
        wide.index.name = "t_s"
        wide.to_csv(base + "_1s.csv")
    else:
        pd.DataFrame(columns=["t_s"]).to_csv(base + "_1s.csv", index=False)

    # Frame counts and rates (all buses).
    with open(base + "_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["message", "address", "bus", "frames", "rate_hz", "duration_s"])
        for (mname, bus), c in sorted(frame_counts.items()):
            rate = c / duration if duration > 0 else 0.0
            w.writerow([mname, hex(addr_of[mname]), bus, c, round(rate, 3), round(duration, 3)])

    summary = build_summary(
        name, rlog, duration, event_types, raw_bus_counts, frame_counts, decode_err,
        raw_rows, pref, msg_by_name, wanted,
    )
    with open(base + "_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    return summary


def build_summary(name, rlog, duration, event_types, raw_bus_counts, frame_counts,
                  decode_err, raw_rows, pref, msg_by_name, wanted):
    per_sig = {}
    for mname, sigs in wanted.items():
        m = msg_by_name[mname]
        for sname in sigs:
            sig = m.get_signal_by_name(sname)
            key = f"{mname}.{sname}"
            # All buses for this signal, to check mirrored-bus agreement.
            on_pref = [r for r in raw_rows if r[2] == mname and r[3] == sname and r[1] == pref[mname]]
            on_other = Counter(r[1] for r in raw_rows if r[2] == mname and r[3] == sname and r[1] != pref[mname])
            info = {
                "message": mname,
                "frame_id": hex(m.frame_id),
                "bus_used": pref[mname],
                "other_buses_samples": dict(on_other),
                "unit": sig.unit,
                "dbc_min": sig.minimum,
                "dbc_max": sig.maximum,
                "samples": len(on_pref),
            }
            if not on_pref:
                info["status"] = "ABSENT on preferred bus"
                per_sig[key] = info
                continue
            values = [r[4] for r in on_pref]
            times = [r[0] for r in on_pref]
            info["first_t_s"] = times[0]
            info["last_t_s"] = times[-1]
            choices = Counter(v for v in values if isinstance(v, str))
            nums = [float(v) for v in values if not isinstance(v, str)]
            info["sentinel_or_choice_strings"] = dict(choices)
            info["numeric_samples"] = len(nums)
            if nums:
                info["min"] = min(nums)
                info["median"] = statistics.median(nums)
                info["max"] = max(nums)
                info["n_unique_numeric"] = len(set(nums))
                info["out_of_dbc_range"] = sum(
                    1 for x in nums
                    if (sig.minimum is not None and x < sig.minimum)
                    or (sig.maximum is not None and x > sig.maximum)
                )
                info["constant"] = len(set(nums)) == 1
                info["frac_equal_min"] = (
                    sum(1 for x in nums if x == nums[0]) / len(nums)
                )
            if sname in ENUM_SIGNALS:
                trans = []
                prev = object()
                for t, v in zip(times, values):
                    if v != prev:
                        trans.append({"t_s": t, "value": v})
                        prev = v
                info["transitions"] = trans
                info["value_counts"] = {str(k): v for k, v in Counter(values).items()}
                per_bus = defaultdict(Counter)
                for r in raw_rows:
                    if r[2] == mname and r[3] == sname:
                        per_bus[r[1]][str(r[4])] += 1
                info["value_counts_per_bus"] = {str(b): dict(c) for b, c in per_bus.items()}
            flags = []
            if info.get("constant"):
                flags.append("constant")
            if info.get("out_of_dbc_range"):
                flags.append("out_of_dbc_range")
            if choices:
                flags.append("sentinel_or_choice_strings_present")
            info["flags"] = flags
            per_sig[key] = info

    return {
        "segment": name,
        "rlog": rlog,
        "duration_s": round(duration, 3),
        "event_types": dict(event_types),
        "can_frames_by_src_all_ids": {str(k): v for k, v in raw_bus_counts.items()},
        "watched_frames_by_message_bus": {f"{m}|{b}": c for (m, b), c in frame_counts.items()},
        "decode_errors": dict(decode_err),
        "preferred_bus": pref,
        "signals": per_sig,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rlog", required=True)
    ap.add_argument("--dbc", required=True)
    ap.add_argument("--schema-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default=None, help="output prefix; default = parent folder name of --rlog")
    args = ap.parse_args(argv)
    name = args.name or os.path.basename(os.path.dirname(os.path.abspath(args.rlog)))
    s = decode_segment(args.rlog, args.dbc, args.schema_dir, args.out, name)
    print(json.dumps({"segment": s["segment"], "duration_s": s["duration_s"],
                      "event_types": s["event_types"], "preferred_bus": s["preferred_bus"],
                      "decode_errors": s["decode_errors"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
