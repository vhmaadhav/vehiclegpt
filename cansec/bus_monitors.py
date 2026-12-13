"""Bus-specialized CAN integrity monitors for C-CAN, P-CAN, and B-CAN (WP3–WP5).

Design principles (pure Python stdlib, streaming-capable):
  - Calibrated strictly from benign training frames (`fit_bus_profile`) with
    bounded interval/Hamming reservoirs so millions of frames stream in small RAM.
  - Empirically distinguishes periodic IDs (C-CAN / P-CAN) from event-driven /
    aperiodic IDs (B-CAN) so normal event traffic never triggers cadence alarms.
  - Empirically discovers rolling counters (low nibble, high nibble, or full byte
    incrementing `+1 mod M` in >=97% of benign consecutive steps) without requiring
    a proprietary OEM DBC file.
  - B-CAN includes dedicated UDS (`0x700..0x7FF`) service inspection for
    unauthorized diagnostic spoofing (`0x10/0x11/0x27/0x2E/0x31/0x34/0x3E`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from .residual import ResidualBusProfile, ResidualProfileBuilder
from .types import (
    BUS_B_CAN,
    BUS_C_CAN,
    BUS_P_CAN,
    COUNTER_STATUS_AMBIGUOUS,
    COUNTER_STATUS_NONE,
    COUNTER_STATUS_VERIFIED,
    VERDICT_BENIGN,
    VERDICT_SUSPECTED_DOS,
    VERDICT_SUSPECTED_FUZZING,
    VERDICT_SUSPECTED_SPOOFING,
    VERDICT_SUSPECTED_UDS_SPOOFING,
    BusMonitorFinding,
    CANFrame,
    canonical_sha256,
)

# Sensitive UDS service IDs monitored on diagnostic CAN IDs (ISO 14229-1)
SENSITIVE_UDS_SIDS: dict[int, str] = {
    0x10: "DiagnosticSessionControl",
    0x11: "ECUReset",
    0x27: "SecurityAccess",
    0x28: "CommunicationControl",
    0x2E: "WriteDataByIdentifier",
    0x31: "RoutineControl",
    0x34: "RequestDownload",
    0x3D: "WriteMemoryByAddress",
    0x3E: "TesterPresent",
}


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _hamming_distance_bytes(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    dist = sum((a[i] ^ b[i]).bit_count() for i in range(n))
    dist += 8 * abs(len(a) - len(b))
    return dist


def _is_uds_can_id(can_id: int) -> bool:
    return (0x700 <= can_id <= 0x7FF) or (0x18DA0000 <= can_id <= 0x18DBFFFF)


def _extract_uds_sid(frame: CANFrame) -> int | None:
    if len(frame.data) < 2:
        return None
    pci_type = (frame.data[0] >> 4) & 0x0F
    if pci_type == 0:  # Single Frame: low nibble is length, byte 1 is SID
        sf_len = frame.data[0] & 0x0F
        if sf_len >= 1:
            return int(frame.data[1])
    elif pci_type == 1 and len(frame.data) >= 3:  # First Frame: byte 2 is SID
        return int(frame.data[2])
    return None


@dataclass(frozen=True)
class CANIdProfile:
    """Empirical benign operating profile for a single CAN arbitration ID."""

    can_id: int
    frame_count: int
    valid_dlcs: tuple[int, ...]
    is_periodic: bool
    dt_min: float
    dt_p05: float
    dt_p50: float
    dt_p95: float
    dt_p99: float
    byte_min: tuple[int, ...]
    byte_max: tuple[int, ...]
    byte_unique_counts: tuple[int, ...]
    mean_hamming_step: float
    p99_hamming_step: float
    counter_nibbles: tuple[tuple[int, str, int], ...]  # VERIFIED_COUNTER fields only
    benign_uds_sids: tuple[int, ...] = ()
    dt_max: float = 0.0
    ambiguous_counter_nibbles: tuple[tuple[int, str, int], ...] = ()
    counter_status: str = COUNTER_STATUS_NONE
    payload_regime_var_steps: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "can_id": f"0x{self.can_id:03X}",
            "frame_count": self.frame_count,
            "valid_dlcs": list(self.valid_dlcs),
            "is_periodic": self.is_periodic,
            "dt_min": round(self.dt_min, 6),
            "dt_p05": round(self.dt_p05, 6),
            "dt_p50": round(self.dt_p50, 6),
            "dt_p95": round(self.dt_p95, 6),
            "dt_p99": round(self.dt_p99, 6),
            "dt_max": round(self.dt_max, 6),
            "byte_min": list(self.byte_min),
            "byte_max": list(self.byte_max),
            "byte_unique_counts": list(self.byte_unique_counts),
            "mean_hamming_step": round(self.mean_hamming_step, 4),
            "p99_hamming_step": round(self.p99_hamming_step, 4),
            "counter_nibbles": [list(x) for x in self.counter_nibbles],
            "ambiguous_counter_nibbles": [list(x) for x in self.ambiguous_counter_nibbles],
            "counter_status": self.counter_status,
            "payload_regime_var_steps": int(self.payload_regime_var_steps),
            "benign_uds_sids": list(self.benign_uds_sids),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CANIdProfile":
        cid_raw = d["can_id"]
        cid = int(cid_raw, 16) if isinstance(cid_raw, str) else int(cid_raw)
        c_nibs = tuple((int(a), str(b), int(c)) for a, b, c in d.get("counter_nibbles", []))
        a_nibs = tuple((int(a), str(b), int(c)) for a, b, c in d.get("ambiguous_counter_nibbles", []))
        default_status = (
            COUNTER_STATUS_VERIFIED if c_nibs
            else (COUNTER_STATUS_AMBIGUOUS if a_nibs else COUNTER_STATUS_NONE)
        )
        return cls(
            can_id=cid,
            frame_count=int(d["frame_count"]),
            valid_dlcs=tuple(int(x) for x in d["valid_dlcs"]),
            is_periodic=bool(d["is_periodic"]),
            dt_min=float(d["dt_min"]),
            dt_p05=float(d["dt_p05"]),
            dt_p50=float(d["dt_p50"]),
            dt_p95=float(d["dt_p95"]),
            dt_p99=float(d["dt_p99"]),
            dt_max=float(d.get("dt_max", 0.0)),
            byte_min=tuple(int(x) for x in d["byte_min"]),
            byte_max=tuple(int(x) for x in d["byte_max"]),
            byte_unique_counts=tuple(int(x) for x in d["byte_unique_counts"]),
            mean_hamming_step=float(d["mean_hamming_step"]),
            p99_hamming_step=float(d["p99_hamming_step"]),
            counter_nibbles=c_nibs,
            ambiguous_counter_nibbles=a_nibs,
            counter_status=str(d.get("counter_status", default_status)),
            payload_regime_var_steps=int(d.get("payload_regime_var_steps", 0)),
            benign_uds_sids=tuple(int(x) for x in d.get("benign_uds_sids", [])),
        )


@dataclass(frozen=True)
class BusProfile:
    """Calibrated benign profile for an entire CAN bus (C-CAN, P-CAN, or B-CAN)."""

    bus: str
    total_frames: int
    duration_s: float
    bus_rate_p50_fps: float
    bus_rate_p99_fps: float
    id_profiles: dict[int, CANIdProfile]
    uds_ids: tuple[int, ...]
    checksum_sha256: str = ""
    residual_profile: ResidualBusProfile | None = None

    @property
    def known_ids(self) -> set[int]:
        return set(self.id_profiles.keys())

    def to_dict(self) -> dict[str, Any]:
        core: dict[str, Any] = {
            "bus": self.bus,
            "total_frames": self.total_frames,
            "duration_s": round(self.duration_s, 6),
            "bus_rate_p50_fps": round(self.bus_rate_p50_fps, 4),
            "bus_rate_p99_fps": round(self.bus_rate_p99_fps, 4),
            "uds_ids": [f"0x{x:03X}" for x in self.uds_ids],
            "id_profiles": {
                f"0x{cid:03X}": prof.to_dict()
                for cid, prof in sorted(self.id_profiles.items())
            },
        }
        if self.residual_profile is not None:
            core["residual_profile"] = self.residual_profile.to_dict()
        return {**core, "checksum_sha256": canonical_sha256(core)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BusProfile":
        expected = d.get("checksum_sha256", "")
        core = {k: v for k, v in d.items() if k != "checksum_sha256"}
        if expected and canonical_sha256(core) != expected:
            raise ValueError(f"BusProfile checksum mismatch for bus {d.get('bus')!r}")
        profs: dict[int, CANIdProfile] = {}
        for k, v in d.get("id_profiles", {}).items():
            cid = int(k, 16) if isinstance(k, str) else int(k)
            profs[cid] = CANIdProfile.from_dict(v)
        uds_ids = tuple(int(x, 16) if isinstance(x, str) else int(x) for x in d.get("uds_ids", []))
        raw_res = d.get("residual_profile")
        res_prof = ResidualBusProfile.from_dict(raw_res) if isinstance(raw_res, dict) else None
        return cls(
            bus=str(d["bus"]),
            total_frames=int(d["total_frames"]),
            duration_s=float(d["duration_s"]),
            bus_rate_p50_fps=float(d["bus_rate_p50_fps"]),
            bus_rate_p99_fps=float(d["bus_rate_p99_fps"]),
            id_profiles=profs,
            uds_ids=uds_ids,
            checksum_sha256=str(expected or canonical_sha256(core)),
            residual_profile=res_prof,
        )


def _stride_append(buf: list[float], val: float, count: int, cap: int) -> None:
    if len(buf) < cap:
        buf.append(val)
    else:
        # Deterministic replacement keeping bounded O(cap) memory
        idx = count % cap
        if (count // cap) <= 2 or (count % (count // cap + 1) == 0):
            buf[idx] = val


def fit_bus_profile(
    bus: str,
    frames: Iterable[CANFrame],
    *,
    max_intervals_per_id: int = 4096,
    fit_residual: bool = True,
) -> BusProfile:
    """Build an empirical benign BusProfile strictly from benign training frames."""
    acc: dict[int, dict[str, Any]] = {}
    first_ts: float | None = None
    last_ts: float | None = None
    total_frames = 0
    sec_counts: dict[int, int] = {}
    res_builder = ResidualProfileBuilder(bus) if fit_residual else None

    for fr in frames:
        total_frames += 1
        if res_builder is not None:
            res_builder.update(fr)
        ts = float(fr.timestamp)
        if first_ts is None or ts < first_ts:
            first_ts = ts
        if last_ts is None or ts > last_ts:
            last_ts = ts
        sec_bucket = int(math.floor(ts))
        sec_counts[sec_bucket] = sec_counts.get(sec_bucket, 0) + 1

        st = acc.get(fr.can_id)
        if st is None:
            st = {
                "count": 0,
                "dlcs": set(),
                "last_ts": None,
                "dts": [],
                "dt_n": 0,
                "dt_max": 0.0,
                "last_data": None,
                "hammings": [],
                "ham_sum": 0,
                "ham_n": 0,
                "bmin": [255] * 8,
                "bmax": [0] * 8,
                "buniq": [set() for _ in range(8)],
                "cnt_tot": 0,
                "var2_tot": 0,
                "var3_tot": 0,
                "low_inc": [0] * 8,
                "high_inc": [0] * 8,
                "byte_inc": [0] * 8,
                "low_inc_var3": [0] * 8,
                "high_inc_var3": [0] * 8,
                "byte_inc_var3": [0] * 8,
                "uds_sids": set(),
            }
            acc[fr.can_id] = st

        st["count"] += 1
        st["dlcs"].add(int(fr.dlc))

        if _is_uds_can_id(fr.can_id):
            sid = _extract_uds_sid(fr)
            if sid is not None:
                st["uds_sids"].add(sid)

        if st["last_ts"] is not None:
            dt = ts - st["last_ts"]
            if dt >= 0.0:
                if dt > st["dt_max"]:
                    st["dt_max"] = dt
                _stride_append(st["dts"], dt, st["dt_n"], max_intervals_per_id)
                st["dt_n"] += 1
        st["last_ts"] = ts

        for i in range(min(len(fr.data), 8)):
            b = fr.data[i]
            if b < st["bmin"][i]:
                st["bmin"][i] = b
            if b > st["bmax"][i]:
                st["bmax"][i] = b
            if len(st["buniq"][i]) < 256:
                st["buniq"][i].add(b)

        prev_data: bytes | None = st["last_data"]
        if prev_data is not None:
            hd = float(_hamming_distance_bytes(prev_data, fr.data))
            _stride_append(st["hammings"], hd, st["ham_n"], max_intervals_per_id)
            st["ham_sum"] += hd
            st["ham_n"] += 1

            n_bytes = min(len(prev_data), len(fr.data), 8)
            st["cnt_tot"] += 1
            n_diff = sum(1 for k in range(n_bytes) if prev_data[k] != fr.data[k])
            if n_diff >= 2:
                st["var2_tot"] += 1
            is_var3 = n_diff >= 3
            if is_var3:
                st["var3_tot"] += 1
            for i in range(n_bytes):
                pb, cb = prev_data[i], fr.data[i]
                if ((pb + 1) & 0x0F) == (cb & 0x0F):
                    st["low_inc"][i] += 1
                    if is_var3:
                        st["low_inc_var3"][i] += 1
                if (((pb >> 4) + 1) & 0x0F) == ((cb >> 4) & 0x0F):
                    st["high_inc"][i] += 1
                    if is_var3:
                        st["high_inc_var3"][i] += 1
                if ((pb + 1) & 0xFF) == cb:
                    st["byte_inc"][i] += 1
                    if is_var3:
                        st["byte_inc_var3"][i] += 1

        st["last_data"] = fr.data

    id_profiles: dict[int, CANIdProfile] = {}
    uds_ids: list[int] = []
    for cid, st in acc.items():
        dts = sorted(st["dts"])
        dt_min = dts[0] if dts else 0.0
        dt_p05 = _quantile(dts, 0.05)
        dt_p50 = _quantile(dts, 0.50)
        dt_p95 = _quantile(dts, 0.95)
        dt_p99 = _quantile(dts, 0.99)
        is_periodic = (
            st["count"] >= 15
            and dt_p50 > 1e-4
            and dt_p50 <= 1.5
            and (dt_p95 / max(dt_p50, 1e-6)) <= 2.5
            and (dt_p95 / max(dt_p05, 1e-6)) <= 4.0
        )
        hams = sorted(st["hammings"])
        mean_ham = (st["ham_sum"] / st["ham_n"]) if st["ham_n"] else 0.0
        p99_ham = _quantile(hams, 0.99)

        raw_candidates: list[tuple[int, str, int]] = []
        if st["cnt_tot"] >= 20:
            for i in range(8):
                # Require genuine cycling (at least 8 distinct values so constant bytes aren't flagged)
                uniq = len(st["buniq"][i])
                if st["byte_inc"][i] / st["cnt_tot"] >= 0.97 and uniq >= 16:
                    raw_candidates.append((i, "byte", 256))
                elif st["low_inc"][i] / st["cnt_tot"] >= 0.97 and uniq >= 8:
                    raw_candidates.append((i, "low", 16))
                elif st["high_inc"][i] / st["cnt_tot"] >= 0.97 and uniq >= 8:
                    raw_candidates.append((i, "high", 16))

        # M7 WP1.5 RC-1: Ambiguity-aware rolling-counter discovery
        # Separate true rolling counters (VERIFIED_COUNTER) from additive checksums that
        # only step +1 mod M in lockstep during static-payload calibration (AMBIGUOUS_COUNTER).
        counters: list[tuple[int, str, int]] = []
        ambiguous_counters: list[tuple[int, str, int]] = []
        if len(raw_candidates) == 1:
            counters.append(raw_candidates[0])
            counter_status = COUNTER_STATUS_VERIFIED
        elif len(raw_candidates) >= 2:
            var3_tot = st["var3_tot"]
            if var3_tot >= 20:
                for cand in raw_candidates:
                    bidx, mode, _ = cand
                    inc_v = (
                        st["byte_inc_var3"][bidx] if mode == "byte"
                        else (st["low_inc_var3"][bidx] if mode == "low" else st["high_inc_var3"][bidx])
                    )
                    if (inc_v / var3_tot) >= 0.97:
                        counters.append(cand)
                    else:
                        ambiguous_counters.append(cand)
                counter_status = COUNTER_STATUS_VERIFIED if counters else COUNTER_STATUS_AMBIGUOUS
            else:
                # Static payload regime during calibration: candidates are indistinguishable -> AMBIGUOUS
                ambiguous_counters.extend(raw_candidates)
                counter_status = COUNTER_STATUS_AMBIGUOUS
        else:
            counter_status = COUNTER_STATUS_NONE

        bmin = tuple(x if st["bmax"][idx] >= x else 0 for idx, x in enumerate(st["bmin"]))
        bmax = tuple(st["bmax"])
        buniq = tuple(len(s) for s in st["buniq"])

        if _is_uds_can_id(cid) or st["uds_sids"]:
            uds_ids.append(cid)

        id_profiles[cid] = CANIdProfile(
            can_id=cid,
            frame_count=st["count"],
            valid_dlcs=tuple(sorted(st["dlcs"])),
            is_periodic=is_periodic,
            dt_min=dt_min,
            dt_p05=dt_p05,
            dt_p50=dt_p50,
            dt_p95=dt_p95,
            dt_p99=dt_p99,
            dt_max=st["dt_max"],
            byte_min=bmin,
            byte_max=bmax,
            byte_unique_counts=buniq,
            mean_hamming_step=mean_ham,
            p99_hamming_step=p99_ham,
            counter_nibbles=tuple(counters),
            ambiguous_counter_nibbles=tuple(ambiguous_counters),
            counter_status=counter_status,
            payload_regime_var_steps=int(st["var3_tot"] if len(raw_candidates) >= 2 else st["var2_tot"]),
            benign_uds_sids=tuple(sorted(st["uds_sids"])),
        )

    rates = sorted(float(c) for c in sec_counts.values())
    duration_s = max(0.0, (last_ts - first_ts) if (first_ts is not None and last_ts is not None) else 0.0)
    periodic_ids = {cid for cid, ip in id_profiles.items() if ip.is_periodic}
    res_prof = res_builder.build(periodic_ids=periodic_ids) if res_builder is not None else None
    core: dict[str, Any] = {
        "bus": bus,
        "total_frames": total_frames,
        "duration_s": round(duration_s, 6),
        "bus_rate_p50_fps": round(_quantile(rates, 0.50), 4),
        "bus_rate_p99_fps": round(_quantile(rates, 0.99), 4),
        "uds_ids": [f"0x{x:03X}" for x in sorted(uds_ids)],
        "id_profiles": {
            f"0x{cid:03X}": prof.to_dict() for cid, prof in sorted(id_profiles.items())
        },
    }
    if res_prof is not None:
        core["residual_profile"] = res_prof.to_dict()
    return BusProfile(
        bus=bus,
        total_frames=total_frames,
        duration_s=duration_s,
        bus_rate_p50_fps=_quantile(rates, 0.50),
        bus_rate_p99_fps=_quantile(rates, 0.99),
        id_profiles=id_profiles,
        uds_ids=tuple(sorted(uds_ids)),
        checksum_sha256=canonical_sha256(core),
        residual_profile=res_prof,
    )


class _BaseBusMonitor:
    """Shared structural anomaly helpers for C-CAN, P-CAN, and B-CAN monitors."""

    bus_name: str = ""
    detector_name: str = ""

    def __init__(self, profile: BusProfile | None = None) -> None:
        self.profile = profile
        # M7 WP1.5 RC-3: Bounded persistent cross-window UDS / ISO-TP session state
        self._uds_session_ts: dict[tuple[str, int], float] = {}
        self._last_isotp_ff_ts: dict[str, float] = {}
        self._last_uds_bus_ts: dict[str, float] = {}

    def reset_uds_state(self, bus: str | None = None) -> None:
        """Reset persistent UDS / ISO-TP session state (e.g., on capture gap or bus reset)."""
        if bus is None:
            self._uds_session_ts.clear()
            self._last_isotp_ff_ts.clear()
            self._last_uds_bus_ts.clear()
            return
        for k in [k for k in self._uds_session_ts if k[0] == bus]:
            del self._uds_session_ts[k]
        self._last_isotp_ff_ts.pop(bus, None)
        self._last_uds_bus_ts.pop(bus, None)

    @staticmethod
    def _byte_shannon_entropy(frames: list[CANFrame]) -> float:
        counts: dict[int, int] = {}
        total = 0
        for fr in frames:
            for b in fr.data:
                counts[b] = counts.get(b, 0) + 1
                total += 1
        if total == 0:
            return 0.0
        ent = 0.0
        for c in counts.values():
            p = c / total
            ent -= p * math.log2(p)
        return ent

    def _classify_unknown_ids(
        self, frames: list[CANFrame]
    ) -> tuple[list[str], list[str], int, list[str], int]:
        """M7 WP1.5 RC-2: Distinguish multi-ID / high-entropy fuzzing from benign event bursts.

        Returns `(fuzz_unknown_ids, benign_burst_ids, fuzz_unknown_cnt, bad_dlc_ids, bad_dlc_cnt)`.
        """
        unknown_by_id: dict[str, list[CANFrame]] = {}
        bad_dlc_ids: set[str] = set()
        bad_dlc_cnt = 0
        if self.profile is None:
            return [], [], 0, [], 0
        for fr in frames:
            if fr.can_id not in self.profile.id_profiles:
                unknown_by_id.setdefault(fr.can_id_hex, []).append(fr)
            else:
                prof = self.profile.id_profiles[fr.can_id]
                if fr.dlc not in prof.valid_dlcs:
                    bad_dlc_cnt += 1
                    bad_dlc_ids.add(fr.can_id_hex)

        if not unknown_by_id:
            return [], [], 0, sorted(bad_dlc_ids), bad_dlc_cnt

        # Multi-ID unknown spraying (>=2 distinct unknown IDs in 0.25s) -> always Fuzzing
        if len(unknown_by_id) >= 2:
            fuzz_ids = sorted(unknown_by_id.keys())
            fuzz_cnt = sum(len(v) for v in unknown_by_id.values())
            return fuzz_ids, [], fuzz_cnt, sorted(bad_dlc_ids), bad_dlc_cnt

        # Single unknown ID: inspect DLC validity, entropy, uniqueness, cadence, and burst size
        cid_hex, uframes = next(iter(unknown_by_id.items()))
        n = len(uframes)
        dlcs = {f.dlc for f in uframes}
        dlc_ok = len(dlcs) == 1 and all(1 <= d <= 8 for d in dlcs)
        uniq_payloads = len({f.data for f in uframes})
        uniq_ratio = uniq_payloads / float(n)
        ent = self._byte_shannon_entropy(uframes)
        dts = [
            uframes[i + 1].timestamp - uframes[i].timestamp
            for i in range(n - 1)
            if uframes[i + 1].timestamp >= uframes[i].timestamp
        ]
        min_dt = min(dts) if dts else 1.0

        is_fuzz_like = (
            (not dlc_ok)
            or n >= 10
            or (n >= 2 and min_dt < 0.008)
            or (n >= 3 and uniq_ratio >= 0.90 and ent >= 3.0)
            or (len(frames) <= 25 and n >= 2 and uniq_ratio == 1.0)
        )
        if is_fuzz_like:
            return [cid_hex], [], n, sorted(bad_dlc_ids), bad_dlc_cnt
        # Structured single-ID unseen event burst (e.g. session-specific 40ms 3-frame broadcast)
        return [], [cid_hex], 0, sorted(bad_dlc_ids), bad_dlc_cnt

    def _window_stats(self, frames: list[CANFrame]) -> tuple[float, float, float]:
        t0 = min(f.timestamp for f in frames)
        t1 = max(f.timestamp for f in frames)
        dur = max(0.05, t1 - t0)
        return t0, t1, len(frames) / dur

    def _scan_unknown_and_dlc(
        self, frames: list[CANFrame]
    ) -> tuple[list[str], list[str], int, int]:
        unknown_ids: set[str] = set()
        bad_dlc_ids: set[str] = set()
        unknown_cnt = 0
        bad_dlc_cnt = 0
        if self.profile is None:
            return [], [], 0, 0
        for fr in frames:
            if fr.can_id not in self.profile.id_profiles:
                unknown_cnt += 1
                unknown_ids.add(fr.can_id_hex)
            else:
                prof = self.profile.id_profiles[fr.can_id]
                if fr.dlc not in prof.valid_dlcs:
                    bad_dlc_cnt += 1
                    bad_dlc_ids.add(fr.can_id_hex)
        return sorted(unknown_ids), sorted(bad_dlc_ids), unknown_cnt, bad_dlc_cnt

    def _scan_periodic_and_payload(
        self,
        frames: list[CANFrame],
        *,
        short_dt_ratio: float = 0.35,
        hamming_margin_bits: int = 8,
    ) -> tuple[set[str], set[str], int, int, int]:
        """Return (fast_ids, jump_ids, fast_dt_hits, counter_jump_hits, hamming_jump_hits)."""
        fast_ids: set[str] = set()
        jump_ids: set[str] = set()
        fast_dt_hits = 0
        counter_jump_hits = 0
        hamming_jump_hits = 0
        if self.profile is None:
            return fast_ids, jump_ids, 0, 0, 0

        last_ts: dict[tuple[str, int], float] = {}
        last_data: dict[tuple[str, int], bytes] = {}
        for fr in frames:
            key = (fr.bus or self.bus_name, fr.can_id)
            prof = self.profile.id_profiles.get(fr.can_id)
            if prof is None:
                continue
            pts = last_ts.get(key)
            if pts is not None and prof.is_periodic and prof.dt_p50 > 1e-4:
                dt = fr.timestamp - pts
                thresh = max(0.0004, min(prof.dt_p05 * 0.45 if prof.dt_p05 > 0 else prof.dt_p50 * short_dt_ratio, prof.dt_p50 * short_dt_ratio))
                if 0.0 <= dt < thresh:
                    fast_dt_hits += 1
                    fast_ids.add(fr.can_id_hex)
            last_ts[key] = fr.timestamp

            pdata = last_data.get(key)
            if pdata is not None:
                # Counter nibble discontinuity check
                for bidx, mode, mod in prof.counter_nibbles:
                    if bidx < len(pdata) and bidx < len(fr.data):
                        pb, cb = pdata[bidx], fr.data[bidx]
                        if mode == "byte":
                            ok = ((pb + 1) & 0xFF) == cb
                        elif mode == "low":
                            ok = ((pb + 1) & 0x0F) == (cb & 0x0F)
                        else:
                            ok = (((pb >> 4) + 1) & 0x0F) == ((cb >> 4) & 0x0F)
                        if not ok:
                            counter_jump_hits += 1
                            jump_ids.add(fr.can_id_hex)

                # Payload Hamming spike check on periodic IDs with bounded transitions
                if prof.is_periodic and prof.p99_hamming_step >= 0.0:
                    hd = _hamming_distance_bytes(pdata, fr.data)
                    if hd > prof.p99_hamming_step + hamming_margin_bits:
                        hamming_jump_hits += 1
                        jump_ids.add(fr.can_id_hex)
            last_data[key] = fr.data

        return fast_ids, jump_ids, fast_dt_hits, counter_jump_hits, hamming_jump_hits

    def _scan_isotp_uds(
        self, frames: list[CANFrame]
    ) -> tuple[list[str], set[str]]:
        """Validate ISO-TP framing + persistent diagnostic session context across ALL buses.

        M7 WP1.5 RC-3: Maintains bounded cross-window session state (`15 s` TTL) and
        FirstFrame->FlowControl correlation (`0.5 s` TTL) with explicit capture-gap resets.
        """
        suspicious_cues: list[str] = []
        hit_ids: set[str] = set()
        sessionless_0x22: dict[tuple[str, int], int] = {}

        if not frames:
            return suspicious_cues, hit_ids

        # Capture-gap / timestamp-regression reset for persistent UDS state
        bus_for_win = frames[0].bus or self.bus_name
        win_t0 = frames[0].timestamp
        win_t1 = frames[-1].timestamp
        prev_bus_t = self._last_uds_bus_ts.get(bus_for_win)
        if prev_bus_t is not None and ((win_t0 - prev_bus_t) > 2.0 or win_t1 < prev_bus_t - 0.1):
            self.reset_uds_state(bus_for_win)
        self._last_uds_bus_ts[bus_for_win] = win_t1

        # Prune stale sessions (>15s) and keep table bounded
        if self._uds_session_ts:
            stale = [k for k, ts in self._uds_session_ts.items() if k[0] == bus_for_win and (win_t0 - ts) > 15.0]
            for k in stale:
                del self._uds_session_ts[k]
            if len(self._uds_session_ts) > 128:
                oldest = sorted(self._uds_session_ts.items(), key=lambda kv: kv[1])[: len(self._uds_session_ts) - 128]
                for k, _ in oldest:
                    del self._uds_session_ts[k]

        for fr in frames:
            if not _is_uds_can_id(fr.can_id) or len(fr.data) < 2:
                continue
            bus = fr.bus or self.bus_name
            key = (bus, fr.can_id)
            pci_type = (fr.data[0] >> 4) & 0x0F
            prof = self.profile.id_profiles.get(fr.can_id) if self.profile else None
            benign_sids = set(prof.benign_uds_sids) if prof else set()

            # Check FirstFrame (0x1_) vs FlowControl (0x3_) timing & pairing across windows
            if pci_type == 1:  # ISO-TP FirstFrame (typically ECU response like 0x7E8, 0x7DC, 0x722)
                self._last_isotp_ff_ts[bus] = fr.timestamp
                continue
            if pci_type == 3:  # ISO-TP FlowControl (`30 BS STmin`)
                ff_ts = self._last_isotp_ff_ts.get(bus)
                if ff_ts is None or (fr.timestamp - ff_ts) > 0.50:
                    suspicious_cues.append(f"{bus}:{fr.can_id_hex} orphaned ISO-TP FlowControl(0x30)")
                    hit_ids.add(fr.can_id_hex)
                elif (fr.timestamp - ff_ts) > 0.035:
                    dt_ms = (fr.timestamp - ff_ts) * 1000.0
                    suspicious_cues.append(
                        f"{bus}:{fr.can_id_hex} delayed ISO-TP FlowControl ({dt_ms:.1f}ms > 35ms)"
                    )
                    hit_ids.add(fr.can_id_hex)
                continue

            if pci_type != 0:
                continue
            sf_len = fr.data[0] & 0x0F
            if sf_len < 1 or sf_len > 7:
                continue
            sid = int(fr.data[1])

            # ECU positive/negative responses (0x40..0x7F): track 0x50 session confirmation & 0x62 responses
            if sid == 0x50:
                self._uds_session_ts[(bus, fr.can_id)] = fr.timestamp
                if 0x708 <= fr.can_id <= 0x7FF:
                    self._uds_session_ts[(bus, fr.can_id - 8)] = fr.timestamp
                continue
            if 0x50 <= sid <= 0x7F or sid == 0x60:
                continue

            # Tester functional keepalive / low-risk 0x20/0x3E on 0x7DF if benign
            if fr.can_id == 0x7DF and sid in (0x20, 0x3E) and (not self.profile or sid in benign_sids):
                continue

            # DiagnosticSessionControl (0x10)
            if sid == 0x10:
                self._uds_session_ts[key] = fr.timestamp
                subfn = int(fr.data[2]) if len(fr.data) >= 3 else 0x01
                if self.profile is not None and fr.can_id not in self.profile.id_profiles and subfn not in (0x01, 0x81):
                    suspicious_cues.append(f"{bus}:{fr.can_id_hex}:UDS(0x10 sub=0x{subfn:02X})")
                    hit_ids.add(fr.can_id_hex)
                continue

            # High-impact privileged SIDs (ECUReset, SecurityAccess, WriteDID, RoutineControl, RequestDownload)
            high_risk_sids = {0x11, 0x27, 0x28, 0x2E, 0x31, 0x34, 0x3D}
            if sid in high_risk_sids:
                is_unseen_id = self.profile is not None and fr.can_id not in self.profile.id_profiles
                if is_unseen_id or (sid not in benign_sids):
                    sname = SENSITIVE_UDS_SIDS.get(sid, f"0x{sid:02X}")
                    suspicious_cues.append(f"{bus}:{fr.can_id_hex}:{sname}(0x{sid:02X})")
                    hit_ids.add(fr.can_id_hex)
                continue

            # ReadDataByIdentifier (0x22): anomalous if repeated without active 0x10 session or unseen ID
            if sid == 0x22:
                is_unseen_id = self.profile is not None and fr.can_id not in self.profile.id_profiles
                sess_ts = self._uds_session_ts.get(key)
                if is_unseen_id:
                    suspicious_cues.append(f"{bus}:{fr.can_id_hex}:ReadDID_unseen_id(0x22)")
                    hit_ids.add(fr.can_id_hex)
                elif sess_ts is None or (fr.timestamp - sess_ts) > 15.0:
                    sessionless_0x22[key] = sessionless_0x22.get(key, 0) + 1
                    if sessionless_0x22[key] >= 2:
                        suspicious_cues.append(
                            f"{bus}:{fr.can_id_hex}:sessionless_ReadDID(0x22 x{sessionless_0x22[key]})"
                        )
                        hit_ids.add(fr.can_id_hex)
                else:
                    # Active session keeps session alive while legitimate 0x22 polling continues
                    self._uds_session_ts[key] = fr.timestamp

        return suspicious_cues, hit_ids

    def _scan_burst_injection(
        self, frames: list[CANFrame], *, fast_dt_s: float = 0.004, min_burst: int = 4
    ) -> tuple[set[str], int]:
        """Detect rapid-fire high-rate injection bursts on any ID (even aperiodic B-CAN)."""
        burst_ids: set[str] = set()
        total_fast = 0
        last_ts: dict[tuple[str, int], float] = {}
        consec: dict[tuple[str, int], int] = {}
        for fr in frames:
            key = (fr.bus or self.bus_name, fr.can_id)
            prof = self.profile.id_profiles.get(fr.can_id) if self.profile else None
            # Only apply fast_dt burst if this ID does not legitimately transmit <= 5ms in benign baseline
            if prof is not None and prof.dt_p05 > 0.0 and prof.dt_p05 < 0.008:
                continue
            pts = last_ts.get(key)
            if pts is not None and 0.0 <= (fr.timestamp - pts) <= fast_dt_s:
                consec[key] = consec.get(key, 0) + 1
                total_fast += 1
                if consec[key] >= min_burst:
                    burst_ids.add(fr.can_id_hex)
            else:
                consec[key] = 0
            last_ts[key] = fr.timestamp
        return burst_ids, total_fast


class CCANMonitor(_BaseBusMonitor):
    """WP3: C-CAN (Chassis/Control) high-speed periodic & counter integrity monitor."""

    bus_name = BUS_C_CAN
    detector_name = "c_can_protocol_monitor"

    def evaluate(self, frames: list[CANFrame]) -> BusMonitorFinding:
        if not frames:
            return BusMonitorFinding(BUS_C_CAN, self.detector_name, VERDICT_BENIGN, 0.0, (), (), 0.0, 0.0, 0)

        t0, t1, fps = self._window_stats(frames)
        unk_ids, benign_unk_ids, unk_cnt, bad_dlc_ids, dlc_cnt = self._classify_unknown_ids(frames)
        uds_cues, uds_ids = self._scan_isotp_uds(frames)
        burst_ids, _ = self._scan_burst_injection(frames)
        fast_ids, jump_ids, fast_hits, cnt_hits, ham_hits = self._scan_periodic_and_payload(
            frames, short_dt_ratio=0.35, hamming_margin_bits=8
        )

        # Bus-rate DoS check on C-CAN
        dos_fps_thresh = max(1800.0, (self.profile.bus_rate_p99_fps * 3.0) if (self.profile and self.profile.bus_rate_p99_fps > 0) else 2500.0)
        low_arb_ratio = sum(1 for f in frames if f.can_id <= 0x010) / len(frames)

        cues: list[str] = []
        affected: list[str] = []
        verdict = VERDICT_BENIGN
        score = 0.0

        min_fast = max(2, int(0.015 * len(frames)))
        min_cnt = max(2, int(0.010 * len(frames)))
        min_ham = max(3, int(0.015 * len(frames)))
        if (fps > dos_fps_thresh and len(frames) >= 100) or (low_arb_ratio >= 0.30 and len(frames) >= 40 and fps > 400.0):
            verdict = VERDICT_SUSPECTED_DOS
            score = max(score, 0.92)
            cues.append(f"C-CAN bus flood ({fps:.0f} fps, low-arb ratio {low_arb_ratio:.2f})")
            affected.extend(sorted({f.can_id_hex for f in frames if f.can_id <= 0x010})[:4])
        elif uds_cues:
            verdict = VERDICT_SUSPECTED_UDS_SPOOFING
            score = max(score, 0.90)
            cues.extend(uds_cues[:4])
            affected.extend(sorted(uds_ids)[:4])
        elif unk_cnt >= 2 or (unk_cnt >= 1 and len(frames) <= 25) or dlc_cnt >= 2:
            verdict = VERDICT_SUSPECTED_FUZZING
            score = max(score, 0.88 if unk_cnt >= 2 else 0.72)
            if unk_cnt:
                cues.append(f"C-CAN unknown arbitration IDs ({unk_cnt} frames: {unk_ids[:4]})")
                affected.extend(unk_ids[:4])
            if dlc_cnt:
                cues.append(f"C-CAN DLC mismatch ({dlc_cnt} frames: {bad_dlc_ids[:4]})")
                affected.extend(bad_dlc_ids[:4])
        elif cnt_hits >= min_cnt or fast_hits >= min_fast or ham_hits >= min_ham or burst_ids:
            verdict = VERDICT_SUSPECTED_SPOOFING
            score = max(score, min(0.95, 0.65 + 0.06 * min(5, cnt_hits + fast_hits + ham_hits + len(burst_ids))))
            if cnt_hits:
                cues.append(f"C-CAN rolling counter discontinuity ({cnt_hits} jumps)")
            if fast_hits:
                cues.append(f"C-CAN periodic cadence collision ({fast_hits} short-dt frames)")
            if ham_hits:
                cues.append(f"C-CAN payload Hamming spike ({ham_hits} jumps)")
            if burst_ids:
                cues.append(f"C-CAN rapid injection burst on {sorted(burst_ids)[:4]}")
            affected.extend(sorted(fast_ids | jump_ids | burst_ids)[:6])

        return BusMonitorFinding(
            bus=BUS_C_CAN,
            detector=self.detector_name,
            verdict=verdict,
            score=round(score, 4),
            cues=tuple(cues),
            can_ids=tuple(dict.fromkeys(affected)),
            timestamp_start=t0,
            timestamp_end=t1,
            frame_count=len(frames),
        )


class PCANMonitor(_BaseBusMonitor):
    """WP4: P-CAN (Powertrain) DoS burst, periodic collision & payload anomaly monitor."""

    bus_name = BUS_P_CAN
    detector_name = "p_can_timing_payload_monitor"

    def evaluate(self, frames: list[CANFrame]) -> BusMonitorFinding:
        if not frames:
            return BusMonitorFinding(BUS_P_CAN, self.detector_name, VERDICT_BENIGN, 0.0, (), (), 0.0, 0.0, 0)

        t0, t1, fps = self._window_stats(frames)
        unk_ids, benign_unk_ids, unk_cnt, bad_dlc_ids, dlc_cnt = self._classify_unknown_ids(frames)
        uds_cues, uds_ids = self._scan_isotp_uds(frames)
        burst_ids, _ = self._scan_burst_injection(frames)
        fast_ids, jump_ids, fast_hits, cnt_hits, ham_hits = self._scan_periodic_and_payload(
            frames, short_dt_ratio=0.35, hamming_margin_bits=8
        )

        dos_fps_thresh = max(1800.0, (self.profile.bus_rate_p99_fps * 3.0) if (self.profile and self.profile.bus_rate_p99_fps > 0) else 2500.0)
        low_arb_ratio = sum(1 for f in frames if f.can_id <= 0x010) / len(frames)

        cues: list[str] = []
        affected: list[str] = []
        verdict = VERDICT_BENIGN
        score = 0.0

        min_fast = max(2, int(0.015 * len(frames)))
        min_cnt = max(2, int(0.010 * len(frames)))
        min_ham = max(3, int(0.015 * len(frames)))
        if (fps > dos_fps_thresh and len(frames) >= 100) or (low_arb_ratio >= 0.25 and len(frames) >= 40 and fps > 350.0):
            verdict = VERDICT_SUSPECTED_DOS
            score = max(score, 0.94)
            cues.append(f"P-CAN DoS flood ({fps:.0f} fps, threshold {dos_fps_thresh:.0f}, low-arb {low_arb_ratio:.2f})")
            affected.extend(sorted({f.can_id_hex for f in frames if f.can_id <= 0x010})[:4])
        elif uds_cues:
            verdict = VERDICT_SUSPECTED_UDS_SPOOFING
            score = max(score, 0.90)
            cues.extend(uds_cues[:4])
            affected.extend(sorted(uds_ids)[:4])
        elif unk_cnt >= 2 or (unk_cnt >= 1 and len(frames) <= 25) or dlc_cnt >= 2:
            verdict = VERDICT_SUSPECTED_FUZZING
            score = max(score, 0.88 if unk_cnt >= 2 else 0.72)
            if unk_cnt:
                cues.append(f"P-CAN unknown CAN IDs ({unk_cnt} frames: {unk_ids[:4]})")
                affected.extend(unk_ids[:4])
            if dlc_cnt:
                cues.append(f"P-CAN DLC violation ({dlc_cnt} frames)")
                affected.extend(bad_dlc_ids[:4])
        elif fast_hits >= min_fast or cnt_hits >= min_cnt or ham_hits >= min_ham or burst_ids:
            verdict = VERDICT_SUSPECTED_SPOOFING
            score = max(score, min(0.95, 0.65 + 0.06 * min(5, fast_hits + cnt_hits + ham_hits + len(burst_ids))))
            if fast_hits:
                cues.append(f"P-CAN periodic inter-arrival collision ({fast_hits} short-dt frames)")
            if cnt_hits:
                cues.append(f"P-CAN counter discontinuity ({cnt_hits} jumps)")
            if ham_hits:
                cues.append(f"P-CAN payload Hamming spike ({ham_hits} jumps)")
            if burst_ids:
                cues.append(f"P-CAN rapid injection burst on {sorted(burst_ids)[:4]}")
            affected.extend(sorted(fast_ids | jump_ids | burst_ids)[:6])

        return BusMonitorFinding(
            bus=BUS_P_CAN,
            detector=self.detector_name,
            verdict=verdict,
            score=round(score, 4),
            cues=tuple(cues),
            can_ids=tuple(dict.fromkeys(affected)),
            timestamp_start=t0,
            timestamp_end=t1,
            frame_count=len(frames),
        )


class BCANMonitor(_BaseBusMonitor):
    """WP5: B-CAN (Body + Diagnostic Gateway) aperiodic-aware & UDS spoofing monitor."""

    bus_name = BUS_B_CAN
    detector_name = "b_can_aperiodic_uds_monitor"

    def evaluate(self, frames: list[CANFrame]) -> BusMonitorFinding:
        if not frames:
            return BusMonitorFinding(BUS_B_CAN, self.detector_name, VERDICT_BENIGN, 0.0, (), (), 0.0, 0.0, 0)

        t0, t1, fps = self._window_stats(frames)
        unk_ids, benign_unk_ids, unk_cnt, bad_dlc_ids, dlc_cnt = self._classify_unknown_ids(frames)
        uds_suspicious, uds_ids_hit = self._scan_isotp_uds(frames)
        burst_ids, burst_cnt = self._scan_burst_injection(frames, fast_dt_s=0.004, min_burst=4)

        # Burst flood check (tolerant of aperiodic event spikes; catches true bus flooding)
        burst_thresh = max(1200.0, (self.profile.bus_rate_p99_fps * 5.0) if (self.profile and self.profile.bus_rate_p99_fps > 0) else 1500.0)
        low_arb_ratio = sum(1 for f in frames if f.can_id <= 0x010) / len(frames)

        cues: list[str] = []
        affected: list[str] = []
        verdict = VERDICT_BENIGN
        score = 0.0

        if uds_suspicious:
            verdict = VERDICT_SUSPECTED_UDS_SPOOFING
            score = max(score, 0.90)
            cues.append(f"B-CAN ISO-TP/UDS anomaly ({len(uds_suspicious)} events: {uds_suspicious[:3]})")
            affected.extend(sorted(uds_ids_hit)[:4])
        elif (fps > burst_thresh and len(frames) >= 100) or (low_arb_ratio >= 0.30 and len(frames) >= 40 and fps > 350.0):
            verdict = VERDICT_SUSPECTED_DOS
            score = max(score, 0.90)
            cues.append(f"B-CAN rate flood ({fps:.0f} fps > {burst_thresh:.0f})")
            affected.extend(sorted({f.can_id_hex for f in frames if f.can_id <= 0x010})[:4])
        elif unk_cnt >= 2 or (unk_cnt >= 1 and len(frames) <= 25) or dlc_cnt >= 2:
            verdict = VERDICT_SUSPECTED_FUZZING
            score = max(score, 0.85 if unk_cnt >= 2 else 0.70)
            if unk_cnt:
                cues.append(f"B-CAN unknown non-UDS IDs ({unk_cnt} frames: {unk_ids[:4]})")
                affected.extend(unk_ids[:4])
            if dlc_cnt:
                cues.append(f"B-CAN invalid DLC ({dlc_cnt} frames)")
                affected.extend(bad_dlc_ids[:4])
        elif burst_ids:
            verdict = VERDICT_SUSPECTED_SPOOFING
            score = max(score, 0.82)
            cues.append(f"B-CAN rapid-fire injection burst ({burst_cnt} short-dt frames on {sorted(burst_ids)[:4]})")
            affected.extend(sorted(burst_ids)[:4])
        else:
            # Check only clearly periodic B-CAN signals + rolling counters (never penalize aperiodic body IDs!)
            fast_ids, jump_ids, fast_hits, cnt_hits, ham_hits = self._scan_periodic_and_payload(
                frames, short_dt_ratio=0.30, hamming_margin_bits=12
            )
            if cnt_hits >= 2 or (fast_hits >= 3 and ham_hits >= 2):
                verdict = VERDICT_SUSPECTED_SPOOFING
                score = max(score, 0.75)
                if cnt_hits:
                    cues.append(f"B-CAN counter discontinuity ({cnt_hits} jumps)")
                if fast_hits:
                    cues.append(f"B-CAN periodic collision ({fast_hits} hits)")
                affected.extend(sorted(fast_ids | jump_ids)[:6])

        return BusMonitorFinding(
            bus=BUS_B_CAN,
            detector=self.detector_name,
            verdict=verdict,
            score=round(score, 4),
            cues=tuple(cues),
            can_ids=tuple(dict.fromkeys(affected)),
            timestamp_start=t0,
            timestamp_end=t1,
            frame_count=len(frames),
        )
