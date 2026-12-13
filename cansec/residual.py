"""Timing-Preserving CAN Masquerade Residual Monitor (cansec-v1.4).

Pure Python stdlib (zero external dependencies), bounded RAM (< 5 MB), streaming O(1)/frame.

Strictly benign-only calibration (ZERO attack data, ZERO OEM DBC required):
  Layer 1 (Per-ID Benign Structural Invariant & Micro-Timing Fingerprint, O(1)/frame):
    - 1A: Exact intra-frame E2E structural invariants automatically discovered from
          multi-varying-byte periodic non-UDS frames (`xor_all`, `sum_all`,
          `byte_sum_others`, `pair_xor`, `pair_diff` holding on 100% of benign frames).
          Detects partial-payload field-override masquerades on the first frame even
          when arbitration timing is preserved verbatim.
    - 1B: Session-anchored static-bit envelope for strictly-constant periodic non-UDS
          status/warning frames. Arms only after initial live-session agreement (immune
          to cross-day/cross-season session offsets), detects abrupt multi-bit forbidden
          jumps (`>=3` flipped bits & circular byte jump `>=4`), latches throughout the
          masquerade, and clears cleanly upon return to the benign invariant state.
    - 1C: Per-ID micro-timing inter-arrival jitter baseline (`dt_jitter_std`) recorded
          in the benign fingerprint for diagnostic provenance.

  Layer 2 (Sparse Cross-ID Correlation-Cluster Residual + Adaptive CUSUM, amortized/window):
    - Discovers tightly coupled cross-ID byte channels (`cid_target != cid_peer`,
      `|r| >= 0.96`, bounded residual envelope) via a bounded snapshot reservoir during
      benign calibration (`< 2 MB` transient, `< 10 KB` runtime profile).
    - Online: session-anchored arming + adaptive Page-Hinkley / CUSUM over cross-ID
      prediction residuals detects checksum-preserving continuous-signal masquerades
      that contradict peer ECU physical state.

Epistemic honesty:
  Emits `VERDICT_SUSPECTED_MASQUERADE` with epistemic level `STATISTICAL_SUSPICION`
  (passive monitoring of legacy unsigned CAN NEVER claims cryptographic verification).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from .types import (
    VERDICT_BENIGN,
    VERDICT_SUSPECTED_MASQUERADE,
    BusMonitorFinding,
    CANFrame,
)


def _is_uds_can_id(can_id: int) -> bool:
    return (0x700 <= can_id <= 0x7FF) or (0x18DA0000 <= can_id <= 0x18DBFFFF)


def _xor_bytes(data: bytes) -> int:
    v = 0
    for b in data:
        v ^= b
    return v


def _circular_byte_dist(a: int, b: int) -> int:
    d = abs(a - b)
    return d if d <= 128 else 256 - d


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


@dataclass(frozen=True)
class IntraFrameInvariant:
    """Exact intra-frame E2E structural invariant learned strictly from benign frames."""

    kind: str  # "xor_all" | "sum_all" | "byte_sum_others" | "pair_xor" | "pair_diff"
    idx_a: int = -1
    idx_b: int = -1
    const: int = 0

    def check(self, data: bytes) -> bool:
        """Return True if frame satisfies invariant, False on structural violation."""
        k = self.kind
        if k == "xor_all":
            return _xor_bytes(data) == self.const
        if k == "sum_all":
            return (sum(data) & 0xFF) == self.const
        if k == "byte_sum_others":
            idx = self.idx_a
            s_tot = sum(data)
            return ((data[idx] - (s_tot - data[idx])) & 0xFF) == self.const
        if k == "pair_xor":
            return (data[self.idx_a] ^ data[self.idx_b]) == self.const
        if k == "pair_diff":
            return ((data[self.idx_a] - data[self.idx_b]) & 0xFF) == self.const
        return True

    def label(self) -> str:
        if self.kind == "xor_all":
            return f"xor_all==0x{self.const:02X}"
        if self.kind == "sum_all":
            return f"sum_all==0x{self.const:02X}"
        if self.kind == "byte_sum_others":
            return f"b[{self.idx_a}]==sum(others)+0x{self.const:02X}"
        if self.kind == "pair_xor":
            return f"b[{self.idx_a}]^b[{self.idx_b}]==0x{self.const:02X}"
        if self.kind == "pair_diff":
            return f"b[{self.idx_a}]-b[{self.idx_b}]==0x{self.const:02X}"
        return self.kind

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "idx_a": int(self.idx_a),
            "idx_b": int(self.idx_b),
            "const": int(self.const),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "IntraFrameInvariant":
        return cls(
            kind=str(d["kind"]),
            idx_a=int(d.get("idx_a", -1)),
            idx_b=int(d.get("idx_b", -1)),
            const=int(d.get("const", 0)),
        )


@dataclass(frozen=True)
class ResidualIdSpec:
    """Layer 1 per-ID benign structural invariant & micro-timing fingerprint."""

    can_id: int
    dlc: int
    frame_count: int
    invariants: tuple[IntraFrameInvariant, ...]
    static_mask: tuple[int, ...]
    static_val: tuple[int, ...]
    all_bytes_static: bool
    dt_jitter_std: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "can_id": f"0x{self.can_id:03X}",
            "dlc": int(self.dlc),
            "frame_count": int(self.frame_count),
            "invariants": [inv.to_dict() for inv in self.invariants],
            "static_mask": list(self.static_mask),
            "static_val": list(self.static_val),
            "all_bytes_static": bool(self.all_bytes_static),
            "dt_jitter_std": round(float(self.dt_jitter_std), 6),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ResidualIdSpec":
        cid_raw = d["can_id"]
        cid = int(cid_raw, 16) if isinstance(cid_raw, str) else int(cid_raw)
        return cls(
            can_id=cid,
            dlc=int(d["dlc"]),
            frame_count=int(d["frame_count"]),
            invariants=tuple(IntraFrameInvariant.from_dict(x) for x in d.get("invariants", [])),
            static_mask=tuple(int(x) for x in d.get("static_mask", [])),
            static_val=tuple(int(x) for x in d.get("static_val", [])),
            all_bytes_static=bool(d.get("all_bytes_static", False)),
            dt_jitter_std=float(d.get("dt_jitter_std", 0.0)),
        )


@dataclass(frozen=True)
class CrossIdEdge:
    """Layer 2 sparse cross-ID linear correlation-cluster predictor edge."""

    target_id: int
    target_byte: int
    peer_id: int
    peer_byte: int
    corr: float
    slope: float
    intercept: float
    res_std: float
    res_p999: float
    res_max: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_id": f"0x{self.target_id:03X}",
            "target_byte": int(self.target_byte),
            "peer_id": f"0x{self.peer_id:03X}",
            "peer_byte": int(self.peer_byte),
            "corr": round(float(self.corr), 5),
            "slope": round(float(self.slope), 6),
            "intercept": round(float(self.intercept), 6),
            "res_std": round(float(self.res_std), 4),
            "res_p999": round(float(self.res_p999), 4),
            "res_max": round(float(self.res_max), 4),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CrossIdEdge":
        tid = d["target_id"]
        pid = d["peer_id"]
        return cls(
            target_id=int(tid, 16) if isinstance(tid, str) else int(tid),
            target_byte=int(d["target_byte"]),
            peer_id=int(pid, 16) if isinstance(pid, str) else int(pid),
            peer_byte=int(d["peer_byte"]),
            corr=float(d["corr"]),
            slope=float(d["slope"]),
            intercept=float(d["intercept"]),
            res_std=float(d["res_std"]),
            res_p999=float(d["res_p999"]),
            res_max=float(d["res_max"]),
        )


@dataclass(frozen=True)
class ResidualBusProfile:
    """Benign-calibrated Layer 1 + Layer 2 residual masquerade profile for a single bus."""

    bus: str
    id_specs: dict[int, ResidualIdSpec]
    cross_id_edges: tuple[CrossIdEdge, ...]
    snapshots_used: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "bus": self.bus,
            "snapshots_used": int(self.snapshots_used),
            "id_specs": {
                f"0x{cid:03X}": spec.to_dict()
                for cid, spec in sorted(self.id_specs.items())
            },
            "cross_id_edges": [e.to_dict() for e in self.cross_id_edges],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ResidualBusProfile":
        specs: dict[int, ResidualIdSpec] = {}
        for k, v in d.get("id_specs", {}).items():
            cid = int(k, 16) if isinstance(k, str) else int(k)
            specs[cid] = ResidualIdSpec.from_dict(v)
        edges = tuple(CrossIdEdge.from_dict(e) for e in d.get("cross_id_edges", []))
        return cls(
            bus=str(d["bus"]),
            id_specs=specs,
            cross_id_edges=edges,
            snapshots_used=int(d.get("snapshots_used", 0)),
        )


class ResidualProfileBuilder:
    """Single-pass streaming builder for `ResidualBusProfile` (bounded RAM < 5 MB).

    Prunes falsified intra-frame invariant candidates immediately so per-frame
    calibration cost collapses to O(1) after the first ~50 frames per ID.
    """

    def __init__(
        self,
        bus: str,
        *,
        snapshot_interval_s: float = 0.5,
        max_snapshots: int = 4096,
        min_invariant_frames: int = 100,
        min_static_frames: int = 60,
        min_static_nonzero_duration_s: float = 600.0,
        min_snapshots_for_cross_id: int = 600,
        min_cross_corr: float = 0.96,
        max_cross_edges: int = 48,
    ) -> None:
        self.bus = bus
        self.snapshot_interval_s = float(snapshot_interval_s)
        self.max_snapshots = max(64, int(max_snapshots))
        self.min_invariant_frames = int(min_invariant_frames)
        self.min_static_frames = int(min_static_frames)
        self.min_static_nonzero_duration_s = float(min_static_nonzero_duration_s)
        self.min_snapshots_for_cross_id = max(20, int(min_snapshots_for_cross_id))
        self.min_cross_corr = float(min_cross_corr)
        self.max_cross_edges = int(max_cross_edges)

        self._acc: dict[int, dict[str, Any]] = {}
        self._latest: dict[int, bytes] = {}
        self._snapshots: list[dict[int, bytes]] = []
        self._snap_total: int = 0
        self._next_snap_ts: float | None = None
        self._first_ts: float | None = None
        self._last_ts: float | None = None

    def update(self, frame: CANFrame) -> None:
        cid = frame.can_id
        if _is_uds_can_id(cid):
            return
        data = frame.data
        dlen = len(data)
        ts = float(frame.timestamp)
        if self._first_ts is None or ts < self._first_ts:
            self._first_ts = ts
        if self._last_ts is None or ts > self._last_ts:
            self._last_ts = ts

        self._latest[cid] = data
        if self._next_snap_ts is None:
            self._next_snap_ts = ts + self.snapshot_interval_s
        elif ts >= self._next_snap_ts:
            snap = dict(self._latest)
            if len(self._snapshots) < self.max_snapshots:
                self._snapshots.append(snap)
            else:
                idx = self._snap_total % self.max_snapshots
                stride = self._snap_total // self.max_snapshots
                if stride <= 2 or (self._snap_total % (stride + 1) == 0):
                    self._snapshots[idx] = snap
            self._snap_total += 1
            # Advance tick cleanly across any capture jumps
            if ts - self._next_snap_ts > 5.0 * self.snapshot_interval_s:
                self._next_snap_ts = ts + self.snapshot_interval_s
            else:
                self._next_snap_ts += self.snapshot_interval_s

        st = self._acc.get(cid)
        if st is None:
            st = {
                "count": 1,
                "dlc": dlen,
                "single_dlc": True,
                "bit_or": list(data),
                "bit_and": list(data),
                "buniq": [{b} for b in data],
                "xor_val": _xor_bytes(data) if dlen >= 2 else None,
                "sum_val": (sum(data) & 0xFF) if dlen >= 2 else None,
                "bso_val": (
                    [(data[k] - (sum(data) - data[k])) & 0xFF for k in range(dlen)]
                    if dlen >= 2
                    else []
                ),
                "bso_alive": (dlen >= 2),
                "px_alive": (
                    [(j, k, data[j] ^ data[k]) for j in range(dlen) for k in range(j + 1, dlen)]
                    if dlen >= 2
                    else []
                ),
                "pd_alive": (
                    [
                        (j, k, (data[j] - data[k]) & 0xFF)
                        for j in range(dlen)
                        for k in range(j + 1, dlen)
                    ]
                    if dlen >= 2
                    else []
                ),
                "last_ts": ts,
                "dt_n": 0,
                "dt_mean": 0.0,
                "dt_m2": 0.0,
            }
            self._acc[cid] = st
            return

        st["count"] += 1
        dt = ts - st["last_ts"]
        if 0.0 <= dt <= 5.0:
            n = st["dt_n"] + 1
            delta = dt - st["dt_mean"]
            mean = st["dt_mean"] + delta / n
            st["dt_n"] = n
            st["dt_mean"] = mean
            st["dt_m2"] += delta * (dt - mean)
        st["last_ts"] = ts

        if not st["single_dlc"] or dlen != st["dlc"]:
            st["single_dlc"] = False
            st["xor_val"] = None
            st["sum_val"] = None
            st["bso_alive"] = False
            st["px_alive"] = []
            st["pd_alive"] = []
            return

        bo = st["bit_or"]
        ba = st["bit_and"]
        bu = st["buniq"]
        for i in range(dlen):
            b = data[i]
            bo[i] |= b
            ba[i] &= b
            if len(bu[i]) < 8:
                bu[i].add(b)

        if dlen >= 2:
            xv = st["xor_val"]
            if xv is not None and _xor_bytes(data) != xv:
                st["xor_val"] = None
            sv = st["sum_val"]
            bso_alive = st["bso_alive"]
            if sv is not None or bso_alive:
                s_tot = sum(data)
                if sv is not None and (s_tot & 0xFF) != sv:
                    st["sum_val"] = None
                if bso_alive:
                    bso = st["bso_val"]
                    any_left = False
                    for k in range(dlen):
                        bk = bso[k]
                        if bk is not None:
                            if ((data[k] - (s_tot - data[k])) & 0xFF) != bk:
                                bso[k] = None
                            else:
                                any_left = True
                    st["bso_alive"] = any_left
            px = st["px_alive"]
            if px:
                st["px_alive"] = [t for t in px if (data[t[0]] ^ data[t[1]]) == t[2]]
            pd = st["pd_alive"]
            if pd:
                st["pd_alive"] = [t for t in pd if ((data[t[0]] - data[t[1]]) & 0xFF) == t[2]]

    def build(self, periodic_ids: set[int] | None = None) -> ResidualBusProfile:
        cal_dur_s = (
            max(0.0, self._last_ts - self._first_ts)
            if (self._first_ts is not None and self._last_ts is not None)
            else 0.0
        )
        id_specs: dict[int, ResidualIdSpec] = {}
        for cid, st in sorted(self._acc.items()):
            if not st["single_dlc"]:
                continue
            dlen = st["dlc"]
            cnt = st["count"]
            if dlen <= 0 or cnt < min(self.min_invariant_frames, self.min_static_frames):
                continue
            is_per = (periodic_ids is None) or (cid in periodic_ids)
            if not is_per:
                continue

            bo = st["bit_or"]
            ba = st["bit_and"]
            sm = tuple((~(o ^ a)) & 0xFF for o, a in zip(bo, ba))
            sv = tuple(a & m for a, m in zip(ba, sm))
            is_all_zero_beacon = all(v == 0 for v in sv)
            all_static = (
                (cnt >= self.min_static_frames)
                and all(m == 0xFF for m in sm)
                and (is_all_zero_beacon or cal_dur_s >= self.min_static_nonzero_duration_s)
            )

            # Require canonical zero/inverted checksum constant (0x00 or 0xFF) so constant
            # configuration bytes folded into a 2-varying-byte algebraic relation cannot
            # produce spurious session-dependent invariants.
            invs: list[IntraFrameInvariant] = []
            if cnt >= self.min_invariant_frames and dlen >= 2:
                var_b = [i for i in range(dlen) if len(st["buniq"][i]) >= 4]
                if len(var_b) >= 2:
                    if st["xor_val"] in (0x00, 0xFF):
                        invs.append(IntraFrameInvariant("xor_all", -1, -1, int(st["xor_val"])))
                    if st["sum_val"] in (0x00, 0xFF):
                        invs.append(IntraFrameInvariant("sum_all", -1, -1, int(st["sum_val"])))
                    if st["bso_alive"]:
                        bso = st["bso_val"]
                        for k in var_b:
                            if bso[k] in (0x00, 0xFF):
                                invs.append(IntraFrameInvariant("byte_sum_others", k, -1, int(bso[k])))
                    var_set = set(var_b)
                    for j, k, c in st["px_alive"]:
                        if j in var_set and k in var_set and c in (0x00, 0xFF):
                            invs.append(IntraFrameInvariant("pair_xor", j, k, int(c)))
                    for j, k, c in st["pd_alive"]:
                        if j in var_set and k in var_set and c == 0x00:
                            invs.append(IntraFrameInvariant("pair_diff", j, k, int(c)))

            dt_std = math.sqrt(st["dt_m2"] / st["dt_n"]) if st["dt_n"] >= 2 else 0.0
            if invs or all_static:
                id_specs[cid] = ResidualIdSpec(
                    can_id=cid,
                    dlc=dlen,
                    frame_count=cnt,
                    invariants=tuple(invs),
                    static_mask=sm,
                    static_val=sv,
                    all_bytes_static=all_static,
                    dt_jitter_std=dt_std,
                )

        edges = self._fit_cross_id_edges(periodic_ids)
        snaps_used = len(self._snapshots)
        # Release transient snapshot reservoir immediately to keep RAM minimal
        self._snapshots.clear()
        return ResidualBusProfile(
            bus=self.bus,
            id_specs=id_specs,
            cross_id_edges=edges,
            snapshots_used=snaps_used,
        )

    def _fit_cross_id_edges(self, periodic_ids: set[int] | None) -> tuple[CrossIdEdge, ...]:
        snaps = self._snapshots
        n_t = len(snaps)
        if n_t < self.min_snapshots_for_cross_id:
            return ()

        # Build aligned varying byte-channel series across periodic non-UDS single-DLC IDs
        series: dict[tuple[int, int], list[float]] = {}
        means: dict[tuple[int, int], float] = {}
        stds: dict[tuple[int, int], float] = {}

        for cid, st in sorted(self._acc.items()):
            if not st["single_dlc"] or st["dlc"] <= 0:
                continue
            if periodic_ids is not None and cid not in periodic_ids:
                continue
            dlen = st["dlc"]
            # Check coverage across snapshots
            present = sum(1 for s in snaps if cid in s and len(s[cid]) == dlen)
            if present < int(0.90 * n_t):
                continue
            for bi in range(dlen):
                if len(st["buniq"][bi]) < 4:
                    continue
                vals: list[float] = []
                last_v: float | None = None
                ok = True
                for s in snaps:
                    d = s.get(cid)
                    if d is not None and len(d) == dlen:
                        last_v = float(d[bi])
                        vals.append(last_v)
                    elif last_v is not None:
                        vals.append(last_v)
                    else:
                        ok = False
                        break
                if not ok or len(vals) != n_t:
                    continue
                mu = sum(vals) / n_t
                var = sum((v - mu) ** 2 for v in vals) / n_t
                std = math.sqrt(var)
                if std >= 4.0:
                    k = (cid, bi)
                    series[k] = vals
                    means[k] = mu
                    stds[k] = std

        skeys = sorted(series.keys())
        if len(skeys) < 2:
            return ()

        # Pre-center vectors for fast inner product
        centered = {k: [v - means[k] for v in series[k]] for k in skeys}
        candidates: list[CrossIdEdge] = []

        for k1 in skeys:
            c1 = centered[k1]
            v1 = series[k1]
            m1 = means[k1]
            s1 = stds[k1]
            per_target: list[CrossIdEdge] = []
            for k2 in skeys:
                if k1[0] == k2[0]:
                    continue
                c2 = centered[k2]
                s2 = stds[k2]
                cov = sum(a * b for a, b in zip(c1, c2)) / n_t
                r = cov / (s1 * s2)
                if abs(r) < self.min_cross_corr:
                    continue
                slope = cov / (s2 * s2)
                intercept = m1 - slope * means[k2]
                v2 = series[k2]
                errs = [abs(a - (slope * b + intercept)) for a, b in zip(v1, v2)]
                res_std = math.sqrt(sum(e * e for e in errs) / n_t)
                errs.sort()
                res_p999 = _quantile(errs, 0.999)
                res_max = errs[-1]
                if res_p999 <= 12.0 and res_max <= 25.0:
                    per_target.append(
                        CrossIdEdge(
                            target_id=k1[0],
                            target_byte=k1[1],
                            peer_id=k2[0],
                            peer_byte=k2[1],
                            corr=r,
                            slope=slope,
                            intercept=intercept,
                            res_std=res_std,
                            res_p999=res_p999,
                            res_max=res_max,
                        )
                    )
            per_target.sort(key=lambda e: (-abs(e.corr), e.res_max))
            candidates.extend(per_target[:2])

        candidates.sort(key=lambda e: (-abs(e.corr), e.res_max, e.target_id, e.target_byte))
        return tuple(candidates[: self.max_cross_edges])


def fit_residual_profile(
    bus: str,
    frames: Iterable[CANFrame],
    *,
    periodic_ids: set[int] | None = None,
    snapshot_interval_s: float = 0.5,
    max_snapshots: int = 4096,
    min_invariant_frames: int = 100,
    min_static_frames: int = 60,
    min_static_nonzero_duration_s: float = 600.0,
    min_snapshots_for_cross_id: int = 600,
    min_cross_corr: float = 0.96,
    max_cross_edges: int = 48,
) -> ResidualBusProfile:
    """Fit a `ResidualBusProfile` strictly from benign CAN frames."""
    builder = ResidualProfileBuilder(
        bus,
        snapshot_interval_s=snapshot_interval_s,
        max_snapshots=max_snapshots,
        min_invariant_frames=min_invariant_frames,
        min_static_frames=min_static_frames,
        min_static_nonzero_duration_s=min_static_nonzero_duration_s,
        min_snapshots_for_cross_id=min_snapshots_for_cross_id,
        min_cross_corr=min_cross_corr,
        max_cross_edges=max_cross_edges,
    )
    for fr in frames:
        builder.update(fr)
    return builder.build(periodic_ids=periodic_ids)


class ResidualMasqueradeMonitor:
    """Stateful Layer 1 (per-ID invariants + static envelope) + Layer 2 (cross-ID CUSUM) monitor."""

    detector_name = "residual_masquerade_monitor"

    # Layer 1B state-machine codes
    _ST_WARMUP = 0
    _ST_ARMED = 1
    _ST_DISARMED = 2
    _ST_LATCHED = 3

    def __init__(
        self,
        residual_profiles: dict[str, ResidualBusProfile] | None = None,
        *,
        min_establish_frames: int = 5,
        min_static_bit_flips: int = 3,
        min_static_byte_jump: int = 4,
        min_edge_warmup_windows: int = 5,
        cusum_drift: float = 0.5,
        cusum_threshold: float = 6.0,
        cusum_cap: float = 25.0,
        peer_freshness_s: float = 1.0,
        capture_gap_reset_s: float = 2.0,
    ) -> None:
        self.profiles: dict[str, ResidualBusProfile] = residual_profiles or {}
        self.min_establish_frames = max(1, int(min_establish_frames))
        self.min_static_bit_flips = max(1, int(min_static_bit_flips))
        self.min_static_byte_jump = max(1, int(min_static_byte_jump))
        self.min_edge_warmup_windows = max(1, int(min_edge_warmup_windows))
        self.cusum_drift = float(cusum_drift)
        self.cusum_threshold = float(cusum_threshold)
        self.cusum_cap = float(cusum_cap)
        self.peer_freshness_s = float(peer_freshness_s)
        self.capture_gap_reset_s = float(capture_gap_reset_s)

        # Precompile fast lookup tables per bus for O(1)/frame execution
        self._l1a: dict[str, dict[int, tuple[int, tuple[IntraFrameInvariant, ...]]]] = {}
        self._l1b: dict[str, dict[int, tuple[int, int, bytes]]] = {}
        self._edge_ids: dict[str, set[int]] = {}
        for bus, rprof in self.profiles.items():
            l1a_bus: dict[int, tuple[int, tuple[IntraFrameInvariant, ...]]] = {}
            l1b_bus: dict[int, tuple[int, int, bytes]] = {}
            for cid, spec in rprof.id_specs.items():
                if spec.invariants:
                    l1a_bus[cid] = (spec.dlc, spec.invariants)
                if spec.all_bytes_static and len(spec.static_val) == spec.dlc:
                    sv_bytes = bytes(spec.static_val)
                    l1b_bus[cid] = (spec.dlc, int.from_bytes(sv_bytes, "big"), sv_bytes)
            self._l1a[bus] = l1a_bus
            self._l1b[bus] = l1b_bus
            eids: set[int] = set()
            for e in rprof.cross_id_edges:
                eids.add(e.target_id)
                eids.add(e.peer_id)
            self._edge_ids[bus] = eids

        # Persistent session state keyed strictly by bus
        self._last_bus_ts: dict[str, float] = {}
        self._l1b_state: dict[tuple[str, int], int] = {}
        self._l1b_ok: dict[tuple[str, int], int] = {}
        self._latest_edge_frame: dict[tuple[str, int], tuple[float, bytes]] = {}
        self._edge_state: dict[tuple[str, int], int] = {}  # (bus, edge_idx) -> 0/1/2
        self._edge_ok: dict[tuple[str, int], int] = {}
        self._edge_cusum: dict[tuple[str, int], float] = {}

    def reset_bus(self, bus: str) -> None:
        """Reset live session state for a bus after capture gap or timestamp regression."""
        self._last_bus_ts.pop(bus, None)
        for tbl in (
            self._l1b_state,
            self._l1b_ok,
            self._latest_edge_frame,
            self._edge_state,
            self._edge_ok,
            self._edge_cusum,
        ):
            for k in [k for k in tbl if k[0] == bus]:
                del tbl[k]

    def evaluate_bus(self, bus: str, frames: Iterable[CANFrame]) -> BusMonitorFinding:
        frame_list = frames if isinstance(frames, list) else list(frames)
        rprof = self.profiles.get(bus)
        if not frame_list or rprof is None:
            return BusMonitorFinding(bus, self.detector_name, VERDICT_BENIGN, 0.0, (), (), 0.0, 0.0, len(frame_list))

        l1a_bus = self._l1a.get(bus)
        l1b_bus = self._l1b.get(bus)
        edges = rprof.cross_id_edges
        if not l1a_bus and not l1b_bus and not edges:
            return BusMonitorFinding(bus, self.detector_name, VERDICT_BENIGN, 0.0, (), (), 0.0, 0.0, len(frame_list))

        t0 = frame_list[0].timestamp
        t1 = frame_list[-1].timestamp
        if t1 < t0:
            t0 = min(f.timestamp for f in frame_list)
            t1 = max(f.timestamp for f in frame_list)

        prev_bus_t = self._last_bus_ts.get(bus)
        if prev_bus_t is not None and ((t0 - prev_bus_t) > self.capture_gap_reset_s or t1 < prev_bus_t - 0.1):
            self.reset_bus(bus)
        self._last_bus_ts[bus] = t1

        edge_ids = self._edge_ids.get(bus, set())

        l1a_hits: dict[int, tuple[int, str]] = {}  # cid -> (count, first_inv_label)
        l1b_hits: dict[int, tuple[int, int]] = {}  # cid -> (count, max_flipped_bits)
        seen_edge_ids_in_win: set[int] = set()

        l1b_state = self._l1b_state
        l1b_ok = self._l1b_ok
        min_est = self.min_establish_frames
        min_flips = self.min_static_bit_flips
        min_jump = self.min_static_byte_jump
        latest_edge = self._latest_edge_frame

        for fr in frame_list:
            cid = fr.can_id
            data = fr.data
            dlen = len(data)

            if edge_ids and cid in edge_ids:
                latest_edge[(bus, cid)] = (fr.timestamp, data)
                seen_edge_ids_in_win.add(cid)

            # Layer 1A: Exact intra-frame E2E invariant check (O(1)/frame)
            if l1a_bus:
                entry = l1a_bus.get(cid)
                if entry is not None and dlen == entry[0]:
                    for inv in entry[1]:
                        if not inv.check(data):
                            prev_h = l1a_hits.get(cid)
                            if prev_h is None:
                                l1a_hits[cid] = (1, inv.label())
                            else:
                                l1a_hits[cid] = (prev_h[0] + 1, prev_h[1])
                            break

            # Layer 1B: Session-anchored strictly-static envelope (O(1) 64-bit packed fast path)
            if l1b_bus:
                s_entry = l1b_bus.get(cid)
                if s_entry is not None and dlen == s_entry[0]:
                    key = (bus, cid)
                    st = l1b_state.get(key, 0)
                    if st != 2:  # Not permanently disarmed for this session
                        const_val64 = s_entry[1]
                        val64 = int.from_bytes(data, "big")
                        if st == 0:
                            if val64 == const_val64:
                                c = l1b_ok.get(key, 0) + 1
                                l1b_ok[key] = c
                                if c >= min_est:
                                    l1b_state[key] = 1
                            else:
                                l1b_state[key] = 2
                        elif st == 1:
                            if val64 != const_val64:
                                xor64 = val64 ^ const_val64
                                n_flips = xor64.bit_count()
                                sv_bytes = s_entry[2]
                                max_jump = max(
                                    _circular_byte_dist(data[i], sv_bytes[i]) for i in range(dlen)
                                )
                                if n_flips >= min_flips and max_jump >= min_jump:
                                    l1b_state[key] = 3
                                    prev_b = l1b_hits.get(cid)
                                    l1b_hits[cid] = (
                                        (prev_b[0] + 1) if prev_b else 1,
                                        max(n_flips, prev_b[1] if prev_b else 0),
                                    )
                                else:
                                    l1b_state[key] = 2
                        elif st == 3:
                            if val64 == const_val64:
                                l1b_state[key] = 1
                            else:
                                n_flips = (val64 ^ const_val64).bit_count()
                                prev_b = l1b_hits.get(cid)
                                l1b_hits[cid] = (
                                    (prev_b[0] + 1) if prev_b else 1,
                                    max(n_flips, prev_b[1] if prev_b else 0),
                                )

        # Layer 2: Sparse Cross-ID Correlation-Cluster Residual + Adaptive CUSUM (amortized/window)
        l2_hits: list[tuple[int, int, float, float, CrossIdEdge]] = []
        if edges:
            e_state = self._edge_state
            e_ok = self._edge_ok
            e_cusum = self._edge_cusum
            fresh_lim = self.peer_freshness_s
            warm_n = self.min_edge_warmup_windows
            drift = self.cusum_drift
            thresh = self.cusum_threshold
            cap = self.cusum_cap

            for e_idx, edge in enumerate(edges):
                ekey = (bus, e_idx)
                st = e_state.get(ekey, 0)
                if st == 2:
                    continue
                # Both ECUs must be live in this window (prevents ECU suspension from mimicking masquerade)
                if edge.target_id not in seen_edge_ids_in_win or edge.peer_id not in seen_edge_ids_in_win:
                    if ekey in e_cusum and e_cusum[ekey] > 0.0:
                        e_cusum[ekey] = max(0.0, e_cusum[ekey] * 0.5 - 1.0)
                    continue
                t_rec = latest_edge.get((bus, edge.target_id))
                p_rec = latest_edge.get((bus, edge.peer_id))
                if t_rec is None or p_rec is None:
                    continue
                if abs(t_rec[0] - p_rec[0]) > 0.25 or (t1 - t_rec[0]) > fresh_lim or (t1 - p_rec[0]) > fresh_lim:
                    continue
                td, pd = t_rec[1], p_rec[1]
                if edge.target_byte >= len(td) or edge.peer_byte >= len(pd):
                    continue

                y = float(td[edge.target_byte])
                x = float(pd[edge.peer_byte])
                err = abs(y - (edge.slope * x + edge.intercept))
                allow = max(2.0 * edge.res_max, 2.5 * edge.res_p999, 20.0)

                if st == 0:
                    if err <= allow:
                        c = e_ok.get(ekey, 0) + 1
                        e_ok[ekey] = c
                        if c >= warm_n:
                            e_state[ekey] = 1
                    else:
                        e_state[ekey] = 2
                    continue

                # st == 1 (ARMED): Adaptive CUSUM over excess residual
                cur = e_cusum.get(ekey, 0.0)
                if err > allow:
                    z = (err - allow) / max(edge.res_std, 2.0)
                    cur = min(cap, max(0.0, cur + max(0.0, z - drift)))
                    e_cusum[ekey] = cur
                    if cur >= thresh:
                        l2_hits.append((edge.target_id, edge.peer_id, err, cur, edge))
                else:
                    e_cusum[ekey] = max(0.0, cur * 0.5 - 1.0)

        if not l1a_hits and not l1b_hits and not l2_hits:
            return BusMonitorFinding(bus, self.detector_name, VERDICT_BENIGN, 0.0, (), (), t0, t1, len(frame_list))

        cues: list[str] = []
        affected: list[str] = []
        score = 0.0

        for cid, (cnt, lbl) in sorted(l1a_hits.items())[:4]:
            id_hex = f"0x{cid:03X}"
            affected.append(id_hex)
            cues.append(f"{bus}:{id_hex} intra-frame E2E invariant break ({lbl}, {cnt} frame(s))")
            score = max(score, min(0.95, 0.88 + 0.01 * min(7, cnt)))

        for cid, (cnt, n_flips) in sorted(l1b_hits.items())[:4]:
            id_hex = f"0x{cid:03X}"
            if id_hex not in affected:
                affected.append(id_hex)
            cues.append(
                f"{bus}:{id_hex} static-bit masquerade jump ({n_flips} forbidden bits latched, {cnt} frame(s))"
            )
            score = max(score, min(0.92, 0.84 + 0.02 * min(4, n_flips - 2)))

        for tid, pid, err, cur, edge in sorted(l2_hits, key=lambda item: -item[3])[:3]:
            id_hex = f"0x{tid:03X}"
            if id_hex not in affected:
                affected.append(id_hex)
            cues.append(
                f"{bus}:{id_hex}.b[{edge.target_byte}] cross-ID cluster residual vs 0x{pid:03X}.b[{edge.peer_byte}] "
                f"(r={edge.corr:+.3f}, err={err:.1f}, cusum={cur:.1f})"
            )
            score = max(score, min(0.90, 0.74 + 0.015 * min(10.0, cur)))

        return BusMonitorFinding(
            bus=bus,
            detector=self.detector_name,
            verdict=VERDICT_SUSPECTED_MASQUERADE,
            score=round(score, 4),
            cues=tuple(cues[:6]),
            can_ids=tuple(affected[:6]),
            timestamp_start=t0,
            timestamp_end=t1,
            frame_count=len(frame_list),
        )
