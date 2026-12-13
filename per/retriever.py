"""Progressive Evidence Retrieval (PER) over VehicleGPT's tiered telemetry store.

Adapts screen-then-confirm active evidence acquisition to historical vehicle telemetry:
  Stage 1 (Event Index):      `events` + `detected_anomalies`
  Stage 2 (1-Minute Rollups): `rollups_1min` over query-relevant Q-SIG subgraph G_q
  Stage 3 (Raw High-Rate):    `samples` / `pre_event_frames` — retrieved ONLY when
                              required by the query or escalated by Dual-Axis Q-SIG
                              (low measurement trust OR genuine vehicle-state anomaly).

Supports all 5 experimental modes from Phase 2 Section 4:
  - `full_resolution`   : Always scan raw `samples` for all available signals
  - `coarse_only`       : Always stay at Stage 2 (`rollups_1min`) — never escalate
  - `fixed_escalation`  : Escalate using generic static threshold rules (ignores G_q)
  - `qsig_escalation`   : Escalate using Dual-Axis Q-SIG (T_i & A_i) over G_q
  - `per_qsig_cel`      : Full PER + Dual-Axis Q-SIG + deterministic summary + CEL digest

Pure Python stdlib (zero external dependencies).
"""
from __future__ import annotations

import hashlib
import json
import statistics
import time
from dataclasses import dataclass
from enum import Enum

from demo import catalogue as cat
from demo.store import Reader
from qsig.dual_axis import (
    HIGH_TRUST_FAULT,
    HIGH_TRUST_NORMAL,
    LOW_TRUST_INVESTIGATE,
    LOW_TRUST_SENSOR_FAULT,
    DualAxisReport,
    assess_dual_axis,
)
from qsig.graph import build_default_graph, extract_query_subgraph

PER_VERSION = "per-v1"
PER_MODES: tuple[str, ...] = (
    "full_resolution",
    "coarse_only",
    "fixed_escalation",
    "qsig_escalation",
    "per_qsig_cel",
)

# Estimated serialized bytes per SQLite row for comparable I/O accounting
_BYTES_EVENT_ROW = 96
_BYTES_ROLLUP_ROW = 64
_BYTES_RAW_ROW = 112


class EvidenceTier(str, Enum):
    STAGE1_EVENTS = "stage1_events"
    STAGE2_ROLLUPS = "stage2_rollups"
    STAGE3_RAW = "stage3_raw"


@dataclass(frozen=True)
class RetrievalCost:
    event_rows: int
    rollup_rows: int
    raw_rows: int
    total_rows: int
    estimated_bytes: int
    stages_executed: tuple[str, ...]
    escalated_to_raw: bool
    escalation_reason: str | None
    retrieval_ms: float

    def to_dict(self) -> dict:
        return {
            "event_rows": self.event_rows,
            "rollup_rows": self.rollup_rows,
            "raw_rows": self.raw_rows,
            "total_rows": self.total_rows,
            "estimated_bytes": self.estimated_bytes,
            "stages_executed": list(self.stages_executed),
            "escalated_to_raw": self.escalated_to_raw,
            "escalation_reason": self.escalation_reason,
            "retrieval_ms": round(self.retrieval_ms, 3),
        }


@dataclass(frozen=True)
class PERResult:
    mode: str
    query_tool: str
    vehicle_id: str
    target_signal: str
    window_start: int
    window_end: int
    computed_mean: float | None
    computed_min: float | None
    computed_max: float | None
    sample_count: int
    events_found: int
    dual_axis: DualAxisReport
    cost: RetrievalCost
    evidence_digest: str | None  # SHA-256 provenance digest when mode == per_qsig_cel

    def to_dict(self) -> dict:
        return {
            "version": PER_VERSION,
            "mode": self.mode,
            "query_tool": self.query_tool,
            "vehicle_id": self.vehicle_id,
            "target_signal": self.target_signal,
            "window_start": self.window_start,
            "window_end": self.window_end,
            "computed_mean": round(self.computed_mean, 4) if self.computed_mean is not None else None,
            "computed_min": round(self.computed_min, 4) if self.computed_min is not None else None,
            "computed_max": round(self.computed_max, 4) if self.computed_max is not None else None,
            "sample_count": self.sample_count,
            "events_found": self.events_found,
            "dual_axis": self.dual_axis.to_dict(),
            "cost": self.cost.to_dict(),
            "evidence_digest": self.evidence_digest,
        }


def _load_events(reader: Reader, source_ids: list[str], start_ts: int, end_ts: int) -> list[dict]:
    if not source_ids:
        return []
    ph = ",".join("?" for _ in source_ids)
    rows = reader.fetchall(
        f"SELECT ts, type, detail FROM events WHERE source_id IN ({ph}) AND ts >= ? AND ts <= ? ORDER BY ts",
        tuple([*source_ids, start_ts, end_ts]),
    )
    return [{"ts": int(r[0]), "type": r[1], "detail": r[2]} for r in rows]


def _load_rollups(
    reader: Reader,
    source_ids: list[str],
    signals: list[str],
    start_ts: int,
    end_ts: int,
) -> tuple[dict[str, list[tuple[int, float]]], dict[str, tuple[float, float, int, float]], int]:
    """Load 1-minute rollups; return (series_by_sig, (min, max, sum_n, weighted_mean)_by_sig, row_count)."""
    if not source_ids or not signals:
        return {s: [] for s in signals}, {}, 0
    ph_src = ",".join("?" for _ in source_ids)
    ph_sig = ",".join("?" for _ in signals)
    rows = reader.fetchall(
        f"SELECT signal_id, minute_ts, mean, n, min, max FROM rollups_1min "
        f"WHERE source_id IN ({ph_src}) AND signal_id IN ({ph_sig}) "
        f"AND minute_ts >= ? AND minute_ts <= ? ORDER BY signal_id, minute_ts",
        tuple([*source_ids, *signals, start_ts, end_ts]),
    )
    series: dict[str, list[tuple[int, float]]] = {s: [] for s in signals}
    agg_stats: dict[str, list[float]] = {}
    for sid, m_ts, mean_v, n_v, min_v, max_v in rows:
        series[sid].append((int(m_ts), float(mean_v)))
        st = agg_stats.get(sid)
        if st is None:
            agg_stats[sid] = [float(min_v), float(max_v), float(mean_v) * int(n_v), float(n_v)]
        else:
            st[0] = min(st[0], float(min_v))
            st[1] = max(st[1], float(max_v))
            st[2] += float(mean_v) * int(n_v)
            st[3] += float(n_v)
    summary = {
        sid: (st[0], st[1], int(st[3]), st[2] / st[3] if st[3] > 0 else 0.0)
        for sid, st in agg_stats.items()
    }
    return series, summary, len(rows)


def _load_raw_samples(
    reader: Reader,
    source_ids: list[str],
    signals: list[str],
    start_ts: int,
    end_ts: int,
) -> tuple[dict[str, list[tuple[int, float]]], int]:
    """Load raw rows from `samples` for validated catalogue signal columns."""
    valid_sigs = [s for s in signals if s in cat.SIGNAL_BY_ID]
    if not source_ids or not valid_sigs:
        return {s: [] for s in signals}, 0
    ph_src = ",".join("?" for _ in source_ids)
    cols_sql = ", ".join(valid_sigs)
    rows = reader.fetchall(
        f"SELECT ts, {cols_sql} FROM samples "
        f"WHERE source_id IN ({ph_src}) AND ts >= ? AND ts <= ? ORDER BY ts",
        tuple([*source_ids, start_ts, end_ts]),
    )
    series: dict[str, list[tuple[int, float]]] = {s: [] for s in valid_sigs}
    for r in rows:
        ts = int(r[0])
        for idx, sid in enumerate(valid_sigs, start=1):
            v = r[idx]
            if v is not None:
                series[sid].append((ts, float(v)))
    return series, len(rows)


def _summarize_series(pts: list[tuple[int, float]]) -> tuple[float | None, float | None, float | None, int]:
    if not pts:
        return None, None, None, 0
    vals = [v for _, v in pts]
    return statistics.fmean(vals), min(vals), max(vals), len(vals)


def retrieve_progressive_evidence(
    reader: Reader,
    vehicle_id: str,
    query_tool: str,
    target_signal: str,
    window_start: int,
    window_end: int,
    *,
    mode: str = "per_qsig_cel",
    series_override_stage2: dict[str, list[tuple[int, float]]] | None = None,
    series_override_stage3: dict[str, list[tuple[int, float]]] | None = None,
    baselines: dict[str, tuple[float, float]] | None = None,
) -> PERResult:
    """Execute tiered evidence retrieval according to `mode` and record exact I/O cost."""
    if mode not in PER_MODES:
        raise ValueError(f"unknown PER mode {mode!r}; expected one of {PER_MODES}")

    t0 = time.perf_counter()
    g = build_default_graph()
    db_vid = cat.VEHICLES[vehicle_id]["vehicle_id"] if vehicle_id in cat.VEHICLES else vehicle_id
    src_rows = reader.fetchall("SELECT id FROM sources WHERE vehicle_id = ?", (db_vid,))
    source_ids = [r[0] for r in src_rows]

    event_rows = 0
    rollup_rows = 0
    raw_rows = 0
    stages: list[str] = []
    escalated = False
    esc_reason: str | None = None

    sub = extract_query_subgraph(query_tool, [target_signal], available_signals=cat.SIGNAL_IDS)
    gq_signals = list(sub.all_signals)
    all_cat_signals = list(cat.SIGNAL_IDS)

    # Mode 1: full_resolution — always pull raw rows for ALL signals immediately
    if mode == "full_resolution":
        stages.append(EvidenceTier.STAGE3_RAW.value)
        if series_override_stage3 is not None:
            raw_series = series_override_stage3
            raw_rows = sum(len(v) for v in raw_series.values())
        else:
            raw_series, raw_rows = _load_raw_samples(reader, source_ids, all_cat_signals, window_start, window_end)
        events = _load_events(reader, source_ids, window_start, window_end)
        event_rows = len(events)
        da = assess_dual_axis(query_tool, [target_signal], raw_series, window_start, window_end, graph=g, baselines=baselines)
        mean_v, min_v, max_v, cnt = _summarize_series(raw_series.get(target_signal, []))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        cost = RetrievalCost(
            event_rows=event_rows,
            rollup_rows=0,
            raw_rows=raw_rows,
            total_rows=event_rows + raw_rows,
            estimated_bytes=event_rows * _BYTES_EVENT_ROW + raw_rows * _BYTES_RAW_ROW,
            stages_executed=tuple(stages),
            escalated_to_raw=True,
            escalation_reason="always_full_resolution",
            retrieval_ms=dt_ms,
        )
        return PERResult(
            mode=mode, query_tool=query_tool, vehicle_id=vehicle_id, target_signal=target_signal,
            window_start=window_start, window_end=window_end,
            computed_mean=mean_v, computed_min=min_v, computed_max=max_v, sample_count=cnt,
            events_found=len(events), dual_axis=da, cost=cost, evidence_digest=None,
        )

    # Stage 1: Lightweight event index
    stages.append(EvidenceTier.STAGE1_EVENTS.value)
    events = _load_events(reader, source_ids, window_start, window_end)
    event_rows = len(events)

    # Stage 2: 1-minute rollups for query-relevant subgraph G_q
    stages.append(EvidenceTier.STAGE2_ROLLUPS.value)
    if series_override_stage2 is not None:
        s2_series = {k: v for k, v in series_override_stage2.items() if k in gq_signals or k == target_signal}
        rollup_rows = sum(len(v) for v in s2_series.values())
        s2_summary = {}
    else:
        s2_series, s2_summary, rollup_rows = _load_rollups(reader, source_ids, gq_signals, window_start, window_end)

    da = assess_dual_axis(query_tool, [target_signal], s2_series, window_start, window_end, graph=g, baselines=baselines)

    # Decide Stage 3 escalation policy
    need_raw = False
    if mode == "coarse_only":
        need_raw = False
    elif mode == "fixed_escalation":
        # Generic static rule: escalate whenever any event exists OR window <= 6h OR signal range is wide
        if events:
            need_raw = True
            esc_reason = "fixed_rule:events_present_in_window"
        elif (window_end - window_start) <= 6 * 3600:
            need_raw = True
            esc_reason = "fixed_rule:short_window_le_6h"
    else:  # qsig_escalation or per_qsig_cel
        if query_tool == "pre_event_replay":
            need_raw = True
            esc_reason = "query_requires_1hz_replay"
        elif da.should_escalate_per:
            need_raw = True
            esc_reason = f"dual_axis:{da.quad_state.lower()}(T={da.measurement_trust:.2f},A={da.vehicle_abnormality:.2f})"

    active_series = s2_series
    use_s2_weighted = not need_raw and (target_signal in s2_summary)

    if need_raw:
        escalated = True
        stages.append(EvidenceTier.STAGE3_RAW.value)
        # Narrow raw window around events if events exist and window is multi-day (> 6h)
        raw_start, raw_end = window_start, window_end
        if events and (window_end - window_start) > 6 * 3600 and query_tool in ("signal_before_event", "pre_event_replay"):
            ev_ts = events[0]["ts"]
            raw_start = max(window_start, ev_ts - 1800)
            raw_end = min(window_end, ev_ts + 300)
        if series_override_stage3 is not None:
            active_series = series_override_stage3
            raw_rows = sum(len(v) for v in active_series.values())
        else:
            active_series, raw_rows = _load_raw_samples(reader, source_ids, gq_signals, raw_start, raw_end)
        da = assess_dual_axis(query_tool, [target_signal], active_series, raw_start, raw_end, graph=g, baselines=baselines)

    if use_s2_weighted:
        min_v, max_v, cnt, mean_v = s2_summary[target_signal]
    else:
        mean_v, min_v, max_v, cnt = _summarize_series(active_series.get(target_signal, []))

    dt_ms = (time.perf_counter() - t0) * 1000.0
    cost = RetrievalCost(
        event_rows=event_rows,
        rollup_rows=rollup_rows,
        raw_rows=raw_rows,
        total_rows=event_rows + rollup_rows + raw_rows,
        estimated_bytes=(
            event_rows * _BYTES_EVENT_ROW
            + rollup_rows * _BYTES_ROLLUP_ROW
            + raw_rows * _BYTES_RAW_ROW
        ),
        stages_executed=tuple(stages),
        escalated_to_raw=escalated,
        escalation_reason=esc_reason,
        retrieval_ms=dt_ms,
    )

    digest = None
    if mode == "per_qsig_cel":
        payload = json.dumps(
            {
                "mode": mode,
                "vehicle_id": vehicle_id,
                "query_tool": query_tool,
                "target_signal": target_signal,
                "window": [window_start, window_end],
                "mean": round(mean_v, 4) if mean_v is not None else None,
                "n": cnt,
                "quad_state": da.quad_state,
                "stages": list(stages),
            },
            sort_keys=True,
        ).encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]

    return PERResult(
        mode=mode,
        query_tool=query_tool,
        vehicle_id=vehicle_id,
        target_signal=target_signal,
        window_start=window_start,
        window_end=window_end,
        computed_mean=mean_v,
        computed_min=min_v,
        computed_max=max_v,
        sample_count=cnt,
        events_found=len(events),
        dual_axis=da,
        cost=cost,
        evidence_digest=digest,
    )
