"""Operational Incident Lifecycle & SQLite Persistence Engine (M7 WP4).

Transforms individual `CyberPhysicalIncident` investigations into persistent,
deduplicated, auditable vehicle incidents with deterministic severity, lifecycle
state transitions, full timeline continuity, and atomic SQLite persistence.

Non-negotiable guarantees:
  - Pure Python stdlib (`sqlite3`, `json`, `dataclasses`, `pathlib`).
  - Zero modifications to frozen `cansec/`, `cel/`, or `gold/`.
  - Integrity verification BEFORE ingestion: records failing the unkeyed SHA-256 check are
    rejected. This is corruption detection, not authentication.
  - Strict idempotency on replay (`UNIQUE(provenance_sha256)` — zero duplicates).
  - Never discards contradictory evidence; never converts `INDETERMINATE` to `NORMAL`.
  - Severity & `CONFIRMED` state are 100% deterministic (never LLM-assigned).
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .schema import (
    CYBER_CRYPTO_FAILED,
    INCIDENT_CONCURRENT,
    INCIDENT_CYBER_ONLY,
    INCIDENT_INDETERMINATE,
    INCIDENT_NORMAL,
    INCIDENT_PHYSICAL_ONLY,
    CyberPhysicalIncident,
    canonical_sha256,
    verify_incident_provenance,
)

LIFECYCLE_VERSION = "opinc-v1.1"  # v1.1: state hash covers lifecycle fields; partial unique index
_BUSY_TIMEOUT_MS = 5000
_INGEST_MAX_ATTEMPTS = 3
_ACTIVE_STATE_SQL = "('OPEN', 'INVESTIGATING', 'CONFIRMED', 'REOPENED')"

# Operational lifecycle states
STATE_OPEN = "OPEN"
STATE_INVESTIGATING = "INVESTIGATING"
STATE_CONFIRMED = "CONFIRMED"
STATE_RESOLVED = "RESOLVED"
STATE_REOPENED = "REOPENED"

ACTIVE_STATES = (STATE_OPEN, STATE_INVESTIGATING, STATE_CONFIRMED, STATE_REOPENED)

# Deterministic severity levels
SEVERITY_CRITICAL = "CRITICAL"
SEVERITY_HIGH = "HIGH"
SEVERITY_MEDIUM = "MEDIUM"
SEVERITY_LOW = "LOW"
SEVERITY_INFO = "INFO"

_SEVERITY_RANK = {
    SEVERITY_INFO: 0,
    SEVERITY_LOW: 1,
    SEVERITY_MEDIUM: 2,
    SEVERITY_HIGH: 3,
    SEVERITY_CRITICAL: 4,
}


@dataclass(frozen=True)
class TimelineEntry:
    entry_id: int
    op_incident_id: str
    event_ts: float
    event_type: str  # DETECTED | EVIDENCE_ADDED | STATE_TRANSITION | RESOLVED | REOPENED
    from_state: str | None
    to_state: str
    cpi_incident_id: str
    cel_claim_id: str
    provenance_sha256: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "op_incident_id": self.op_incident_id,
            "event_ts": round(float(self.event_ts), 3),
            "event_type": self.event_type,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "cpi_incident_id": self.cpi_incident_id,
            "cel_claim_id": self.cel_claim_id,
            "provenance_sha256": self.provenance_sha256,
            "summary": self.summary,
        }


@dataclass(frozen=True)
class OperationalIncident:
    op_incident_id: str
    vehicle_id: str
    target_signal: str
    correlation_key: str
    state: str
    severity: str
    incident_class: str
    first_seen_ts: float
    last_seen_ts: float
    resolved_ts: float | None
    observation_count: int
    clean_recovery_streak: int
    reopen_count: int
    compromised_channels: tuple[str, ...]
    trustworthy_channels: tuple[str, ...]
    cpi_incident_ids: tuple[str, ...]
    cel_claim_ids: tuple[str, ...]
    cansec_digests: tuple[str, ...]
    evidence_summary: tuple[str, ...]
    contradictory_evidence_count: int
    top_hypothesis: str
    next_best_action: str
    latest_axes: dict[str, Any]
    state_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_incident_id": self.op_incident_id,
            "vehicle_id": self.vehicle_id,
            "target_signal": self.target_signal,
            "correlation_key": self.correlation_key,
            "state": self.state,
            "severity": self.severity,
            "incident_class": self.incident_class,
            "first_seen_ts": round(float(self.first_seen_ts), 3),
            "last_seen_ts": round(float(self.last_seen_ts), 3),
            "resolved_ts": round(float(self.resolved_ts), 3) if self.resolved_ts is not None else None,
            "observation_count": self.observation_count,
            "clean_recovery_streak": self.clean_recovery_streak,
            "reopen_count": self.reopen_count,
            "compromised_channels": list(self.compromised_channels),
            "trustworthy_channels": list(self.trustworthy_channels),
            "cpi_incident_ids": list(self.cpi_incident_ids),
            "cel_claim_ids": list(self.cel_claim_ids),
            "cansec_digests": list(self.cansec_digests),
            "evidence_summary": list(self.evidence_summary),
            "contradictory_evidence_count": self.contradictory_evidence_count,
            "top_hypothesis": self.top_hypothesis,
            "next_best_action": self.next_best_action,
            "latest_axes": dict(self.latest_axes),
            "state_sha256": self.state_sha256,
        }


@dataclass(frozen=True)
class IngestionResult:
    accepted: bool
    duplicate: bool
    reason: str
    op_incident_id: str | None
    previous_state: str | None
    current_state: str | None
    severity: str | None


def compute_deterministic_severity(
    incident_class: str,
    axes_dict: dict[str, Any],
    observation_count: int,
) -> str:
    """Derive deterministic operational severity strictly from verified evidence axes."""
    cyber_st = str(axes_dict.get("cyber_integrity_status", ""))
    indep_abn = float(axes_dict.get("independent_physical_abnormality", 0.0))
    if incident_class == INCIDENT_CONCURRENT:
        return SEVERITY_CRITICAL
    if incident_class == INCIDENT_PHYSICAL_ONLY:
        return SEVERITY_HIGH if (indep_abn >= 0.65 or observation_count >= 2) else SEVERITY_MEDIUM
    if incident_class == INCIDENT_CYBER_ONLY:
        if cyber_st == CYBER_CRYPTO_FAILED or observation_count >= 2:
            return SEVERITY_HIGH
        return SEVERITY_MEDIUM
    if incident_class == INCIDENT_INDETERMINATE:
        return SEVERITY_MEDIUM if cyber_st in ("SUSPECTED_COMPROMISE", CYBER_CRYPTO_FAILED) else SEVERITY_LOW
    return SEVERITY_INFO


def _extract_event_ts(d: dict[str, Any], override_ts: float | None) -> float:
    if override_ts is not None:
        return float(override_ts)
    nodes = d.get("evidence_graph", {}).get("nodes", [])
    ts_vals = [float(n["timestamp_end"]) for n in nodes if float(n.get("timestamp_end", 0.0)) > 0.0]
    if ts_vals:
        return max(ts_vals)
    return 0.0


def _extract_cansec_digests(d: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for n in d.get("evidence_graph", {}).get("nodes", []):
        if n.get("domain") == "CANSEC" and n.get("provenance_sha256"):
            out.append(str(n["provenance_sha256"]))
    return out


def _count_contradictory_edges(d: dict[str, Any]) -> int:
    edges = d.get("evidence_graph", {}).get("edges", [])
    return sum(1 for e in edges if e.get("relation") == "CONTRADICTS")


def _merge_incident_class(prev_cls: str, new_cls: str) -> str:
    """Promote combined evidence cleanly without losing prior cyber or physical facts."""
    if new_cls == INCIDENT_NORMAL:
        return prev_cls
    if prev_cls == INCIDENT_CONCURRENT or new_cls == INCIDENT_CONCURRENT:
        return INCIDENT_CONCURRENT
    if {prev_cls, new_cls} == {INCIDENT_CYBER_ONLY, INCIDENT_PHYSICAL_ONLY}:
        return INCIDENT_CONCURRENT
    if prev_cls == INCIDENT_INDETERMINATE and new_cls != INCIDENT_INDETERMINATE:
        return new_cls
    return new_cls if new_cls != INCIDENT_INDETERMINATE else prev_cls


def _ts_missing(ts: float | None) -> bool:
    """A timestamp of None or 0.0 (or below) means the observation carries no usable time."""
    return ts is None or float(ts) <= 0.0


def _state_core_fields(
    *,
    op_incident_id: str,
    state: str,
    severity: str,
    incident_class: str,
    observation_count: int,
    cpi_incident_ids: list[str] | tuple[str, ...],
    resolved_ts: float | None,
    clean_recovery_streak: int,
    reopen_count: int,
    last_seen_ts: float,
    latest_axes: dict[str, Any],
) -> dict[str, Any]:
    """Every lifecycle field covered by state_sha256 (v1.1). Tampering with any changes the hash."""
    return {
        "lifecycle_version": LIFECYCLE_VERSION,
        "op_incident_id": op_incident_id,
        "state": state,
        "severity": severity,
        "incident_class": incident_class,
        "observation_count": int(observation_count),
        "cpi_incident_ids": list(cpi_incident_ids),
        "resolved_ts": None if resolved_ts is None else float(resolved_ts),
        "clean_recovery_streak": int(clean_recovery_streak),
        "reopen_count": int(reopen_count),
        "last_seen_ts": float(last_seen_ts),
        "latest_axes": dict(latest_axes),
    }


def _state_core(inc: "OperationalIncident") -> dict[str, Any]:
    return _state_core_fields(
        op_incident_id=inc.op_incident_id,
        state=inc.state,
        severity=inc.severity,
        incident_class=inc.incident_class,
        observation_count=inc.observation_count,
        cpi_incident_ids=inc.cpi_incident_ids,
        resolved_ts=inc.resolved_ts,
        clean_recovery_streak=inc.clean_recovery_streak,
        reopen_count=inc.reopen_count,
        last_seen_ts=inc.last_seen_ts,
        latest_axes=inc.latest_axes,
    )


class OperationalIncidentManager:
    """SQLite-backed deterministic operational incident lifecycle manager (WP4)."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        correlation_window_s: float = 3600.0,
        reopen_window_s: float = 7200.0,
        clean_windows_to_resolve: int = 2,
    ) -> None:
        self.db_path = str(db_path)
        self.correlation_window_s = float(correlation_window_s)
        self.reopen_window_s = float(reopen_window_s)
        self.clean_windows_to_resolve = max(1, int(clean_windows_to_resolve))
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: explicit BEGIN IMMEDIATE transactions are managed by ingest().
        self._conn = sqlite3.connect(self.db_path, timeout=_BUSY_TIMEOUT_MS / 1000.0, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._init_schema()
        self._migrate_legacy_state_hashes()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS operational_incidents (
                    op_incident_id TEXT PRIMARY KEY,
                    vehicle_id TEXT NOT NULL,
                    target_signal TEXT NOT NULL,
                    correlation_key TEXT NOT NULL,
                    state TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    incident_class TEXT NOT NULL,
                    first_seen_ts REAL NOT NULL,
                    last_seen_ts REAL NOT NULL,
                    resolved_ts REAL,
                    observation_count INTEGER NOT NULL,
                    clean_recovery_streak INTEGER NOT NULL,
                    reopen_count INTEGER NOT NULL,
                    compromised_channels_json TEXT NOT NULL,
                    trustworthy_channels_json TEXT NOT NULL,
                    cpi_incident_ids_json TEXT NOT NULL,
                    cel_claim_ids_json TEXT NOT NULL,
                    cansec_digests_json TEXT NOT NULL,
                    evidence_summary_json TEXT NOT NULL,
                    contradictory_evidence_count INTEGER NOT NULL,
                    top_hypothesis TEXT NOT NULL,
                    next_best_action TEXT NOT NULL,
                    latest_axes_json TEXT NOT NULL,
                    state_sha256 TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_opinc_vehicle_key
                    ON operational_incidents (vehicle_id, correlation_key, last_seen_ts);
                CREATE UNIQUE INDEX IF NOT EXISTS idx_opinc_one_active_per_key
                    ON operational_incidents (vehicle_id, correlation_key)
                    WHERE state IN ('OPEN', 'INVESTIGATING', 'CONFIRMED', 'REOPENED');

                CREATE TABLE IF NOT EXISTS incident_observations (
                    provenance_sha256 TEXT PRIMARY KEY,
                    op_incident_id TEXT,
                    cpi_incident_id TEXT NOT NULL,
                    event_ts REAL NOT NULL,
                    incident_class TEXT NOT NULL,
                    cel_claim_id TEXT NOT NULL,
                    cel_passed INTEGER NOT NULL,
                    payload_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS incident_timeline (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    op_incident_id TEXT NOT NULL,
                    event_ts REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    from_state TEXT,
                    to_state TEXT NOT NULL,
                    cpi_incident_id TEXT NOT NULL,
                    cel_claim_id TEXT NOT NULL,
                    provenance_sha256 TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    FOREIGN KEY (op_incident_id) REFERENCES operational_incidents(op_incident_id)
                );
                """
            )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "OperationalIncidentManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _compute_state_sha256(self, row_core: dict[str, Any]) -> str:
        return canonical_sha256(row_core)

    def _migrate_legacy_state_hashes(self) -> None:
        """Re-hash rows written under the v1.0 state hash (user_version 0 -> 2).

        A legacy row is re-hashed only if it verifies under the old six-field core, so rows
        whose covered fields were altered are not re-blessed; they keep failing verification.
        Limitation: v1.0 never hashed resolved_ts, clean_recovery_streak, reopen_count,
        last_seen_ts or latest_axes, so those fields of pre-v1.1 rows are trusted at upgrade.
        """
        if self._conn.execute("PRAGMA user_version").fetchone()[0] >= 2:
            return
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            if self._conn.execute("PRAGMA user_version").fetchone()[0] < 2:
                for r in self._conn.execute("SELECT * FROM operational_incidents").fetchall():
                    inc = self._row_to_incident(r)
                    legacy_core = {
                        "op_incident_id": inc.op_incident_id,
                        "state": inc.state,
                        "severity": inc.severity,
                        "incident_class": inc.incident_class,
                        "observation_count": inc.observation_count,
                        "cpi_incident_ids": list(inc.cpi_incident_ids),
                    }
                    if canonical_sha256(legacy_core) == inc.state_sha256:
                        new_sha = self._compute_state_sha256(_state_core(inc))
                        self._conn.execute(
                            "UPDATE operational_incidents SET state_sha256 = ? WHERE op_incident_id = ?",
                            (new_sha, inc.op_incident_id),
                        )
                self._conn.execute("PRAGMA user_version = 2")
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    def _row_to_incident(self, row: sqlite3.Row) -> OperationalIncident:
        return OperationalIncident(
            op_incident_id=row["op_incident_id"],
            vehicle_id=row["vehicle_id"],
            target_signal=row["target_signal"],
            correlation_key=row["correlation_key"],
            state=row["state"],
            severity=row["severity"],
            incident_class=row["incident_class"],
            first_seen_ts=float(row["first_seen_ts"]),
            last_seen_ts=float(row["last_seen_ts"]),
            resolved_ts=float(row["resolved_ts"]) if row["resolved_ts"] is not None else None,
            observation_count=int(row["observation_count"]),
            clean_recovery_streak=int(row["clean_recovery_streak"]),
            reopen_count=int(row["reopen_count"]),
            compromised_channels=tuple(json.loads(row["compromised_channels_json"])),
            trustworthy_channels=tuple(json.loads(row["trustworthy_channels_json"])),
            cpi_incident_ids=tuple(json.loads(row["cpi_incident_ids_json"])),
            cel_claim_ids=tuple(json.loads(row["cel_claim_ids_json"])),
            cansec_digests=tuple(json.loads(row["cansec_digests_json"])),
            evidence_summary=tuple(json.loads(row["evidence_summary_json"])),
            contradictory_evidence_count=int(row["contradictory_evidence_count"]),
            top_hypothesis=row["top_hypothesis"],
            next_best_action=row["next_best_action"],
            latest_axes=json.loads(row["latest_axes_json"]),
            state_sha256=row["state_sha256"],
        )

    def _find_matching_incident(self, vehicle_id: str, corr_key: str, event_ts: float | None) -> OperationalIncident | None:
        """Return the incident an observation belongs to, or None.

        The partial unique index allows at most one active incident per (vehicle_id,
        correlation_key), so an active incident always matches its key and the
        correlation window no longer gates active matching. A RESOLVED incident is
        reopened only when the observation has a valid timestamp (not None or 0.0) within
        reopen_window_s; a missing timestamp never reopens an incident.
        """
        row = self._conn.execute(
            f"""
            SELECT * FROM operational_incidents
            WHERE vehicle_id = ? AND correlation_key = ?
              AND state IN {_ACTIVE_STATE_SQL}
            LIMIT 1
            """,
            (vehicle_id, corr_key),
        ).fetchone()
        if row is not None:
            return self._row_to_incident(row)

        if _ts_missing(event_ts):
            return None
        row_res = self._conn.execute(
            """
            SELECT * FROM operational_incidents
            WHERE vehicle_id = ? AND correlation_key = ? AND state = 'RESOLVED'
            ORDER BY last_seen_ts DESC LIMIT 1
            """,
            (vehicle_id, corr_key),
        ).fetchone()
        if row_res is not None:
            inc_res = self._row_to_incident(row_res)
            if abs(float(event_ts) - inc_res.last_seen_ts) <= self.reopen_window_s:
                return inc_res
        return None

    def ingest(
        self,
        incident: CyberPhysicalIncident | dict[str, Any],
        *,
        event_ts: float | None = None,
    ) -> IngestionResult:
        """Atomically verify, deduplicate, aggregate, and persist a CyberPhysicalIncident."""
        ok, msg = verify_incident_provenance(incident)
        if not ok:
            return IngestionResult(
                accepted=False,
                duplicate=False,
                reason=f"tampered_or_invalid_provenance: {msg}",
                op_incident_id=None,
                previous_state=None,
                current_state=None,
                severity=None,
            )

        d = incident.to_dict() if hasattr(incident, "to_dict") else dict(incident)
        for attempt in range(1, _INGEST_MAX_ATTEMPTS + 1):
            try:
                return self._ingest_txn(d, event_ts)
            except sqlite3.IntegrityError:
                # A concurrent writer won the race despite the write lock: re-read and merge.
                if attempt == _INGEST_MAX_ATTEMPTS:
                    raise
        raise RuntimeError("unreachable")

    def _ingest_txn(self, d: dict[str, Any], event_ts: float | None) -> IngestionResult:
        """Run lookup + insert/update as one write transaction (BEGIN IMMEDIATE)."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            result = self._ingest_locked(d, event_ts)
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise
        self._conn.execute("COMMIT")
        return result

    def _ingest_locked(self, d: dict[str, Any], event_ts: float | None) -> IngestionResult:
        prov_sha = str(d["provenance_sha256"])
        cpi_id = str(d["incident_id"])
        vehicle_id = str(d["vehicle_id"])
        target_signal = str(d["target_signal"])
        inc_cls = str(d["incident_class"])
        axes = dict(d.get("axes", {}))
        ts = _extract_event_ts(d, event_ts)
        corr_key = f"{vehicle_id}::{target_signal}"

        # Strict idempotency check: never duplicate already-ingested provenance_sha256
        dup_row = self._conn.execute(
            "SELECT op_incident_id FROM incident_observations WHERE provenance_sha256 = ?",
            (prov_sha,),
        ).fetchone()
        if dup_row is not None:
            op_id = dup_row["op_incident_id"]
            cur = self.get_incident(op_id) if op_id else None
            return IngestionResult(
                accepted=True,
                duplicate=True,
                reason="duplicate_observation_ignored_idempotently",
                op_incident_id=op_id,
                previous_state=cur.state if cur else None,
                current_state=cur.state if cur else None,
                severity=cur.severity if cur else None,
            )

        existing = self._find_matching_incident(vehicle_id, corr_key, ts)

        # Normal observation with no active incident: record observation idempotently, do NOT open an incident
        if inc_cls == INCIDENT_NORMAL and (existing is None or existing.state == STATE_RESOLVED):
            self._conn.execute(
                """
                INSERT INTO incident_observations
                    (provenance_sha256, op_incident_id, cpi_incident_id, event_ts, incident_class, cel_claim_id, cel_passed, payload_json)
                VALUES (?, NULL, ?, ?, ?, ?, ?, ?)
                """,
                (prov_sha, cpi_id, ts, inc_cls, str(d.get("cel_claim_id", "")), int(bool(d.get("cel_verification_passed", False))), json.dumps(d, sort_keys=True)),
            )
            return IngestionResult(
                accepted=True,
                duplicate=False,
                reason="normal_observation_no_active_incident",
                op_incident_id=None,
                previous_state=None,
                current_state=None,
                severity=SEVERITY_INFO,
            )

        top_hyp = (d.get("ranked_hypotheses") or [{}])[0].get("hypothesis_id", "unknown")
        next_act = (d.get("next_best_evidence") or [{}])[0].get("action", "")
        cansec_digests = _extract_cansec_digests(d)
        contra_cnt = _count_contradictory_edges(d)
        cel_id = str(d.get("cel_claim_id", ""))
        spoken = str(d.get("spoken_summary", ""))

        if existing is None:
            # Create brand-new OperationalIncident
            op_id = f"OPINC-{canonical_sha256({'corr_key': corr_key, 'first_cpi': cpi_id})[:10]}"
            obs_count = 1
            sev = compute_deterministic_severity(inc_cls, axes, obs_count)
            # Confirm immediately on concurrent or corroborated physical fault or crypto failure; else OPEN
            if inc_cls == INCIDENT_CONCURRENT or (inc_cls == INCIDENT_PHYSICAL_ONLY and float(axes.get("independent_physical_abnormality", 0.0)) >= 0.65) or axes.get("cyber_integrity_status") == CYBER_CRYPTO_FAILED:
                init_state = STATE_CONFIRMED
            else:
                init_state = STATE_OPEN

            comp = sorted(set(d.get("compromised_channels", [])))
            trust = sorted(set(d.get("trustworthy_channels", [])))
            cpi_ids = [cpi_id]
            cel_ids = [cel_id] if cel_id else []
            ev_sum = [spoken] if spoken else []
            st_sha = self._compute_state_sha256(_state_core_fields(
                op_incident_id=op_id, state=init_state, severity=sev, incident_class=inc_cls,
                observation_count=obs_count, cpi_incident_ids=cpi_ids, resolved_ts=None,
                clean_recovery_streak=0, reopen_count=0, last_seen_ts=ts, latest_axes=axes,
            ))

            self._conn.execute(
                """
                INSERT INTO operational_incidents VALUES (
                    ?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?
                )
                """,
                (
                    op_id, vehicle_id, target_signal, corr_key,
                    init_state, sev, inc_cls,
                    ts, ts, None,
                    obs_count, 0, 0,
                    json.dumps(comp), json.dumps(trust),
                    json.dumps(cpi_ids), json.dumps(cel_ids),
                    json.dumps(cansec_digests), json.dumps(ev_sum),
                    contra_cnt, top_hyp, next_act,
                    json.dumps(axes, sort_keys=True), st_sha,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO incident_observations
                    (provenance_sha256, op_incident_id, cpi_incident_id, event_ts, incident_class, cel_claim_id, cel_passed, payload_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (prov_sha, op_id, cpi_id, ts, inc_cls, cel_id, int(bool(d.get("cel_verification_passed", False))), json.dumps(d, sort_keys=True)),
            )
            self._conn.execute(
                """
                INSERT INTO incident_timeline
                    (op_incident_id, event_ts, event_type, from_state, to_state, cpi_incident_id, cel_claim_id, provenance_sha256, summary)
                VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?)
                """,
                (op_id, ts, "DETECTED", init_state, cpi_id, cel_id, prov_sha, spoken),
            )
            return IngestionResult(
                accepted=True,
                duplicate=False,
                reason="new_incident_opened",
                op_incident_id=op_id,
                previous_state=None,
                current_state=init_state,
                severity=sev,
            )

        # Aggregate into existing OperationalIncident (preserving all prior evidence & contradictory links!)
        op_id = existing.op_incident_id
        prev_state = existing.state
        obs_count = existing.observation_count + 1
        comp = sorted(set(existing.compromised_channels) | set(d.get("compromised_channels", [])))
        trust = sorted(set(existing.trustworthy_channels) | set(d.get("trustworthy_channels", [])))
        cpi_ids = list(existing.cpi_incident_ids) + [cpi_id]
        cel_ids = list(existing.cel_claim_ids) + ([cel_id] if cel_id and cel_id not in existing.cel_claim_ids else [])
        all_cansec = list(dict.fromkeys(list(existing.cansec_digests) + cansec_digests))
        ev_sum = list(existing.evidence_summary) + ([spoken] if spoken and spoken not in existing.evidence_summary else [])
        total_contra = existing.contradictory_evidence_count + contra_cnt
        merged_cls = _merge_incident_class(existing.incident_class, inc_cls)

        reopen_count = existing.reopen_count
        resolved_ts = existing.resolved_ts
        clean_streak = existing.clean_recovery_streak

        if inc_cls == INCIDENT_NORMAL:
            # Only genuine NORMAL observations advance recovery (INDETERMINATE never resolves an incident!)
            clean_streak += 1
            if clean_streak >= self.clean_windows_to_resolve:
                new_state = STATE_RESOLVED
                resolved_ts = ts
                ev_type = "RESOLVED"
            else:
                new_state = prev_state
                ev_type = "EVIDENCE_ADDED"
            new_sev = existing.severity
            new_top = existing.top_hypothesis
            new_act = existing.next_best_action
        else:
            clean_streak = 0
            new_sev_cand = compute_deterministic_severity(merged_cls, axes, obs_count)
            new_sev = new_sev_cand if _SEVERITY_RANK[new_sev_cand] >= _SEVERITY_RANK[existing.severity] else existing.severity
            new_top = top_hyp
            new_act = next_act
            if prev_state == STATE_RESOLVED:
                new_state = STATE_REOPENED
                reopen_count += 1
                resolved_ts = None
                ev_type = "REOPENED"
            elif inc_cls == INCIDENT_INDETERMINATE:
                # Missing evidence never upgrades to CONFIRMED and never clears to RESOLVED
                new_state = STATE_INVESTIGATING if prev_state == STATE_OPEN else prev_state
                ev_type = "STATE_TRANSITION" if new_state != prev_state else "EVIDENCE_ADDED"
            elif merged_cls == INCIDENT_CONCURRENT or obs_count >= 3 or (obs_count >= 2 and merged_cls in (INCIDENT_CYBER_ONLY, INCIDENT_PHYSICAL_ONLY)):
                new_state = STATE_CONFIRMED
                ev_type = "STATE_TRANSITION" if new_state != prev_state else "EVIDENCE_ADDED"
            elif prev_state == STATE_OPEN:
                new_state = STATE_INVESTIGATING
                ev_type = "STATE_TRANSITION"
            else:
                new_state = prev_state
                ev_type = "EVIDENCE_ADDED"

        st_sha = self._compute_state_sha256(_state_core_fields(
            op_incident_id=op_id, state=new_state, severity=new_sev, incident_class=merged_cls,
            observation_count=obs_count, cpi_incident_ids=cpi_ids, resolved_ts=resolved_ts,
            clean_recovery_streak=clean_streak, reopen_count=reopen_count,
            last_seen_ts=max(existing.last_seen_ts, ts), latest_axes=axes,
        ))

        self._conn.execute(
            """
            UPDATE operational_incidents SET
                state = ?, severity = ?, incident_class = ?,
                last_seen_ts = ?, resolved_ts = ?,
                observation_count = ?, clean_recovery_streak = ?, reopen_count = ?,
                compromised_channels_json = ?, trustworthy_channels_json = ?,
                cpi_incident_ids_json = ?, cel_claim_ids_json = ?,
                cansec_digests_json = ?, evidence_summary_json = ?,
                contradictory_evidence_count = ?, top_hypothesis = ?, next_best_action = ?,
                latest_axes_json = ?, state_sha256 = ?
            WHERE op_incident_id = ?
            """,
            (
                new_state, new_sev, merged_cls,
                max(existing.last_seen_ts, ts), resolved_ts,
                obs_count, clean_streak, reopen_count,
                json.dumps(comp), json.dumps(trust),
                json.dumps(cpi_ids), json.dumps(cel_ids),
                json.dumps(all_cansec), json.dumps(ev_sum[-12:]),
                total_contra, new_top, new_act,
                json.dumps(axes, sort_keys=True), st_sha,
                op_id,
            ),
        )
        self._conn.execute(
            """
            INSERT INTO incident_observations
                (provenance_sha256, op_incident_id, cpi_incident_id, event_ts, incident_class, cel_claim_id, cel_passed, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (prov_sha, op_id, cpi_id, ts, inc_cls, cel_id, int(bool(d.get("cel_verification_passed", False))), json.dumps(d, sort_keys=True)),
        )
        self._conn.execute(
            """
            INSERT INTO incident_timeline
                (op_incident_id, event_ts, event_type, from_state, to_state, cpi_incident_id, cel_claim_id, provenance_sha256, summary)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (op_id, ts, ev_type, prev_state, new_state, cpi_id, cel_id, prov_sha, spoken),
        )
        return IngestionResult(
            accepted=True,
            duplicate=False,
            reason=ev_type.lower(),
            op_incident_id=op_id,
            previous_state=prev_state,
            current_state=new_state,
            severity=new_sev,
        )

    def get_incident(self, op_incident_id: str) -> OperationalIncident | None:
        row = self._conn.execute(
            "SELECT * FROM operational_incidents WHERE op_incident_id = ?",
            (op_incident_id,),
        ).fetchone()
        return self._row_to_incident(row) if row is not None else None

    def list_incidents(
        self,
        *,
        vehicle_id: str | None = None,
        state: str | None = None,
    ) -> list[OperationalIncident]:
        q = "SELECT * FROM operational_incidents WHERE 1=1"
        params: list[Any] = []
        if vehicle_id is not None:
            q += " AND vehicle_id = ?"
            params.append(vehicle_id)
        if state is not None:
            q += " AND state = ?"
            params.append(state)
        q += " ORDER BY last_seen_ts DESC"
        return [self._row_to_incident(r) for r in self._conn.execute(q, params).fetchall()]

    def get_timeline(self, op_incident_id: str) -> list[TimelineEntry]:
        rows = self._conn.execute(
            "SELECT * FROM incident_timeline WHERE op_incident_id = ? ORDER BY entry_id ASC",
            (op_incident_id,),
        ).fetchall()
        return [
            TimelineEntry(
                entry_id=int(r["entry_id"]),
                op_incident_id=r["op_incident_id"],
                event_ts=float(r["event_ts"]),
                event_type=r["event_type"],
                from_state=r["from_state"],
                to_state=r["to_state"],
                cpi_incident_id=r["cpi_incident_id"],
                cel_claim_id=r["cel_claim_id"],
                provenance_sha256=r["provenance_sha256"],
                summary=r["summary"],
            )
            for r in rows
        ]

    def verify_store_integrity(self) -> tuple[bool, str]:
        """Re-verify SHA-256 provenance of every persisted incident and observation."""
        inc_rows = self._conn.execute("SELECT * FROM operational_incidents").fetchall()
        for r in inc_rows:
            inc = self._row_to_incident(r)
            if self._compute_state_sha256(_state_core(inc)) != inc.state_sha256:
                return False, f"state_sha256 mismatch on {inc.op_incident_id}"

        obs_rows = self._conn.execute("SELECT provenance_sha256, payload_json FROM incident_observations").fetchall()
        for r in obs_rows:
            ok, msg = verify_incident_provenance(json.loads(r["payload_json"]))
            if not ok:
                return False, f"observation tampered: {msg}"

        return True, f"verified {len(inc_rows)} operational incident(s) and {len(obs_rows)} observation(s)"
