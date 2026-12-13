"""Data classes, what is stored for each, and how long. This table is the policy the code follows.

`enforced_by` names the code or test that holds the rule. A row marked "design rule" has no code
path to enforce it yet, because the input does not exist in this build; it is roadmap, not done.
"""
from __future__ import annotations

RAW_DRIVER_DAYS = 7          # N: per-second driver samples are kept this long, then only aggregates

POLICY = (
    # class, what is stored, retention, enforced_by
    ("vehicle identity (VIN)",
     "HMAC-SHA256 pseudonym only (VEH-...); the raw VIN is never written to the store, prompts or logs",
     "as long as the store", "privacy.pseudonym; ingest/router.py; tests/test_privacy_leak.py"),
    ("location",
     "none. Only road-relative coordinates (segment or distance along a road) are allowed",
     "n/a", "no GPS adapter exists; tests/test_privacy_policy.py forbids lat/long signal names"),
    ("voice",
     "audio is never stored; text transcripts only",
     "text per policy below", "design rule: no audio input exists in this build (roadmap)"),
    ("camera",
     "frame hash (sha256) and trigger metadata only; image keys are rejected",
     "as events", "ingest/camera.py FORBIDDEN_KEYS; tests/test_ingest_adapters.py"),
    ("driver behaviour (per-second)",
     f"samples, pre-event frames and ingest signals kept {RAW_DRIVER_DAYS} days, then purged",
     f"{RAW_DRIVER_DAYS} days", "privacy.retention.purge_expired; tests/test_privacy_retention.py"),
    ("driver behaviour (aggregates)",
     "1-minute rollups and per-trip summaries are kept",
     "until forget", "privacy.forget --all removes them"),
    ("driver preferences",
     "on-device profile settings (reserve, alert style, units, comfort temp, eco, daily km); no GPS or trip identity",
     "until forget", "demo.preferences.forget; privacy.forget --all / --preferences"),
    ("exports",
     "encrypted with AES-256-GCM under a device subkey",
     "until deleted by the user", "privacy.crypto; tests/test_privacy_crypto.py"),
)

# Tables the forget and retention jobs act on. Schema and catalogue tables are never touched.
PER_TRIP_TABLES = ("samples", "ingest_signals", "pre_event_frames", "detected_anomalies", "trips")
EVENT_TABLES = ("events",)
AGGREGATE_TABLES = ("rollups_1min",)
PREFERENCE_TABLES = ("driver_preferences",)
RAW_TABLES_BY_TIME = (("samples", "ts"), ("ingest_signals", "ts"), ("pre_event_frames", "ts"))
