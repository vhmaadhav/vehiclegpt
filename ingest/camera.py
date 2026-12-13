"""Camera adapter: event-triggered metadata only.

PRIVACY CHOICE. The camera path never carries or stores pixels, video or image bytes, and
nothing from it reaches the LLM prompt. What is kept per trigger is:
- camera_id (for example "front_wide")
- trigger (one of the ADAS / battery event types that caused the capture)
- frame_sha256 (a 64-hex digest of the frame, computed on the camera side)
- thumb_path (optional, a path string only; the file is never opened; off by default)

Payloads with any key that could carry image data (image, video, frame, pixels, bytes,
base64, data, jpeg, png, thumbnail) are rejected on both encode and decode. The store rows are
CAMERA_TRIGGER events, so they appear in the event table but no existing VehicleGPT tool
queries CAMERA_TRIGGER, so they never reach an answer.
"""
from __future__ import annotations

import json
import re

from .base import Adapter, IngestError, Normalised

TRIGGERS = ("ADAS_DISENGAGE", "ADAS_TAKEOVER_REQUEST", "AEB_ACTIVATION", "BATTERY_OVERHEAT_WARN")
FORBIDDEN_KEYS = {"image", "video", "frame", "pixels", "bytes", "base64", "data",
                  "jpeg", "png", "thumbnail", "payload_bytes"}
ALLOWED_KEYS = {"ts", "camera_id", "trigger", "frame_sha256", "thumb_path", "confidence"}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class CameraAdapter(Adapter):
    protocol = "camera"

    def __init__(self, keep_thumb_path: bool = False):
        self.keep_thumb_path = keep_thumb_path
        self.rejected = 0

    def _check_keys(self, keys) -> None:
        bad = [k for k in keys if k.lower() in FORBIDDEN_KEYS]
        if bad:
            self.rejected += 1
            raise IngestError(f"camera payload carries image data keys: {bad}")

    def encode(self, record: dict) -> list[bytes]:
        p = record["payload"]
        self._check_keys(p.keys())
        if p.get("trigger") not in TRIGGERS:
            raise IngestError(f"unknown camera trigger {p.get('trigger')!r}")
        digest = str(p.get("frame_sha256", ""))
        if not _HEX64.match(digest):
            raise IngestError("frame_sha256 must be 64 lowercase hex characters")
        obj = {"ts": record["ts"], "camera_id": str(p["camera_id"]), "trigger": p["trigger"],
               "frame_sha256": digest}
        if p.get("confidence") is not None:
            obj["confidence"] = round(float(p["confidence"]), 3)
        if self.keep_thumb_path and p.get("thumb_path"):
            obj["thumb_path"] = str(p["thumb_path"])
        return [json.dumps(obj, separators=(",", ":")).encode("utf-8")]

    def decode(self, raw: bytes, ts: float | None = None) -> list[Normalised]:
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise IngestError(f"bad camera datagram: {exc}") from exc
        if not isinstance(obj, dict):
            raise IngestError("camera datagram is not an object")
        self._check_keys(obj.keys())
        trigger = obj.get("trigger")
        if trigger not in TRIGGERS:
            raise IngestError(f"unknown camera trigger {trigger!r}")
        digest = str(obj.get("frame_sha256", ""))
        if not _HEX64.match(digest):
            raise IngestError("frame_sha256 must be 64 lowercase hex characters")
        stamp = float(obj["ts"]) if ts is None else ts
        camera_id = str(obj.get("camera_id", "unknown"))
        conf = f" confidence={obj['confidence']}" if "confidence" in obj else ""
        return [Normalised(stamp, self.protocol, "CAMERA_TRIGGER", trigger, "",
                           f"{camera_id} sha256={digest[:16]}{conf}")]
