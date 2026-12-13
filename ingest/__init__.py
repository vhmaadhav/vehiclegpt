"""Multi-protocol ingestion for VehicleGPT: CAN-FD, UDS/DTC, SOME/IP, VHAL, QNX, ADAS, camera.

Each adapter has encode(record) and decode(raw, ts). router.py writes the normalised records
into the existing store; replay.py drives encode -> transport -> decode -> store.
"""
from .base import PROTOCOLS, Adapter, IngestError, Normalised  # noqa: F401
