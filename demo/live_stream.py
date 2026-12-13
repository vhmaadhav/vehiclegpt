"""Live 1 Hz telemetry stream + thermal-fault injector for the VehicleGPT cockpit demo.

Maintains an in-memory 180-second 1 Hz ring buffer with a live hysteresis thermal detector
(arm > 52.0 C for >= 2 s, clear < 48.0 C, fault alarm >= 55.0 C). Runs in a single daemon
thread and stops cleanly on server shutdown.
"""
from __future__ import annotations

import collections
import math
import threading
import time


class LiveTelemetryStream:
    """Thread-safe 1 Hz telemetry simulator with on-demand thermal fault injection."""

    def __init__(self, ring_len: int = 180):
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._ring: collections.deque[dict] = collections.deque(maxlen=ring_len)
        self._mode = "normal"  # "normal" | "overheat_ramp"
        self._step = 0
        self._fault_step = 0
        self._consec_high = 0
        self._hysteresis_active = False
        self._alarm = False
        self._alarm_temp_c = 55.0
        self._thread: threading.Thread | None = None
        # Seed initial frame synchronously so snapshot() is always populated immediately
        self._tick_locked()

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="vgpt-live-1hz", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            with self._lock:
                self._tick_locked()

    def _tick_locked(self) -> None:
        self._step += 1
        t = self._step
        speed = round(max(0.0, 58.0 + 12.0 * math.sin(t / 11.0)), 1)
        soc = round(max(12.0, 78.4 - t * 0.004), 2)
        if self._mode == "overheat_ramp":
            self._fault_step += 1
            # Ramp from ~38.0 C to 56.4 C over 12 seconds, then hold until reset
            frac = min(1.0, self._fault_step / 12.0)
            temp = round(38.0 + 18.4 * (frac ** 1.15), 2)
        else:
            temp = round(34.2 + 0.6 * math.sin(t / 15.0), 2)

        # Hysteresis detector (high=52.0 C, clear=48.0 C, min_consecutive=2)
        if not self._hysteresis_active:
            if temp > 52.0:
                self._consec_high += 1
                if self._consec_high >= 2:
                    self._hysteresis_active = True
            else:
                self._consec_high = 0
        elif temp < 48.0:
            self._hysteresis_active = False
            self._consec_high = 0

        self._alarm = temp >= self._alarm_temp_c
        energy = round(15.2 + 0.06 * max(0.0, speed - 50.0) + (1.4 if self._mode == "overheat_ramp" else 0.0), 2)
        range_km = round(soc / 100.0 * 64.0 / (energy / 100.0), 1)
        frame = {
            "seq": t,
            "ts": int(time.time()),
            "mode": self._mode,
            "speed_kmh": speed,
            "soc_pct": soc,
            "battery_temp_c": temp,
            "energy_kwh_100km": energy,
            "range_km": range_km,
            "hysteresis_active": self._hysteresis_active,
            "alarm": self._alarm,
            "ring_frames": len(self._ring) + 1,
        }
        self._ring.append(frame)

    def trigger_fault(self, action: str) -> dict:
        with self._lock:
            if action == "overheat_ramp":
                self._mode = "overheat_ramp"
                self._fault_step = 0
            elif action == "reset":
                self._mode = "normal"
                self._fault_step = 0
                self._consec_high = 0
                self._hysteresis_active = False
                self._alarm = False
            else:
                raise ValueError(f"unknown action {action!r}")
            self._tick_locked()
            return dict(self._ring[-1])

    def snapshot(self) -> dict:
        with self._lock:
            latest = dict(self._ring[-1])
            latest["recent_temps"] = [round(r["battery_temp_c"], 2) for r in list(self._ring)[-30:]]
            return latest
