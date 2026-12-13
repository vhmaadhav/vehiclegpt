"""Deterministic fuzz & malformed-frame resilience tests for all 7 ingest adapters + SQLite router."""
from __future__ import annotations

import math
import os
import random
import sqlite3
import tempfile
import unittest

from demo import catalogue as cat
from demo import store as store_mod
from ingest import adas, camera, can_fd, qnx, router, someip, uds, vhal
from ingest.base import IngestError, Normalised


def _make_adapters():
    return [
        ("can_fd", can_fd.CanFdAdapter()),
        ("uds", uds.UdsAdapter()),
        ("someip", someip.SomeIpAdapter()),
        ("vhal", vhal.VhalAdapter()),
        ("adas", adas.AdasAdapter()),
        ("camera", camera.CameraAdapter()),
        ("qnx", qnx.QnxAdapter()),
    ]


def _fuzz_corpus(seed: int = 20261202) -> list[bytes]:
    rng = random.Random(seed)
    corpus: list[bytes] = [
        b"",
        b"\x00",
        b"\xff",
        b"\x00" * 4,
        b"\x00" * 16,
        b"\x00" * 64,
        b"\xff" * 64,
        b"\x80\x81\xfe\xff",  # invalid UTF-8
        b"{}",
        b"[]",
        b"null",
        b"12345",
        b'"just a string"',
        b'{"ts": null, "value": NaN}',
        b'{"v": Infinity, "x": -Infinity}',
        b'{"prop": 1, "value": "bad", "nested": [1,2,3]}',
        b'{"service": "thermal", "level": "ERROR", "msg": "\x00\n\r"}',
        b"A" * 65536,
    ]
    for _ in range(100):
        n = rng.choice([1, 2, 3, 4, 7, 8, 12, 16, 20, 32, 64, 128, 256])
        corpus.append(rng.randbytes(n))
    return corpus


class IngestFuzzTests(unittest.TestCase):
    def test_all_seven_adapters_never_crash_on_malformed_frames(self):
        corpus = _fuzz_corpus()
        t0 = float(cat.BASE_TS)
        decoded_all: list[Normalised] = []
        for name, adapter in _make_adapters():
            for i, payload in enumerate(corpus):
                try:
                    recs = adapter.decode(payload, t0 + i)
                except (IngestError, ValueError):
                    continue
                except Exception as exc:  # noqa: BLE001
                    self.fail(
                        f"Adapter {name!r} raised unexpected {type(exc).__name__}: {exc} "
                        f"on corpus[{i}] (len={len(payload)})"
                    )
                self.assertIsInstance(recs, list, f"{name} returned non-list")
                for r in recs:
                    self.assertIsInstance(r, Normalised)
                    if isinstance(r.value, float):
                        self.assertTrue(
                            math.isfinite(r.value),
                            f"Adapter {name!r} emitted non-finite float {r.value!r}",
                        )
                    decoded_all.append(r)

        # Every decoded record + adversarial non-finite records must survive router.write cleanly
        adversarial = [
            Normalised(t0, "can_fd", "Vehicle.Speed", float("nan"), "km/h", "fuzz-nan"),
            Normalised(t0 + 1, "can_fd", "Vehicle.Speed", float("inf"), "km/h", "fuzz-inf"),
            Normalised(t0 + 2, "can_fd", "Vehicle.Speed", float("-inf"), "km/h", "fuzz-ninf"),
            Normalised(t0 + 3, "can_fd", "Vehicle.Speed", None, "km/h", "fuzz-none"),
            Normalised(t0 + 4, "can_fd", "Vehicle.Speed", 42.5, "km/h", "fuzz-ok"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            dbp = os.path.join(tmp, "fuzz.sqlite")
            conn = sqlite3.connect(dbp)
            conn.executescript(store_mod.SCHEMA)
            router.ensure_schema(conn)
            router.register_sources(conn, [name for name, _ in _make_adapters()])
            st = router.write(conn, decoded_all + adversarial)
            self.assertGreaterEqual(st.skipped_non_numeric, 3)
            # Zero non-finite floats persisted
            vals = [row[0] for row in conn.execute("SELECT value FROM ingest_signals").fetchall()]
            for v in vals:
                self.assertTrue(isinstance(v, (int, float)) and math.isfinite(v), f"Bad value in DB: {v!r}")
            conn.close()


if __name__ == "__main__":
    unittest.main()
