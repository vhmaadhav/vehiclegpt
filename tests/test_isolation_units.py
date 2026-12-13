"""Static checks on the systemd user units (issue #23) and the in-process socket probe."""
from __future__ import annotations

import configparser
import os
import tempfile
import unittest

from safety.isolation import probe

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNITS = os.path.join(REPO, "deploy", "systemd")


def _unit(name: str) -> dict[str, list[str]]:
    """Return {key: [values...]} for the [Service] section, keeping repeated keys in order."""
    cp = configparser.ConfigParser(strict=False, interpolation=None)
    cp.optionxform = str
    cp.read(os.path.join(UNITS, name), encoding="utf-8")
    out: dict[str, list[str]] = {}
    for key, value in cp["Service"].items():
        out.setdefault(key, []).append(value)
    return out


class AiUnitTests(unittest.TestCase):
    def setUp(self):
        self.u = _unit("vehiclegpt-ai.service")

    def one(self, key):
        self.assertIn(key, self.u, f"{key} missing")
        return self.u[key][-1]

    def test_resource_bounds(self):
        self.assertEqual(self.one("MemoryMax"), "2G")
        self.assertEqual(self.one("CPUQuota"), "200%")
        self.assertEqual(self.one("AllowedCPUs"), "2-3")

    def test_no_privilege_and_filesystem_isolation(self):
        self.assertEqual(self.one("NoNewPrivileges"), "yes")
        self.assertEqual(self.one("ProtectSystem"), "strict")
        self.assertEqual(self.one("ProtectHome"), "read-only")
        self.assertTrue(self.one("ReadWritePaths").endswith("/data"))
        self.assertEqual(self.one("CapabilityBoundingSet"), "")
        self.assertEqual(self.one("LockPersonality"), "yes")
        self.assertEqual(self.one("MemoryDenyWriteExecute"), "yes")
        self.assertEqual(self.one("SystemCallFilter"), "@system-service")

    def test_no_can_and_no_inet_socket_families(self):
        self.assertEqual(self.one("PrivateNetwork"), "yes")
        self.assertEqual(self.one("RestrictAddressFamilies").split(), ["AF_UNIX"])
        self.assertNotIn("AF_CAN", " ".join(self.u.get("RestrictAddressFamilies", [])))

    def test_restart_and_watchdog(self):
        self.assertEqual(self.one("Restart"), "on-failure")
        self.assertEqual(self.one("NotifyAccess"), "main")
        self.assertEqual(self.one("Type"), "notify")
        self.assertTrue(self.one("WatchdogSec"))

    def test_key_dir_is_hidden_from_ai(self):
        self.assertTrue(self.one("InaccessiblePaths").endswith("/keys"))


class IngestUnitTests(unittest.TestCase):
    def test_only_ingest_has_can_family(self):
        u = _unit("vehiclegpt-ingest.service")
        families = " ".join(u.get("RestrictAddressFamilies", [])).split()
        self.assertIn("AF_CAN", families)
        self.assertNotIn("AF_PACKET", families)
        self.assertEqual(u["NoNewPrivileges"][-1], "yes")

    def test_ingest_does_not_depend_on_the_ai_unit(self):
        text = open(os.path.join(UNITS, "vehiclegpt-ingest.service"), encoding="utf-8").read()
        self.assertNotIn("vehiclegpt-ai", text)


class SocketProbeTests(unittest.TestCase):
    def test_probe_reports_unix_and_denied_families_consistently(self):
        rec = probe.probe()
        self.assertIn(rec["AF_UNIX"]["result"], ("OPENED", "DENIED"))
        for key in ("AF_INET", "AF_CAN_RAW", "AF_PACKET"):
            self.assertIn(rec[key]["result"], ("OPENED", "DENIED"))

    def test_probe_appends_json_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "probe.jsonl")
            probe.main(["--out", out])
            probe.main(["--out", out])
            with open(out, encoding="utf-8") as fh:
                self.assertEqual(len(fh.readlines()), 2)


if __name__ == "__main__":
    unittest.main()
