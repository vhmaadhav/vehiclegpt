"""VIN pseudonym and device key: format, determinism, key dependence, file mode, text scrubbing."""
from __future__ import annotations

import os
import stat
import tempfile
import unittest

from privacy import keys, pseudonym

VIN = "5YJ3E1EA7KF317000"   # test VIN (not a real vehicle)


class PseudonymTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.key_a = b"A" * 32
        self.key_b = b"B" * 32

    def tearDown(self):
        self._tmp.cleanup()

    def test_format_and_determinism(self):
        p1 = pseudonym.pseudonymise_vin(VIN, self.key_a)
        p2 = pseudonym.pseudonymise_vin(VIN.lower(), self.key_a)
        self.assertEqual(p1, p2)
        self.assertRegex(p1, r"^VEH-[0-9A-F]{16}$")
        self.assertNotIn(VIN, p1)

    def test_depends_on_device_key(self):
        self.assertNotEqual(pseudonym.pseudonymise_vin(VIN, self.key_a),
                            pseudonym.pseudonymise_vin(VIN, self.key_b))

    def test_rejects_non_vin(self):
        for bad in ("", "SHORT", "5YJ3E1EA7KF31700O", "5YJ3E1EA7KF3170000"):   # O is not a VIN char
            with self.assertRaises(ValueError):
                pseudonym.pseudonymise_vin(bad, self.key_a)

    def test_scrub_text_replaces_vin_only(self):
        text = f"uds vin={VIN} frame=" + "ab" * 32
        out = pseudonym.scrub_text(text, self.key_a)
        self.assertNotIn(VIN, out)
        self.assertIn(pseudonym.pseudonymise_vin(VIN, self.key_a), out)
        self.assertIn("ab" * 32, out)          # 64-hex digests are not VINs
        self.assertEqual(pseudonym.scrub_text("speed 42 km/h", self.key_a), "speed 42 km/h")

    def test_device_key_created_0600_and_loose_mode_refused(self):
        path = os.path.join(self._tmp.name, "sub", "device.key")
        key = keys.load_or_create(path)
        self.assertEqual(len(key), 32)
        self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
        self.assertEqual(keys.load_or_create(path), key)       # stable across loads
        os.chmod(path, 0o644)
        with self.assertRaises(PermissionError):
            keys.load_or_create(path)

    def test_subkeys_are_purpose_separated(self):
        self.assertNotEqual(keys.subkey(self.key_a, "export"), keys.subkey(self.key_a, "sqlcipher-db"))


if __name__ == "__main__":
    unittest.main()
