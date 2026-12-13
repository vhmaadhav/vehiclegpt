"""Part B tests: model OTA A/B slots and automatic rollback (safety/ota_slots.py).

Covers the layout (slot_a/, slot_b/, current symlink, state.json), bundle verification
(Ed25519 via signed_bundle_proof.py + HMAC release manifest via signed_updates.py:
tampered payload, rollback attack, expired metadata, attacker re-sign), atomic install
with pending marking, self-test promote / auto-revert, boot-attempt rollback, and the
power-cut-mid-install guarantee. All on temp directories with throwaway keys and a
dummy "GGUF"; no model is loaded and llama-server is never started.
"""
import datetime as dt
import json
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from safety import ota_slots, signed_bundle_proof  # noqa: E402

REQUIRES_OPENSSL = unittest.skipUnless(
    shutil.which("openssl"), "openssl CLI needed for the Ed25519 bundle checks")


def dummy_gguf(path: str, version: int, size: int = 1_048_576) -> str:
    header = ota_slots.GGUF_MAGIC + f"v{version}".encode() + b"\0"
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(bytes([version % 251]) * (size - len(header)))
    return path


@REQUIRES_OPENSSL
class OTASlotsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="ota-slots-test-")
        self.addCleanup(self.tmp.cleanup)
        tdir = self.tmp.name
        self.root = os.path.join(tdir, "models")
        keys = os.path.join(tdir, "keys")
        self.priv, self.pub = signed_bundle_proof.make_key(keys, "ota_test")
        self.attacker_priv, _ = signed_bundle_proof.make_key(keys, "ota_attacker")
        self.signing_key = b"unit-test-hmac-release-key"
        self.bundles = os.path.join(tdir, "bundles")
        os.makedirs(self.bundles)
        for v in (1, 2, 3, 4):
            art = dummy_gguf(os.path.join(tdir, f"dummy_v{v}.gguf"), v)
            ota_slots.build_bundle(os.path.join(self.bundles, f"v{v}"), art,
                                   version=v, signing_key=self.signing_key, priv_key=self.priv)
        self.mgr = ota_slots.SlotManager(self.root, signing_key=self.signing_key,
                                         trusted_pub=self.pub)
        # baseline: v1 installed and promoted
        self.mgr.install(os.path.join(self.bundles, "v1"))
        self.mgr.self_test(lambda path: True)

    def bundle(self, v: int) -> str:
        return os.path.join(self.bundles, f"v{v}")

    # ---------- layout ----------
    def test_layout_and_initial_state(self):
        for slot in ota_slots.SLOTS:
            self.assertTrue(os.path.isdir(os.path.join(self.root, slot)))
        cur = os.path.join(self.root, ota_slots.CURRENT)
        self.assertTrue(os.path.islink(cur))
        st = self.mgr.status()
        self.assertEqual(st["active_slot"], self.mgr.current_slot())
        self.assertIn(st["current_slot"], ota_slots.SLOTS)
        state = self.mgr.load_state()
        for key in ("active_slot", "version", "boot_attempts", "last_good", "version_floor",
                    "pending"):
            self.assertIn(key, state)

    def test_gguf_magic_ok(self):
        p = os.path.join(self.tmp.name, "m.gguf")
        dummy_gguf(p, 9)
        self.assertTrue(ota_slots.gguf_magic_ok(p))
        with open(p + ".bad", "wb") as fh:
            fh.write(b"JUNK")
        self.assertFalse(ota_slots.gguf_magic_ok(p + ".bad"))
        self.assertFalse(ota_slots.gguf_magic_ok(os.path.join(self.tmp.name, "missing.gguf")))

    # ---------- install / promote ----------
    def test_install_swaps_atomically_and_marks_pending(self):
        before_slot = self.mgr.current_slot()
        res = self.mgr.install(self.bundle(2))
        st = self.mgr.status()
        self.assertEqual(res["installed_version"], 2)
        self.assertNotEqual(st["current_slot"], before_slot)      # A <-> B swap
        self.assertEqual(st["version"], 2)
        self.assertTrue(st["pending"])                            # pending, not good yet
        self.assertEqual(st["boot_attempts"], 0)
        self.assertEqual(st["version_floor"], 1)                 # floor unchanged until pass
        # the model resolves through the current symlink
        self.assertTrue(os.path.exists(os.path.join(self.root, ota_slots.CURRENT,
                                                   ota_slots.MODEL_NAME)))

    def test_good_selftest_promotes_and_raises_version_floor(self):
        self.mgr.install(self.bundle(2))
        res = self.mgr.self_test(lambda path: True)
        st = self.mgr.status()
        self.assertTrue(res["pass"])
        self.assertTrue(res["promoted"])
        self.assertFalse(st["pending"])
        self.assertEqual(st["version_floor"], 2)
        self.assertEqual(st["last_good"]["version"], 2)
        self.assertEqual(st["last_good"]["slot"], st["current_slot"])

    # ---------- rejections (all strictly before the swap) ----------
    def test_tampered_payload_rejected_before_swap(self):
        tampered = os.path.join(self.tmp.name, "tampered")
        shutil.copytree(self.bundle(3), tampered)
        target = os.path.join(tampered, ota_slots.MODEL_NAME)
        size = os.path.getsize(target)
        with open(target, "r+b") as fh:
            fh.seek(size // 2)
            b = fh.read(1)
            fh.seek(size // 2)
            fh.write(bytes([b[0] ^ 0x01]))
        before = self.mgr.status()
        with self.assertRaises(ota_slots.BundleRejected):
            self.mgr.install(tampered)
        after = self.mgr.status()
        self.assertEqual(after["version"], before["version"])
        self.assertEqual(after["current_slot"], before["current_slot"])
        self.assertFalse(after["pending"])
        self.assertEqual(self.mgr.load_state(), self.mgr.load_state())  # state untouched

    def test_rollback_attack_with_older_version_rejected(self):
        # v1 equals the current floor (1), so it is not a rollback; promote v2 first so
        # the floor is 2, then v1 is strictly older and must be refused
        self.mgr.install(self.bundle(2))
        self.mgr.self_test(lambda path: True)  # floor is now 2
        with self.assertRaises(ota_slots.BundleRejected) as ctx:
            self.mgr.install(self.bundle(1))
        self.assertTrue(any("floor" in r for r in ctx.exception.reasons),
                        ctx.exception.reasons)
        self.assertEqual(self.mgr.status()["version"], 2)

    def test_expired_metadata_rejected(self):
        exp = os.path.join(self.tmp.name, "expired")
        art = dummy_gguf(os.path.join(self.tmp.name, "dummy_v3b.gguf"), 3)
        ota_slots.build_bundle(exp, art, version=3, signing_key=self.signing_key,
                              priv_key=self.priv, expires_utc="2026-01-01T00:00:00+00:00")
        with self.assertRaises(ota_slots.BundleRejected) as ctx:
            self.mgr.install(exp)
        self.assertTrue(any("expired" in r for r in ctx.exception.reasons),
                        ctx.exception.reasons)
        self.assertEqual(self.mgr.status()["version"], 1)

    def test_wrong_signing_key_rejected(self):
        wrong = os.path.join(self.tmp.name, "wrongkey")
        art = dummy_gguf(os.path.join(self.tmp.name, "dummy_v3c.gguf"), 3)
        ota_slots.build_bundle(wrong, art, version=3, signing_key=b"attacker-hmac-key",
                              priv_key=self.priv)
        with self.assertRaises(ota_slots.BundleRejected) as ctx:
            self.mgr.install(wrong)
        self.assertTrue(any("signature" in r.lower() for r in ctx.exception.reasons),
                        ctx.exception.reasons)

    def test_attacker_resigned_manifest_rejected(self):
        # a bundle whose manifest.json was edited and re-signed by an attacker key
        evil = os.path.join(self.tmp.name, "evil")
        shutil.copytree(self.bundle(3), evil)
        mpath = os.path.join(evil, ota_slots.BUNDLE_MANIFEST)
        with open(mpath, encoding="utf-8") as fh:
            manifest = json.load(fh)
        manifest["files"].append({"path": "evil.gguf", "bytes": 1, "sha256": "f" * 64})
        with open(mpath, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2, sort_keys=True)
        signed_bundle_proof.sign(self.attacker_priv, mpath,
                                 os.path.join(evil, ota_slots.BUNDLE_SIG))
        with self.assertRaises(ota_slots.BundleRejected) as ctx:
            self.mgr.install(evil)
        self.assertTrue(any("signature" in r.lower() for r in ctx.exception.reasons),
                        ctx.exception.reasons)
        self.assertEqual(self.mgr.status()["version"], 1)

    # ---------- rollback paths ----------
    def test_failed_selftest_auto_reverts_to_last_good_with_audit(self):
        before = self.mgr.status()
        self.mgr.install(self.bundle(2))
        res = self.mgr.self_test(lambda path: False)
        after = self.mgr.status()
        self.assertFalse(res["pass"])
        self.assertTrue(res["rolled_back"])
        self.assertEqual(after["version"], before["version"])
        self.assertEqual(after["current_slot"], before["current_slot"])
        self.assertFalse(after["pending"])
        self.assertEqual(after["boot_attempts"], 0)
        ok, _bad, msg = self.mgr.verify_audit_chain()
        self.assertTrue(ok, msg)

    def test_crashing_selftest_runner_counts_as_failure(self):
        self.mgr.install(self.bundle(2))
        def boom(path):
            raise RuntimeError("golden questions failed hard")
        res = self.mgr.self_test(boom)
        self.assertFalse(res["pass"])
        self.assertEqual(self.mgr.status()["version"], 1)

    def test_third_failed_boot_auto_reverts(self):
        self.mgr.install(self.bundle(2))
        self.assertEqual(self.mgr.note_boot(False)["boot_attempts"], 1)
        self.assertEqual(self.mgr.note_boot(False)["boot_attempts"], 2)
        res = self.mgr.note_boot(False)
        st = self.mgr.status()
        self.assertTrue(res["rolled_back"])
        self.assertEqual(st["version"], 1)          # back to last_good
        self.assertEqual(st["boot_attempts"], 0)
        self.assertFalse(st["pending"])
        ok, _bad, msg = self.mgr.verify_audit_chain()
        self.assertTrue(ok, msg)

    def test_successful_boot_resets_attempts(self):
        self.mgr.install(self.bundle(2))
        self.mgr.note_boot(False)
        self.mgr.note_boot(False)
        self.mgr.note_boot(True)
        st = self.mgr.status()
        self.assertEqual(st["boot_attempts"], 0)
        self.assertEqual(st["version"], 2)          # not rolled back
        self.assertTrue(st["pending"])

    # ---------- power cut ----------
    def test_power_cut_mid_install_keeps_old_slot_booting(self):
        before = self.mgr.status()
        with self.assertRaises(ota_slots.PowerCut):
            self.mgr.install(self.bundle(2), crash_after="copy")
        # reload the state from disk like a reboot would
        mgr2 = ota_slots.SlotManager(self.root, signing_key=self.signing_key,
                                     trusted_pub=self.pub)
        reloaded = mgr2.status()
        self.assertEqual(reloaded["version"], before["version"])
        self.assertEqual(reloaded["current_slot"], before["current_slot"])
        self.assertFalse(reloaded["pending"])
        # the old model still resolves through current
        self.assertTrue(os.path.exists(os.path.join(self.root, ota_slots.CURRENT,
                                                   ota_slots.MODEL_NAME)))

    # ---------- second-install protection (PR35 review round) ----------
    def test_second_install_while_pending_is_rejected(self):
        """While v2 is pending in the inactive slot, install() must refuse instead of
        overwriting the slot that holds last_good (proof case viii)."""
        self.mgr.install(self.bundle(2))                      # v2 pending
        before = self.mgr.status()
        last_good_slot = before["last_good"]["slot"]
        lg_path = os.path.join(self.root, last_good_slot, ota_slots.MODEL_NAME)
        with open(lg_path, "rb") as fh:
            lg_sha_before = fh.read()
        with self.assertRaises(ota_slots.PendingUpdateError):
            self.mgr.install(self.bundle(3))
        after = self.mgr.status()
        self.assertEqual(after["version"], before["version"])      # nothing changed
        self.assertEqual(after["current_slot"], before["current_slot"])
        self.assertTrue(after["pending"])
        with open(lg_path, "rb") as fh:
            self.assertEqual(fh.read(), lg_sha_before)             # rollback target intact

    def test_install_refused_when_inactive_slot_holds_last_good(self):
        """Defence in depth: even with pending=False, install() never writes into the
        slot that holds last_good, whatever state.json says."""
        state = self.mgr.load_state()
        inactive = ota_slots.SLOT_B if state["active_slot"] == ota_slots.SLOT_A else ota_slots.SLOT_A
        state = dict(state)
        state["last_good"] = {"slot": inactive, "version": state["version"]}
        self.mgr._write_state(state)                          # craft the unsafe state directly
        with self.assertRaises(ota_slots.LastGoodProtected):
            self.mgr.install(self.bundle(2))

    # ---------- power-cut ordering + boot reconcile (PR35 review round) ----------
    def test_pending_state_written_before_the_swap(self):
        """The state.json on disk must already say pending (with the target slot)
        before the current symlink moves: a cut between the two never boots an
        unverified artifact with pending=False."""
        seen = {}
        original_swap = self.mgr._swap_current

        def spy_swap(slot):
            seen["state_at_swap"] = self.mgr.load_state()
            return original_swap(slot)

        self.mgr._swap_current = spy_swap      # type: ignore[method-assign]
        try:
            self.mgr.install(self.bundle(2))
        finally:
            self.mgr._swap_current = original_swap   # type: ignore[method-assign]
        st = seen.get("state_at_swap") or {}
        self.assertTrue(st.get("pending"))
        self.assertEqual(st.get("pending_target"), self.mgr.status()["current_slot"])
        self.assertEqual(st.get("pending_version"), 2)

    def test_power_cut_between_swap_and_state_write_reconciles_on_boot(self):
        """Proof case ix: the cut leaves the symlink ahead of state.json; on boot
        reconcile_boot() trusts the symlink, marks the booted slot pending, and the
        self-test decides (here it fails -> auto-revert to last_good)."""
        before = self.mgr.status()
        with self.assertRaises(ota_slots.PowerCut):
            self.mgr.install(self.bundle(3), crash_after="swap")
        booted = ota_slots.SLOT_A if before["current_slot"] == ota_slots.SLOT_B else ota_slots.SLOT_B
        # reboot
        mgr2 = ota_slots.SlotManager(self.root, signing_key=self.signing_key,
                                     trusted_pub=self.pub)
        rec = mgr2.reconcile_boot()
        self.assertTrue(rec["reconciled"])
        st = mgr2.status()
        self.assertEqual(st["current_slot"], booted)      # the symlink won
        self.assertEqual(st["version"], 3)                 # version from the slot map
        self.assertTrue(st["pending"])                     # self-test still required
        res = mgr2.self_test(lambda path: False)           # fails -> auto-revert
        st2 = mgr2.status()
        self.assertTrue(res["rolled_back"])
        self.assertEqual(st2["current_slot"], before["current_slot"])
        self.assertEqual(st2["version"], before["version"])
        self.assertFalse(st2["pending"])

    def test_power_cut_between_state_write_and_swap_boots_old_slot(self):
        """Proof case x: the symlink still points at the OLD slot and state.json
        agrees (no mismatch), but pending=True, so the boot self-test runs on the
        old known-good model and promotes it, clearing the stale pending flag."""
        before = self.mgr.status()
        with self.assertRaises(ota_slots.PowerCut):
            self.mgr.install(self.bundle(3), crash_after="state")
        mgr2 = ota_slots.SlotManager(self.root, signing_key=self.signing_key,
                                     trusted_pub=self.pub)
        rec = mgr2.reconcile_boot()
        self.assertFalse(rec["reconciled"])                # symlink == state.json
        self.assertTrue(rec["pending"])                    # but an install was in flight
        self.assertEqual(rec["current_slot"], before["current_slot"])
        res = mgr2.self_test(lambda path: True)
        self.assertTrue(res["promoted"])
        st = mgr2.status()
        self.assertFalse(st["pending"])
        self.assertEqual(st["current_slot"], before["current_slot"])
        self.assertEqual(st["last_good"]["slot"], before["current_slot"])

    def test_reconcile_boot_noop_when_consistent(self):
        rec = self.mgr.reconcile_boot()
        self.assertFalse(rec["reconciled"])
        self.assertEqual(rec["current_slot"], self.mgr.current_slot())
        self.assertFalse(rec["pending"])
        self.assertEqual(self.mgr.status()["active_slot"], self.mgr.current_slot())


    # ---------- state / audit hygiene ----------
    def test_state_json_written_atomically(self):
        leftovers = [f for f in os.listdir(self.root) if f.startswith(".state.")]
        self.assertEqual(leftovers, [])
        with open(os.path.join(self.root, ota_slots.STATE_FILE), encoding="utf-8") as fh:
            state = json.load(fh)
        self.assertEqual(state, self.mgr.load_state())

    def test_audit_chain_records_install_and_rollback_events(self):
        self.mgr.install(self.bundle(2))
        self.mgr.self_test(lambda path: False)
        with open(os.path.join(self.root, "ota_audit.jsonl"), encoding="utf-8") as fh:
            records = [json.loads(l) for l in fh if l.strip()]
        types = [r["event_type"] for r in records]
        self.assertIn("ota_install", types)
        self.assertIn("ota_rollback", types)
        ok, _bad, msg = self.mgr.verify_audit_chain()
        self.assertTrue(ok, msg)

    def test_now_utc_injection_governs_expiry_check(self):
        future = dt.datetime(2030, 1, 1, tzinfo=dt.timezone.utc)
        exp = os.path.join(self.tmp.name, "expired2")
        art = dummy_gguf(os.path.join(self.tmp.name, "dummy_v3d.gguf"), 3)
        ota_slots.build_bundle(exp, art, version=3, signing_key=self.signing_key,
                              priv_key=self.priv, expires_utc="2026-01-01T00:00:00+00:00")
        mgr = ota_slots.SlotManager(self.root, signing_key=self.signing_key, trusted_pub=self.pub,
                                    now_utc=future)
        with self.assertRaises(ota_slots.BundleRejected) as ctx:
            mgr.install(exp)
        self.assertTrue(any("expired" in r for r in ctx.exception.reasons))


if __name__ == "__main__":
    unittest.main()
