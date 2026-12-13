#!/usr/bin/env python3
"""Proof: model OTA with A/B slots and automatic rollback (R2 Part B).

Runs on a temp models root with a dummy 1 MB "GGUF" (magic + version + filler; no model
is ever loaded and llama-server is never started). Throwaway keys are generated into the
temp dir on every run, exactly like safety/signed_bundle_proof.py.

Cases:
  (i)    a good update is installed and promoted (new version floor)
  (ii)   a tampered payload is rejected BEFORE the swap
  (iii)  a rollback attack with an older version is rejected (version floor)
  (iv)   expired metadata is rejected
  (v)    a failed self-test triggers auto-revert to last_good
  (vi)   a power cut mid-install (fault injected between copy/fsync and the state
         write) keeps the old slot booting after a state reload
  (vii)  a third failed boot triggers auto-revert
  (viii) a second install while a version is pending is rejected, and the slot
         holding last_good is never overwritten
  (ix)   a power cut between the swap and the activation state write is caught at
         boot: reconcile_boot() marks the booted slot pending and the self-test
         decides (here: fail -> auto-revert to last_good)
  (x)    a power cut between the pending state write and the swap boots the OLD
         slot; the pending flag is resolved by the self-test on the old model

Run:  python3 -B safety/ota_proof.py
Output: results/safety/ota_ab_rollback_proof.json (+ .run-manifest.json)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
import tempfile

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_HERE, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from safety import ota_slots, signed_bundle_proof  # noqa: E402

OUT = os.path.join(_REPO, "results", "safety", "ota_ab_rollback_proof.json")
DUMMY_BYTES = 1_048_576  # 1 MiB dummy "GGUF"


def dummy_gguf(path: str, version: int) -> str:
    """A dummy 1 MB GGUF: real magic + version + deterministic filler."""
    header = ota_slots.GGUF_MAGIC + f"v{version}".encode() + b"\0"
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(bytes([version % 251]) * (DUMMY_BYTES - len(header)))
    return path


def _iso_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _git_sha() -> str:
    import subprocess
    try:
        out = subprocess.run(["git", "-C", _REPO, "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def _sha256_file(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    cases = []

    def add(name: str, expected: dict, actual: dict, *, note: str = "") -> None:
        ok = all(actual.get(k) == v for k, v in expected.items())
        cases.append({"case": name, "expected": expected, "actual": actual,
                      "note": note, "pass": bool(ok)})

    if not shutil.which("openssl"):
        add("openssl_available", {"openssl": True}, {"openssl": False},
            note="BLOCKED: openssl is required for the Ed25519 checks")
        _write(cases)
        return 2

    with tempfile.TemporaryDirectory(prefix="ota-proof-") as tmp:
        root = os.path.join(tmp, "models")
        keys = os.path.join(tmp, "keys")
        priv, pub = signed_bundle_proof.make_key(keys, "ota_trusted_test")
        signing_key = b"proof-hmac-release-key-v1"

        bundles = os.path.join(tmp, "bundles")
        os.makedirs(bundles)
        for v in (1, 2, 3, 4, 5, 6):
            art = dummy_gguf(os.path.join(tmp, f"dummy_v{v}.gguf"), v)
            ota_slots.build_bundle(os.path.join(bundles, f"v{v}"), art,
                                   version=v, signing_key=signing_key, priv_key=priv)

        mgr = ota_slots.SlotManager(root, signing_key=signing_key, trusted_pub=pub)
        # baseline: install v1 and promote it, so a known-good old version is booting
        mgr.install(os.path.join(bundles, "v1"))
        mgr.self_test(lambda path: True)

        # ---- (i) a good update is promoted ----
        st0 = mgr.status()
        res = mgr.install(os.path.join(bundles, "v2"))
        st = mgr.status()
        prom = mgr.self_test(lambda path: True)
        st = mgr.status()
        add("good_update_promoted",
            {"installed": True, "promoted": True,
             "version": 2, "version_floor": 2, "pending": False,
             "last_good_version": 2, "boot_attempts": 0},
            {"installed": res.get("installed_version") == 2,
             "promoted": prom.get("promoted") is True, "version": st["version"],
             "version_floor": st["version_floor"], "pending": st["pending"],
             "last_good_version": st["last_good"]["version"], "boot_attempts": st["boot_attempts"],
             "current_slot": st["current_slot"]},
            note=f"v1 baseline on {st0['current_slot']}, v2 boots from {st['current_slot']}")

        # ---- (ii) a tampered payload is rejected before the swap ----
        tampered = os.path.join(tmp, "bundle_tampered")
        shutil.copytree(os.path.join(bundles, "v3"), tampered)
        target = os.path.join(tampered, ota_slots.MODEL_NAME)
        with open(target, "r+b") as fh:
            fh.seek(DUMMY_BYTES // 2)
            byte = fh.read(1)
            fh.seek(DUMMY_BYTES // 2)
            fh.write(bytes([byte[0] ^ 0x01]))
        before = mgr.status()
        rejected = None
        try:
            mgr.install(tampered)
        except ota_slots.BundleRejected as exc:
            rejected = exc.reasons
        after = mgr.status()
        add("tampered_payload_rejected_before_swap",
            {"rejected": True, "version": before["version"], "current_slot": before["current_slot"],
             "pending": False},
            {"rejected": rejected is not None, "version": after["version"],
             "current_slot": after["current_slot"], "pending": after["pending"],
             "reasons": rejected},
            note="one byte flipped in model.gguf; nothing mutated")

        # ---- (iii) a rollback attack with an older version is rejected ----
        rejected = None
        try:
            mgr.install(os.path.join(bundles, "v1"))  # floor is 2 now
        except ota_slots.BundleRejected as exc:
            rejected = exc.reasons
        after = mgr.status()
        add("rollback_attack_older_version_rejected",
            {"rejected": True, "mentions_floor": True, "version": 2, "pending": False},
            {"rejected": rejected is not None,
             "mentions_floor": rejected is not None and any("floor" in r for r in rejected),
             "version": after["version"], "pending": after["pending"], "reasons": rejected},
            note="bundle v1 < version_floor 2")

        # ---- (iv) expired metadata is rejected ----
        expired_dir = os.path.join(tmp, "bundle_expired")
        art3 = dummy_gguf(os.path.join(tmp, "dummy_v3b.gguf"), 3)
        ota_slots.build_bundle(expired_dir, art3, version=3, signing_key=signing_key,
                               priv_key=priv, expires_utc="2026-01-01T00:00:00+00:00")
        rejected = None
        try:
            mgr.install(expired_dir)
        except ota_slots.BundleRejected as exc:
            rejected = exc.reasons
        after = mgr.status()
        add("expired_metadata_rejected",
            {"rejected": True, "mentions_expired": True, "version": 2, "pending": False},
            {"rejected": rejected is not None,
             "mentions_expired": rejected is not None and any("expired" in r for r in rejected),
             "version": after["version"], "pending": after["pending"], "reasons": rejected})

        # ---- (v) a failed self-test triggers auto-revert ----
        before = mgr.status()
        mgr.install(os.path.join(bundles, "v3"))
        res_fail = mgr.self_test(lambda path: False)  # the stub self-test fails
        after = mgr.status()
        audit_ok = mgr.verify_audit_chain()[0]
        add("failed_selftest_auto_reverts",
            {"rolled_back": True, "version": before["version"],
             "current_slot": before["current_slot"], "pending": False, "boot_attempts": 0,
             "audit_ok": True},
            {"rolled_back": res_fail.get("rolled_back") is True, "version": after["version"],
             "current_slot": after["current_slot"], "pending": after["pending"],
             "boot_attempts": after["boot_attempts"], "audit_ok": audit_ok,
             "reason": res_fail.get("reason")})

        # ---- (vi) a power cut mid-install keeps the old slot ----
        before = mgr.status()
        cut = None
        try:
            mgr.install(os.path.join(bundles, "v4"), crash_after="copy")
        except ota_slots.PowerCut as exc:
            cut = str(exc)
        # reload from disk like a reboot would
        mgr2 = ota_slots.SlotManager(root, signing_key=signing_key, trusted_pub=pub)
        reloaded = mgr2.status()
        add("power_cut_mid_install_keeps_old_slot",
            {"power_cut_raised": True, "version": before["version"],
             "current_slot": before["current_slot"], "pending": False},
            {"power_cut_raised": cut is not None, "version": reloaded["version"],
             "current_slot": reloaded["current_slot"], "pending": reloaded["pending"],
             "note_cut": cut},
            note="artifact copied into the inactive slot; the symlink swap never ran")
        mgr = mgr2

        # ---- (vii) a third failed boot triggers auto-revert ----
        mgr.install(os.path.join(bundles, "v4"))
        b1 = mgr.note_boot(False)
        b2 = mgr.note_boot(False)
        b3 = mgr.note_boot(False)
        after = mgr.status()
        chain_ok, _bad, chain_msg = mgr.verify_audit_chain()
        add("third_failed_boot_auto_reverts",
            {"third_boot_rolled_back": True, "attempts_seen": [1, 2],
             "version": before["version"], "current_slot": before["current_slot"],
             "pending": False, "boot_attempts": 0, "audit_ok": True},
            {"third_boot_rolled_back": b3.get("rolled_back") is True,
             "attempts_seen": [b1.get("boot_attempts"), b2.get("boot_attempts")],
             "version": after["version"], "current_slot": after["current_slot"],
             "pending": after["pending"], "boot_attempts": after["boot_attempts"],
             "audit_ok": chain_ok, "chain_msg": chain_msg})

        # ---- (viii) a second install while pending is rejected; last_good is never
        # overwritten (the rollback target must survive a second install attempt) ----
        before = mgr.status()
        last_good_slot = before["last_good"]["slot"]
        lg_artifact = os.path.join(root, last_good_slot, ota_slots.MODEL_NAME)
        lg_sha_before = _sha256_file(lg_artifact)
        res_v5 = mgr.install(os.path.join(bundles, "v5"))
        st_v5 = mgr.status()
        refused = None
        try:
            mgr.install(os.path.join(bundles, "v6"))
        except ota_slots.PendingUpdateError as exc:
            refused = f"{type(exc).__name__}: {exc}"
        st_v5b = mgr.status()
        lg_sha_after = _sha256_file(lg_artifact)
        add("second_install_while_pending_rejected",
            {"pending_refused": True, "installed_version": 5, "pending": True,
             "version": st_v5["version"], "current_slot": st_v5["current_slot"],
             "last_good_artifact_unchanged": True},
            {"pending_refused": refused is not None and "PendingUpdateError" in refused,
             "refusal": refused, "version": st_v5b["version"],
             "current_slot": st_v5b["current_slot"], "pending": st_v5b["pending"],
             "installed_version": res_v5.get("installed_version"),
             "last_good_slot": last_good_slot,
             "last_good_artifact_unchanged": lg_sha_before == lg_sha_after},
            note="install() refuses while a version is pending self-test; the slot "
                 "holding last_good keeps its artifact byte-for-byte")
        # clean up: promote v5 so later cases start from a known-good, non-pending state
        mgr.self_test(lambda path: True)

        # ---- (ix) power cut between the swap and the activation state write ----
        before = mgr.status()
        old_slot_ix = before["current_slot"]
        booted_ix = ota_slots.SLOT_A if old_slot_ix == ota_slots.SLOT_B else ota_slots.SLOT_B
        cut = None
        try:
            mgr.install(os.path.join(bundles, "v6"), crash_after="swap")
        except ota_slots.PowerCut as exc:
            cut = str(exc)
        # reboot: a fresh manager sees symlink (new slot) != state.json (old active slot)
        mgr3 = ota_slots.SlotManager(root, signing_key=signing_key, trusted_pub=pub)
        rec = mgr3.reconcile_boot()
        st_rec = mgr3.status()
        # the booted (new) slot is pending: a failing self-test must auto-revert
        res_fail = mgr3.self_test(lambda path: False)
        st_ix = mgr3.status()
        add("power_cut_between_swap_and_state_write_boot_reconciled",
            {"power_cut_raised": True, "reconciled": True, "pending": True,
             "booted_slot": booted_ix, "booted_version": 6, "rolled_back": True,
             "version_after": before["version"], "current_slot_after": old_slot_ix,
             "pending_after": False, "audit_ok": True},
            {"power_cut_raised": cut is not None, "reconciled": rec.get("reconciled") is True,
             "state_slot_was": rec.get("state_active_slot_was"),
             "booted_slot": st_rec["current_slot"], "pending": st_rec["pending"],
             "booted_version": st_rec["version"],
             "rolled_back": res_fail.get("rolled_back") is True,
             "version_after": st_ix["version"], "current_slot_after": st_ix["current_slot"],
             "pending_after": st_ix["pending"], "audit_ok": mgr3.verify_audit_chain()[0]},
            note="the pending state was written BEFORE the swap, so the boot "
                 "reconcile knows an install was in flight and the self-test runs")
        mgr = mgr3

        # ---- (x) power cut between the pending state write and the swap ----
        before = mgr.status()
        cut = None
        try:
            mgr.install(os.path.join(bundles, "v5"), crash_after="state")
        except ota_slots.PowerCut as exc:
            cut = str(exc)
        # reboot: symlink still points at the OLD slot and state.json agrees -> no
        # mismatch, but pending=True means the self-test runs on the old model
        mgr4 = ota_slots.SlotManager(root, signing_key=signing_key, trusted_pub=pub)
        rec2 = mgr4.reconcile_boot()
        res_old = mgr4.self_test(lambda path: True)
        st_x = mgr4.status()
        add("power_cut_between_state_write_and_swap_boots_old_slot",
            {"power_cut_raised": True, "reconciled": False, "pending": True,
             "current_slot": before["current_slot"], "version": before["version"],
             "pending_after": False, "promoted": True},
            {"power_cut_raised": cut is not None, "reconciled": rec2.get("reconciled"),
             "current_slot": rec2.get("current_slot"), "version": rec2.get("version"),
             "pending": rec2.get("pending"), "promoted": res_old.get("promoted") is True,
             "pending_after": st_x["pending"], "version_after": st_x["version"],
             "current_slot_after": st_x["current_slot"]},
            note="the OLD slot keeps booting; the self-test on the old known-good "
                 "model promotes it and clears the stale pending flag")

    all_pass = all(c["pass"] for c in cases)
    _write(cases)
    for c in cases:
        print(f"{'PASS' if c['pass'] else 'FAIL'}  {c['case']}")
    print(f"all_pass={all_pass} -> {OUT}")
    return 0 if all_pass else 1


def _write(cases: list) -> None:
    proof = {
        "scope": "R2_PART_B_MODEL_OTA_AB_ROLLBACK_PROOF",
        "generated_utc": _iso_now(),
        "method": {
            "layout": "temp models root: slot_a/ slot_b/ current -> symlink state.json",
            "bundle": "dummy 1 MiB GGUF + HMAC-signed release.json (safety/signed_updates.py) "
                      "+ manifest.json + Ed25519 manifest.sig (safety/signed_bundle_proof.py)",
            "power_cut": "fault injected between copy/fsync and the symlink swap, then state reloaded",
            "llm_involved": False,
            "gguf_loaded": False,
        },
        "cases": cases,
        "all_pass": all(c["pass"] for c in cases),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(proof, fh, indent=2, sort_keys=True)
        fh.write("\n")
    harness = os.path.join(_REPO, "safety", "ota_proof.py")
    manifest = {
        "schema": "vehiclegpt.run_manifest.v1",
        "generated_utc": proof["generated_utc"],
        "git_sha": _git_sha(),
        "binary": {"path": None, "build": None, "sha256": None, "help_sha256": None},
        "gguf": {"name": "dummy 1 MiB GGUF (magic-only, never loaded)", "bytes": DUMMY_BYTES,
                 "sha256": None},
        "adapter_sha256": None,
        "grammar_sha256": None,
        "dataset": {"path": "temp:ota_ab_rollback_proof (A/B slots on a temp root)", "sha256": None},
        "harness": {"path": harness, "sha256": _sha256_file(harness) if os.path.exists(harness) else None},
        "host": {
            "kernel": os.uname().sysname + " " + os.uname().release,
            "machine": os.uname().machine,
            "cgroup_cap": "not captured (x86 laptop run; Pi 5 cap telemetry n/a)",
        },
        "extra": {
            "stage": "r2_part_b_ota_ab_rollback_proof",
            "cases_total": len(cases),
            "cases_passed": sum(1 for c in cases if c["pass"]),
            "llm_involved": False,
        },
    }
    with open(OUT.replace(".json", ".run-manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
