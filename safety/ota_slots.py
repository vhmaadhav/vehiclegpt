"""Model OTA with A/B slots, atomic symlink swap and automatic rollback (R2 Part B).

Layout under the models root (default ``/opt/vehiclegpt/models``, overridable for tests):

    <root>/slot_a/model.gguf      inactive or active slot
    <root>/slot_b/model.gguf      the other slot
    <root>/current -> slot_a      symlink: the slot that boots
    <root>/state.json             active_slot, version, boot_attempts, last_good,
                                  version_floor, pending
    <root>/ota_audit.jsonl        tamper-evident hash-chained audit records

install(bundle_dir):
  1. Verify the bundle BEFORE any mutation:
     - signed_bundle_proof.py's Ed25519 check (manifest.json + manifest.sig under the
       trusted key, per-file SHA-256, no unlisted files) - a tampered payload is
       rejected before the swap;
     - signed_updates.py's release manifest (HMAC signature, artifact SHA-256, expiry,
       version floor -> a rollback attack with an older version is rejected).
  2. Refuse the install outright while a version is still pending self-test
     (PendingUpdateError) or when the inactive slot holds ``last_good``
     (LastGoodProtected): the rollback target must never be overwritten.
  3. Copy the artifact into the inactive slot, fsync the file and the slot directory.
  4. Write state.json as ``pending`` (with the target slot and its version) BEFORE the
     swap, so a power cut can never leave the symlink ahead of state.json without the
     pending marker.
  5. Atomically swap ``current`` with os.replace on a temp symlink, then write the
     activation state (active_slot, version, boot_attempts = 0).

Boot-time consistency (``reconcile_boot``): the ``current`` symlink is what actually
booted, so on every boot it is compared with state.json. A mismatch means a power cut
landed between the pending state write and the activation state write of install();
the booted slot is marked active AND pending and the injected self-test decides
(pass -> promote, fail -> auto-revert to last_good). A crash between the copy and the
pending state write (crash_after="copy") or between the pending write and the swap
(crash_after="state") leaves the OLD slot booting; the first is a plain no-op on boot,
the second is resolved by the self-test on the old (known-good) model.

self_test(runner) takes an injected callable (tests pass a stub; production passes a
function that loads the GGUF header and runs 10 golden questions - never started from
this module). On a pass the version is marked good and becomes the new version floor;
on a failure - or once boot_attempts >= 3 - it rolls back by swapping ``current`` to
``last_good`` and writes a hash-chained audit record.

No LLM is loaded here and llama-server is never started; the built-in CLI self-test
checks only the GGUF header magic.

Run (production layout, never installed by this repo):
    python3 -m safety.ota_slots --root /opt/vehiclegpt/models show
    python3 -m safety.ota_slots --root /opt/vehiclegpt/models self-test
    python3 -m safety.ota_slots --root /opt/vehiclegpt models install <bundle_dir>  (release tooling)
"""
from __future__ import annotations

import datetime as dt
import errno
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (_HERE, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from safety import signed_bundle_proof, signed_updates  # noqa: E402
from safety.audit_log import HashChainedAuditLog, verify_chain  # noqa: E402

DEFAULT_MODELS_ROOT = "/opt/vehiclegpt/models"
SLOT_A, SLOT_B = "slot_a", "slot_b"
SLOTS = (SLOT_A, SLOT_B)
CURRENT = "current"
MODEL_NAME = "model.gguf"
STATE_FILE = "state.json"
RELEASE_MANIFEST = "release.json"
BUNDLE_MANIFEST = "manifest.json"
BUNDLE_SIG = "manifest.sig"
MAX_BOOT_ATTEMPTS = 3
GGUF_MAGIC = b"GGUF"


class OTAError(RuntimeError):
    """Base OTA failure."""


class BundleRejected(OTAError):
    """The bundle failed verification; nothing was mutated."""

    def __init__(self, reasons: list[str]):
        super().__init__("; ".join(reasons))
        self.reasons = list(reasons)


class PowerCut(OTAError):
    """Fault injection: simulates a power cut at a named point of install()."""


class PendingUpdateError(OTAError):
    """install() refused: a version is pending self-test; clear it first
    (reconcile_boot() + self_test(), which promotes or auto-reverts)."""


class LastGoodProtected(OTAError):
    """install() refused: the inactive slot holds ``last_good`` (the rollback target)."""


def gguf_magic_ok(path: str) -> bool:
    """True if the file starts with the GGUF magic (a 4-byte header check, not a load)."""
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == GGUF_MAGIC
    except OSError:
        return False


def _fsync_dir(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_file(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def build_bundle(out_dir: str, artifact_path: str, *, version: int, signing_key: bytes,
                 priv_key: str, expires_utc: str = "2027-12-31T23:59:59+00:00") -> str:
    """Release-side bundle builder (tests and the proof use throwaway keys).

    Bundle = model.gguf + release.json (HMAC-signed release manifest from
    signed_updates.py) + manifest.json (per-file SHA-256) + manifest.sig (Ed25519
    signature over manifest.json, signed_bundle_proof.py's scheme).
    """
    os.makedirs(out_dir, exist_ok=True)
    art_dst = os.path.join(out_dir, MODEL_NAME)
    shutil.copyfile(artifact_path, art_dst)
    with open(art_dst, "rb") as fh:
        artifact_bytes = fh.read()
    release = signed_updates.sign_release_manifest(
        version=version, artifact_name=MODEL_NAME, artifact_bytes=artifact_bytes,
        signing_key=signing_key, expires_utc=expires_utc)
    release_path = os.path.join(out_dir, RELEASE_MANIFEST)
    with open(release_path, "w", encoding="utf-8") as fh:
        json.dump(release, fh, indent=2, sort_keys=True)
        fh.write("\n")
    entries = []
    for name in (MODEL_NAME, RELEASE_MANIFEST):
        p = os.path.join(out_dir, name)
        h = signed_bundle_proof.sha256_file(p)
        entries.append({"path": name, "bytes": os.path.getsize(p), "sha256": h})
    manifest = {"format": "vgpt-ota-bundle/1", "files": entries}
    mpath = os.path.join(out_dir, BUNDLE_MANIFEST)
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    signed_bundle_proof.sign(priv_key, mpath, os.path.join(out_dir, BUNDLE_SIG))
    return out_dir


class SlotManager:
    """A/B slot manager with atomic activation and automatic rollback."""

    def __init__(self, root: str = DEFAULT_MODELS_ROOT, *, signing_key: bytes,
                 trusted_pub: str, max_boot_attempts: int = MAX_BOOT_ATTEMPTS,
                 now_utc: dt.datetime | None = None, audit_name: str = "ota_audit.jsonl"):
        self.root = os.path.abspath(root)
        self.signing_key = signing_key
        self.trusted_pub = trusted_pub
        self.max_boot_attempts = max(1, int(max_boot_attempts))
        self._now_fn: Callable[[], dt.datetime] = (
            (lambda: now_utc) if now_utc is not None
            else lambda: dt.datetime.now(dt.timezone.utc))
        os.makedirs(self.root, exist_ok=True)
        for slot in SLOTS:
            os.makedirs(os.path.join(self.root, slot), exist_ok=True)
        if not os.path.lexists(self._current_path()):
            os.symlink(SLOT_A, self._current_path())
        if not os.path.exists(self._state_path()):
            self._write_state({
                "active_slot": SLOT_A,
                "version": 0,
                "boot_attempts": 0,
                "last_good": {"slot": SLOT_A, "version": 0},
                "version_floor": 0,
                "pending": False,
                "pending_target": None,
                "pending_version": None,
                "slot_versions": {SLOT_A: 0, SLOT_B: 0},
                "installed_utc": None,
            })

    # ---------- paths ----------
    def _current_path(self) -> str:
        return os.path.join(self.root, CURRENT)

    def _state_path(self) -> str:
        return os.path.join(self.root, STATE_FILE)

    def _slot_dir(self, slot: str) -> str:
        return os.path.join(self.root, slot)

    def _audit_path(self) -> str:
        return os.path.join(self.root, "ota_audit.jsonl")

    # ---------- state ----------
    def load_state(self) -> dict[str, Any]:
        with open(self._state_path(), encoding="utf-8") as fh:
            return json.load(fh)

    def _write_state(self, state: dict[str, Any]) -> None:
        """Atomic state.json write: temp file + fsync + os.replace + directory fsync."""
        fd, tmp = tempfile.mkstemp(dir=self.root, prefix=".state.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(state, fh, indent=2, sort_keys=True)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self._state_path())
            _fsync_dir(self.root)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    def current_slot(self) -> str:
        return os.path.basename(os.readlink(self._current_path()))

    def current_version(self) -> int:
        return int(self.load_state()["version"])

    def status(self) -> dict[str, Any]:
        state = self.load_state()
        return {
            "root": self.root,
            "current_slot": self.current_slot(),
            "current_model": os.path.join(self._current_path(), MODEL_NAME),
            "active_slot": state["active_slot"],
            "version": state["version"],
            "boot_attempts": state["boot_attempts"],
            "last_good": state["last_good"],
            "version_floor": state["version_floor"],
            "pending": state["pending"],
        }

    # ---------- audit ----------
    def _audit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        log = HashChainedAuditLog(self._audit_path())
        return log.append(event_type, "ota_slots", payload)

    def verify_audit_chain(self) -> tuple[bool, int | None, str]:
        return verify_chain(self._audit_path())

    # ---------- activation ----------
    def _swap_current(self, slot: str) -> None:
        """Atomically point ``current`` at ``slot``: temp symlink + os.replace."""
        if slot not in SLOTS:
            raise OTAError(f"unknown slot {slot!r}")
        tmp = os.path.join(self.root, f".current.tmp.{os.getpid()}")
        if os.path.lexists(tmp):
            os.remove(tmp)
        os.symlink(slot, tmp)
        os.replace(tmp, self._current_path())  # atomic rename over the old symlink
        _fsync_dir(self.root)

    # ---------- verification ----------
    def verify_bundle(self, bundle_dir: str) -> dict[str, Any]:
        """Full bundle verification. Returns bundle info or raises BundleRejected.

        Nothing on disk is mutated here, so any rejection happens strictly before the
        copy and the swap.
        """
        reasons: list[str] = []
        mpath = os.path.join(bundle_dir, BUNDLE_MANIFEST)
        if not os.path.isfile(mpath):
            raise BundleRejected([f"{BUNDLE_MANIFEST} missing"])
        try:
            with open(mpath, encoding="utf-8") as fh:
                json.load(fh)
        except (OSError, ValueError) as exc:
            raise BundleRejected([f"{BUNDLE_MANIFEST} unreadable: {exc}"])
        # Ed25519 signature over manifest.json under the trusted key (signed_bundle_proof)
        try:
            accepted, sig_reasons = signed_bundle_proof.verify(bundle_dir, self.trusted_pub)
        except OSError as exc:
            raise BundleRejected([f"Ed25519 check failed to run: {exc}"])
        if not accepted:
            reasons.extend(sig_reasons or ["Ed25519 bundle verification failed"])
        # release manifest: HMAC signature, artifact SHA-256, expiry, version floor
        release_path = os.path.join(bundle_dir, RELEASE_MANIFEST)
        art_path = os.path.join(bundle_dir, MODEL_NAME)
        if not os.path.isfile(release_path):
            reasons.append(f"{RELEASE_MANIFEST} missing")
        elif not os.path.isfile(art_path):
            reasons.append(f"{MODEL_NAME} missing")
        else:
            try:
                with open(release_path, encoding="utf-8") as fh:
                    release = json.load(fh)
                with open(art_path, "rb") as fh:
                    artifact_bytes = fh.read()
            except (OSError, ValueError) as exc:
                reasons.append(f"release manifest unreadable: {exc}")
            else:
                state = self.load_state()
                ok, msg = signed_updates.verify_release_manifest(
                    release, artifact_bytes, signing_key=self.signing_key,
                    version_floor=int(state["version_floor"]), now_utc=self._now_fn())
                if not ok:
                    reasons.append(msg)
        if reasons:
            raise BundleRejected(reasons)
        return {"version": int(release["version"]), "bundle_dir": bundle_dir,
                "artifact": art_path, "reasons": []}

    # ---------- install ----------
    def install(self, bundle_dir: str, *, crash_after: str | None = None) -> dict[str, Any]:
        """Verify, copy into the inactive slot, atomically swap, mark pending.

        Refused outright (nothing mutated) when a version is already pending
        self-test (PendingUpdateError) or when the inactive slot holds ``last_good``
        (LastGoodProtected): a second install must never destroy the rollback target.

        Ordering (power-cut safe): the pending state (with the target slot) is written
        BEFORE the symlink swap, and the activation state after it. ``crash_after``
        is a fault-injection hook for the power-cut proofs: ``"copy"`` cuts between
        the copy+fsync and the pending state write, ``"state"`` between the pending
        state write and the swap, ``"swap"`` between the swap and the activation
        state write.
        """
        state = self.load_state()
        if state.get("pending"):
            raise PendingUpdateError(
                "a version is pending self-test; run reconcile_boot() + self_test() "
                "(promote or auto-revert) before installing again")
        info = self.verify_bundle(bundle_dir)  # rejected before any mutation
        inactive = SLOT_B if state["active_slot"] == SLOT_A else SLOT_A
        last_good_slot = (state.get("last_good") or {}).get("slot")
        if inactive == last_good_slot:
            raise LastGoodProtected(
                f"slot {inactive} holds last_good (the rollback target); refusing to "
                "overwrite it")
        dst_dir = self._slot_dir(inactive)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, MODEL_NAME)
        # stale artifact in the inactive slot is replaced; the active slot is untouched
        tmp_dst = dst + ".part"
        shutil.copyfile(info["artifact"], tmp_dst)
        _fsync_file(tmp_dst)
        os.replace(tmp_dst, dst)
        _fsync_dir(dst_dir)
        if crash_after == "copy":
            raise PowerCut("simulated power cut after copy+fsync, before the state write")
        # pending state BEFORE the swap: state.json always knows an install is in
        # flight before the symlink can move, so a cut can never boot an unverified
        # artifact with pending=False.
        slot_versions = dict(state.get("slot_versions") or {})
        slot_versions[inactive] = int(info["version"])
        pending_state = dict(state)
        pending_state.update({
            "pending": True,
            "pending_target": inactive,
            "pending_version": int(info["version"]),
            "slot_versions": slot_versions,
        })
        self._write_state(pending_state)
        if crash_after == "state":
            raise PowerCut("simulated power cut after the pending state write, before the swap")
        self._swap_current(inactive)
        if crash_after == "swap":
            raise PowerCut("simulated power cut after the swap, before the activation state write")
        new_state = dict(pending_state)
        new_state.update({
            "active_slot": inactive,
            "version": info["version"],
            "boot_attempts": 0,
            "pending": True,
            "installed_utc": self._now_fn().isoformat(),
        })
        self._write_state(new_state)
        self._audit("ota_install", {
            "version": info["version"], "slot": inactive, "bundle_dir": os.path.abspath(bundle_dir),
            "state": "pending"})
        return {"installed_version": info["version"], "slot": inactive,
                "current_slot": self.current_slot(), "pending": True}

    # ---------- boot-time consistency ----------
    def reconcile_boot(self) -> dict[str, Any]:
        """Compare the ``current`` symlink with state.json at boot; resolve a mismatch.

        A mismatch means a power cut landed between the pending state write and the
        activation state write of install(): state.json names one active slot while
        the symlink points at another. The symlink is what actually booted, so it
        wins: the booted slot is marked active AND pending (its version taken from
        the per-slot version map), and the injected self-test decides the outcome
        (pass -> promote, fail -> auto-revert to last_good). Call this at boot
        before self_test(); with no mismatch it is a no-op that just reports the
        pending flag.
        """
        state = self.load_state()
        link = self.current_slot()
        if link == state["active_slot"]:
            return {"reconciled": False, "current_slot": link,
                    "pending": bool(state.get("pending")), "version": int(state["version"])}
        slot_versions = state.get("slot_versions") or {}
        booted_version = int(slot_versions.get(link, state.get("pending_version", state["version"])))
        new_state = dict(state)
        new_state.update({
            "active_slot": link,
            "version": booted_version,
            "boot_attempts": 0,
            "pending": True,
        })
        self._write_state(new_state)
        self._audit("ota_boot_reconciled", {
            "state_active_slot": state["active_slot"], "booted_slot": link,
            "state_version": int(state["version"]), "booted_version": booted_version,
            "action": "booted slot marked active+pending; self-test decides (promote or auto-revert)",
        })
        return {"reconciled": True, "current_slot": link, "pending": True,
                "state_active_slot_was": state["active_slot"],
                "version": booted_version}

    # ---------- self-test / boot outcomes ----------
    def self_test(self, runner: Callable[[str], Any]) -> dict[str, Any]:
        """Run the injected self-test against the current model.

        Pass  -> the pending version is marked good and becomes the new version floor.
        Fail  -> automatic rollback to last_good (+ audit record).
        """
        state = self.load_state()
        model_path = os.path.join(self._current_path(), MODEL_NAME)
        error = None
        try:
            passed = bool(runner(model_path))
        except BaseException as exc:  # noqa: BLE001 - a crashing runner counts as a failure
            passed, error = False, f"{type(exc).__name__}: {exc}"
        if passed:
            out = {"pass": True, "version": state["version"], "promoted": False,
                   "current_slot": self.current_slot()}
            if state["pending"]:
                new_state = dict(state)
                new_state.update({
                    "pending": False,
                    "boot_attempts": 0,
                    "version_floor": int(state["version"]),
                    "last_good": {"slot": state["active_slot"], "version": int(state["version"])},
                })
                self._write_state(new_state)
                self._audit("ota_selftest_pass", {
                    "version": state["version"], "slot": state["active_slot"],
                    "version_floor": int(state["version"])})
                out["promoted"] = True
                out["version_floor"] = int(state["version"])
            return out
        return self._rollback("selftest_failed", extra={"error": error} if error else {})

    def note_boot(self, success: bool) -> dict[str, Any]:
        """Record a boot outcome for the active version.

        Three failed boots (boot_attempts >= max) trigger an automatic rollback to
        last_good with an audit record; a successful boot resets the counter.
        """
        state = self.load_state()
        if success:
            if state["boot_attempts"] or state["pending"]:
                new_state = dict(state)
                new_state["boot_attempts"] = 0
                self._write_state(new_state)
            return {"boot_attempts": 0, "rolled_back": False}
        attempts = int(state["boot_attempts"]) + 1
        new_state = dict(state)
        new_state["boot_attempts"] = attempts
        self._write_state(new_state)
        if attempts >= self.max_boot_attempts and not self._on_last_good(state):
            return self._rollback("boot_attempts_exceeded",
                                  extra={"boot_attempts": attempts})
        return {"boot_attempts": attempts, "rolled_back": False}

    def _on_last_good(self, state: dict[str, Any]) -> bool:
        lg = state["last_good"] or {}
        return (state["active_slot"] == lg.get("slot")
                and int(state["version"]) == int(lg.get("version") or 0))

    def _rollback(self, reason: str, *, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        state = self.load_state()
        lg = state["last_good"] or {"slot": SLOT_A, "version": 0}
        self._swap_current(lg["slot"])
        new_state = dict(state)
        new_state.update({
            "active_slot": lg["slot"],
            "version": int(lg["version"]),
            "boot_attempts": 0,
            "pending": False,
        })
        self._write_state(new_state)
        payload = {"reason": reason, "rolled_back_to": lg,
                   "from_version": state["version"], "from_slot": state["active_slot"]}
        if extra:
            payload.update(extra)
        self._audit("ota_rollback", payload)
        return {"pass": False if reason == "selftest_failed" else None,
                "rolled_back": True, "reason": reason, "rolled_back_to": lg,
                "current_slot": self.current_slot(), "version": int(lg["version"])}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=DEFAULT_MODELS_ROOT)
    ap.add_argument("--signing-key-file", default=None,
                    help="HMAC release signing key (raw bytes file); tests pass throwaway keys")
    ap.add_argument("--trusted-pub", default=None,
                    help="trusted Ed25519 public key PEM path")
    sub = ap.add_mutually_exclusive_group(required=True)
    sub.add_argument("--show", action="store_true", help="print the slot state")
    sub.add_argument("--self-test", action="store_true",
                     help="run the built-in GGUF header self-test (promote or auto-revert)")
    sub.add_argument("--install", metavar="BUNDLE_DIR", default=None,
                     help="install a verified bundle (release tooling; not used at runtime)")
    args = ap.parse_args(argv)

    signing_key = b""
    if args.signing_key_file:
        with open(args.signing_key_file, "rb") as fh:
            signing_key = fh.read()
    elif not args.show:
        print("ERROR: --signing-key-file is required for self-test/install", file=sys.stderr)
        return 2
    mgr = SlotManager(args.root, signing_key=signing_key,
                      trusted_pub=args.trusted_pub or "/dev/null")

    if args.show:
        print(json.dumps(mgr.status(), indent=2, sort_keys=True))
        return 0
    if args.self_test:
        # boot path: resolve any symlink/state.json mismatch from a power cut first,
        # then let the self-test decide (promote or auto-revert)
        reconciled = mgr.reconcile_boot()
        result = mgr.self_test(gguf_magic_ok)
        result["boot_reconciled"] = reconciled.get("reconciled", False)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result.get("pass") else 1
    if args.install:
        result = mgr.install(args.install)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
