"""Proof 3: a signed bundle verifies when intact and is rejected when corrupted or tampered.

Bundle = files + manifest.json (format, and for each file its path, byte count and sha256)
+ manifest.sig (Ed25519 signature over the exact bytes of manifest.json).

Signing uses the OpenSSL command-line tool (Ed25519 via `openssl pkeyutl -rawin`). The Python
`cryptography` package is NOT installed on this machine, so it is not used; no crypto is
hand-written here. Throwaway keys are generated fresh into the work folder each run.

Cases:
  A  intact bundle                                   must be ACCEPTED
  B  one byte flipped in a bundle file               must be REJECTED (sha256 mismatch)
  C  same byte flip, manifest hash edited to match   must be REJECTED (signature check fails)
  D  manifest edited (one hash changed), no file change   must be REJECTED (signature check fails)
  E  manifest edited and re-signed with a different,
     attacker-held key                               must be REJECTED (not the trusted key)

Run:  python3 -B safety/signed_bundle_proof.py
Output saved to: results/safety/signed_bundle_proof.txt
Work folder (throwaway keys, bundles): $SAFETY_WORKDIR, else a fresh temp folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import BLOCKED, FAIL, PASS, REPO, Report  # noqa: E402

NAME = "signed_bundle_proof"
CMD = "python3 -B safety/signed_bundle_proof.py"
BUNDLE_FILES = [  # read-only sources from the repo, copied into the bundle
    "demo/catalogue.py",
    "demo/tools.py",
    "demo/render.py",
    "demo/pipeline.py",
    "results/summary.csv",
]
MANIFEST, SIG = "manifest.json", "manifest.sig"


def sh(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120, **kw)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def make_key(key_dir: str, name: str) -> tuple[str, str]:
    os.makedirs(key_dir, exist_ok=True)
    priv = os.path.join(key_dir, f"{name}_ed25519.pem")
    pub = os.path.join(key_dir, f"{name}_ed25519_pub.pem")
    sh(["openssl", "genpkey", "-algorithm", "ED25519", "-out", priv], check=True)
    sh(["openssl", "pkey", "-in", priv, "-pubout", "-out", pub], check=True)
    return priv, pub


def sign(priv: str, path: str, sig_path: str) -> None:
    sh(["openssl", "pkeyutl", "-sign", "-inkey", priv, "-rawin", "-in", path, "-out", sig_path],
       check=True)


def sig_ok(pub: str, manifest_path: str, sig_path: str) -> bool:
    if not os.path.exists(sig_path):
        return False
    r = sh(["openssl", "pkeyutl", "-verify", "-pubin", "-inkey", pub, "-rawin",
            "-in", manifest_path, "-sigfile", sig_path])
    return r.returncode == 0


def build_bundle(out_dir: str, priv: str) -> dict:
    """Copy the bundle files, write manifest.json with sha256 per file, sign the manifest."""
    os.makedirs(out_dir)
    entries = []
    for rel in BUNDLE_FILES:
        dst = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(REPO, rel), dst)
        entries.append({"path": rel, "bytes": os.path.getsize(dst), "sha256": sha256_file(dst)})
    manifest = {"format": "vgpt-signed-bundle/1", "files": entries}
    mpath = os.path.join(out_dir, MANIFEST)
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    sign(priv, mpath, os.path.join(out_dir, SIG))
    return manifest


def verify(bundle_dir: str, pub: str) -> tuple[bool, list[str]]:
    """Return (accepted, reasons). Every check runs, so all problems are listed."""
    reasons: list[str] = []
    mpath = os.path.join(bundle_dir, MANIFEST)
    if not os.path.exists(mpath):
        return False, ["manifest.json missing"]
    if not sig_ok(pub, mpath, os.path.join(bundle_dir, SIG)):
        reasons.append("signature check failed for manifest.json under the trusted key")
    try:
        with open(mpath, encoding="utf-8") as fh:
            manifest = json.load(fh)
        entries = manifest["files"]
    except (ValueError, KeyError, TypeError) as exc:
        return False, reasons + [f"manifest unreadable: {exc}"]
    listed = set()
    for e in entries:
        rel = e["path"]
        listed.add(rel)
        if os.path.isabs(rel) or ".." in rel.split("/"):
            reasons.append(f"unsafe path in manifest: {rel}")
            continue
        p = os.path.join(bundle_dir, rel)
        if not os.path.isfile(p):
            reasons.append(f"missing file: {rel}")
        elif sha256_file(p) != e["sha256"]:
            reasons.append(f"sha256 mismatch: {rel}")
    for root, _dirs, files in os.walk(bundle_dir):
        for name in files:
            rel = os.path.relpath(os.path.join(root, name), bundle_dir)
            if rel not in listed and rel not in (MANIFEST, SIG):
                reasons.append(f"file not in manifest: {rel}")
    return not reasons, reasons


def copy_bundle(src: str, dst: str) -> str:
    shutil.copytree(src, dst)
    return dst


def flip_one_byte(path: str) -> tuple[int, int, int]:
    with open(path, "rb") as fh:
        data = bytearray(fh.read())
    i = len(data) // 2
    before = data[i]
    data[i] ^= 0x01
    with open(path, "wb") as fh:
        fh.write(data)
    return i, before, data[i]


def main() -> int:
    rep = Report(NAME, "Proof 3: signed bundle accepted when intact, rejected when corrupted", CMD)
    if not shutil.which("openssl"):
        rep.line("BLOCKED: openssl is not installed.")
        return rep.finish(BLOCKED, "openssl missing")
    ver = sh(["openssl", "version"]).stdout.strip()
    rep.line(f"signing tool: {ver} (Ed25519 via pkeyutl -rawin)")
    try:
        import cryptography  # noqa: F401
        rep.line("python cryptography package: present (not used by this proof)")
    except ImportError:
        rep.line("python cryptography package: NOT INSTALLED on this interpreter; "
                 "OpenSSL CLI used instead")
    rep.line("")

    workdir = os.environ.get("SAFETY_WORKDIR") or tempfile.mkdtemp(prefix="safety-")
    work = os.path.join(workdir, "signed-bundle")
    if os.path.exists(work):
        shutil.rmtree(work)
    os.makedirs(work)
    keys = os.path.join(work, "keys")
    trusted_priv, trusted_pub = make_key(keys, "trusted_test")
    attacker_priv, _attacker_pub = make_key(keys, "attacker_test")
    rep.line("throwaway keys generated into the work folder, never committed:")
    rep.line(f"  trusted public key: {trusted_pub}")
    rep.line("bundle files (read-only sources copied in):")
    for rel in BUNDLE_FILES:
        rep.line(f"  {rel}  ({os.path.getsize(os.path.join(REPO, rel))} bytes)")
    rep.line("")

    base = os.path.join(work, "bundle_base")
    build_bundle(base, trusted_priv)
    rep.line("built bundle_base: manifest.json + manifest.sig written.")
    rep.line("")

    rows = []  # (case, expected, accepted, reasons, note)

    accepted, reasons = verify(base, trusted_pub)
    rows.append(("A intact bundle", "ACCEPT", accepted, reasons, ""))

    b = copy_bundle(base, os.path.join(work, "case_B_flip"))
    target = os.path.join(b, "demo", "tools.py")
    i, old, new = flip_one_byte(target)
    accepted, reasons = verify(b, trusted_pub)
    rows.append(("B one byte flipped in a file", "REJECT", accepted, reasons,
                 f"demo/tools.py byte {i}: 0x{old:02x} -> 0x{new:02x}"))

    c = copy_bundle(base, os.path.join(work, "case_C_flip_rehash"))
    target = os.path.join(c, "demo", "tools.py")
    i, old, new = flip_one_byte(target)
    mpath = os.path.join(c, MANIFEST)
    with open(mpath, encoding="utf-8") as fh:
        m = json.load(fh)
    for e in m["files"]:
        if e["path"] == "demo/tools.py":
            e["sha256"] = sha256_file(target)
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=2, sort_keys=True)
        fh.write("\n")
    accepted, reasons = verify(c, trusted_pub)
    rows.append(("C flip + manifest hash edited to match", "REJECT", accepted, reasons,
                 "manifest.sig not redone"))

    d = copy_bundle(base, os.path.join(work, "case_D_manifest_edit"))
    mpath = os.path.join(d, MANIFEST)
    with open(mpath, encoding="utf-8") as fh:
        m = json.load(fh)
    m["files"][0]["sha256"] = "0" * 64
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=2, sort_keys=True)
        fh.write("\n")
    accepted, reasons = verify(d, trusted_pub)
    rows.append(("D manifest tampered, files untouched", "REJECT", accepted, reasons,
                 f"{m['files'][0]['path']} hash replaced"))

    e_dir = copy_bundle(base, os.path.join(work, "case_E_attacker_resign"))
    mpath = os.path.join(e_dir, MANIFEST)
    with open(mpath, encoding="utf-8") as fh:
        m = json.load(fh)
    m["files"].append({"path": "demo/evil.py", "bytes": 1, "sha256": "f" * 64})
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=2, sort_keys=True)
        fh.write("\n")
    sign(attacker_priv, mpath, os.path.join(e_dir, SIG))
    accepted, reasons = verify(e_dir, trusted_pub)
    rows.append(("E manifest edited, re-signed by attacker key", "REJECT", accepted, reasons,
                 "extra entry demo/evil.py added"))

    rep.line("== results ==")
    rep.line(f"{'case':<46}{'expected':<10}{'observed':<10}reasons")
    all_ok = True
    for case, expected, accepted, reasons, note in rows:
        observed = "ACCEPT" if accepted else "REJECT"
        ok = observed == expected
        all_ok = all_ok and ok
        rep.line(f"{case:<46}{expected:<10}{observed:<10}{'; '.join(reasons) or '-'}")
        if note:
            rep.line(f"{'':<46}note: {note}")
        rep.line(f"{'':<46}{'as expected' if ok else 'UNEXPECTED'}")
    rep.line("")
    if all_ok:
        return rep.finish(PASS, "intact bundle accepted; flipped byte, edited manifest and "
                                "attacker re-signed manifest all rejected")
    return rep.finish(FAIL, "at least one case did not match its expected outcome")


if __name__ == "__main__":
    sys.exit(main())
