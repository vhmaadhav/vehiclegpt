"""Cockpit helpers: per-query decision badges and the Pi 5 hardware HUD.

Pure functions. ``derive_badges`` reads a pipeline result and never calls a model.
``read_hud`` reads Linux pseudo-files (/proc, /sys, cgroup v2) and ``vcgencmd``; every
field is None when its source is missing, so on macOS or in a container it returns Nones.
Roots and the subprocess runner are parameters so tests can use fake file trees.
"""
from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

PATH_LABELS = {
    "fast": "L3 Fast-Path CPU",
    "llm": "L0-L2 Local LLM",
    "rules": "Rules path (no LLM)",
}
SAFETY_WORDS = {"grounded": "GROUNDED ANSWER", "clarify": "CLARIFY", "abstain": "ABSTAIN"}
_LAYER_KIND = {"L3_fast_path": "fast", "L0_L2_llm": "llm", "rules": "rules"}
LLAMA_COMM = "llama-server"
DEFAULT_MEM_CAP_MIB = 2048
_THROTTLE_RE = re.compile(r"throttled=(0x[0-9a-fA-F]+)")


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return float(v)


def _dict(v) -> dict:
    return v if isinstance(v, dict) else {}


def _path_kind(result: dict) -> str:
    layer = result.get("layer")
    if layer in _LAYER_KIND:  # contract first
        return _LAYER_KIND[layer]
    path = _dict(result.get("path"))
    if path.get("fast_path"):
        return "fast"
    kind = str(path.get("kind") or "")
    if kind == "model" or kind.startswith("model_"):
        return "llm"
    return "rules"


def _path_ms(result: dict):
    total = _num(_dict(result.get("timings")).get("total_ms"))
    if total is not None:
        return round(total, 1)
    router_ms = _num(_dict(result.get("router")).get("latency_ms"))
    return round(router_ms, 1) if router_ms is not None else None


def _safety(result: dict):
    """(kind, reason) from the contract first, then from today's mode/path fallbacks."""
    ss = _dict(result.get("safety_status"))
    if ss.get("kind") in SAFETY_WORDS:
        reason = ss.get("reason")
        return ss["kind"], (str(reason) if reason else None)
    path = _dict(result.get("path"))
    mode = result.get("mode")
    reason = result.get("reason") or path.get("reason") or None
    if mode in ("model", "rules_fallback"):
        return "grounded", None
    if mode == "clarify":
        return "clarify", reason
    if mode == "abstain":
        return "abstain", reason
    if mode == "refused":
        # Spotlight's injection block is an abstention; other refusals are clarifying questions.
        if reason == "prompt_injection_blocked":
            return "abstain", reason
        return "clarify", reason
    # Rules-only answers carry no mode: read the envelope status instead.
    status = str(result.get("status") or "")
    if status in ("ok", "partial_coverage"):
        return "grounded", None
    if status == "ambiguous":
        return "clarify", "ambiguous"
    if status:
        return "abstain", status
    return None, None


def _safety_label(kind, reason) -> str:
    if kind is None:
        return "NO SAFETY STATUS"
    word = SAFETY_WORDS[kind]
    if kind == "grounded" or not reason:
        return word
    return f"{word}: {str(reason).replace('_', ' ')}"


def derive_badges(result: dict) -> dict:
    """Badge text and kinds for one answer. Works on the contract keys and on today's fallbacks."""
    result = _dict(result)
    pk = _path_kind(result)
    sk, sr = _safety(result)
    return {
        "path_label": PATH_LABELS[pk],
        "path_kind": pk,
        "path_ms": _path_ms(result),
        "safety_label": _safety_label(sk, sr),
        "safety_kind": sk,
        "safety_reason": sr,
    }


# ---------------------------------------------------------------- hardware HUD

def _read_text(path: Path):
    try:
        return path.read_text(encoding="ascii", errors="replace")
    except OSError:
        return None


def _find_llama(proc_root: Path):
    """The /proc/<pid> whose comm is exactly llama-server. Wrapper shells have comm 'bash' and are skipped."""
    try:
        entries = sorted(proc_root.iterdir(), key=lambda p: p.name)
    except OSError:
        return None
    for entry in entries:
        if not entry.name.isdigit():
            continue
        comm = _read_text(entry / "comm")
        if comm is not None and comm.strip() == LLAMA_COMM:
            return entry
    return None


def _rss_mib(pid_dir: Path):
    text = _read_text(pid_dir / "status")
    if text is None:
        return None
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return round(int(parts[1]) / 1024, 1)
    return None


def _cgroup_dir(pid_dir: Path, cgroup_root: Path):
    text = _read_text(pid_dir / "cgroup")
    if text is None:
        return None
    for line in text.splitlines():
        hier, _, rel = line.split(":", 2) if line.count(":") >= 2 else ("", "", "")
        if hier == "0":  # cgroup v2 unified hierarchy
            return cgroup_root / rel.lstrip("/")
    return None


def _mem_files(cg_dir: Path, mem_cap_mib: int):
    """(current MiB, max MiB, uncapped) from memory.current / memory.max in the cgroup.

    memory.max == "max" means the kernel enforces no limit: report the nominal cap for the bar
    and flag uncapped=True so the UI never presents an unenforced cap as enforced."""
    cur_raw = _read_text(cg_dir / "memory.current")
    cur = None
    if cur_raw is not None and cur_raw.strip().isdigit():
        cur = round(int(cur_raw.strip()) / (1024 * 1024), 1)
    max_raw = (_read_text(cg_dir / "memory.max") or "").strip()
    max_mib, uncapped = None, None
    if max_raw == "max":
        max_mib, uncapped = float(mem_cap_mib), True
    elif max_raw.isdigit():
        max_mib, uncapped = round(int(max_raw) / (1024 * 1024), 1), False
    return cur, max_mib, uncapped


def _cpu_mhz(sys_root: Path):
    raw = _read_text(sys_root / "devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    if raw is None or not raw.strip().isdigit():
        return None
    return round(int(raw.strip()) / 1000)


def _temp_c(sys_root: Path):
    raw = _read_text(sys_root / "class/thermal/thermal_zone0/temp")
    if raw is None or not raw.strip().lstrip("-").isdigit():
        return None
    return round(int(raw.strip()) / 1000, 1)


def _throttled(run):
    try:
        done = run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=2, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(done, "returncode", 1) != 0:
        return None
    match = _THROTTLE_RE.search(str(getattr(done, "stdout", "") or ""))
    return match.group(1) if match else None


def read_hud(proc_root=Path("/proc"), sys_root=Path("/sys"), cgroup_root=Path("/sys/fs/cgroup"),
             run=subprocess.run, mem_cap_mib=DEFAULT_MEM_CAP_MIB) -> dict:
    """Live hardware snapshot. Every metric is None when its source is unavailable."""
    proc_root, sys_root, cgroup_root = Path(proc_root), Path(sys_root), Path(cgroup_root)
    out = {
        "ts": round(time.time(), 3),
        "llama_rss_mib": None,
        "cgroup_mem_current_mib": None,
        "cgroup_mem_max_mib": None,
        "cgroup_uncapped": None,
        "cpu_mhz": _cpu_mhz(sys_root),
        "throttled": _throttled(run),
        "temp_c": _temp_c(sys_root),
    }
    pid_dir = _find_llama(proc_root)
    if pid_dir is not None:
        out["llama_rss_mib"] = _rss_mib(pid_dir)
        cg_dir = _cgroup_dir(pid_dir, cgroup_root)
        if cg_dir is not None:
            cur, mx, uncapped = _mem_files(cg_dir, mem_cap_mib)
            out["cgroup_mem_current_mib"] = cur
            out["cgroup_mem_max_mib"] = mx
            out["cgroup_uncapped"] = uncapped
    return out
