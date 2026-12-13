"""Cockpit: badge derivation (contract and fallbacks), Pi 5 HUD over fake /proc, /sys and cgroup trees,
and the /api/hud + /api/ask cockpit wiring on the real server."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path

from demo import hud, server
from demo.tests import helpers


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


class DeriveBadgesTests(unittest.TestCase):
    def test_contract_fast_path_with_measured_ms(self):
        b = hud.derive_badges({"layer": "L3_fast_path", "timings": {"total_ms": 2.7},
                               "safety_status": {"kind": "grounded", "reason": None}})
        self.assertEqual(b["path_kind"], "fast")
        self.assertEqual(b["path_label"], "L3 Fast-Path CPU")
        self.assertEqual(b["path_ms"], 2.7)
        self.assertEqual(b["safety_kind"], "grounded")
        self.assertEqual(b["safety_label"], "GROUNDED ANSWER")
        self.assertIsNone(b["safety_reason"])

    def test_contract_llm_path_clarify_with_typed_reason(self):
        b = hud.derive_badges({"layer": "L0_L2_llm", "timings": {"total_ms": 1412.0},
                               "safety_status": {"kind": "clarify", "reason": "ambiguous_window"}})
        self.assertEqual(b["path_kind"], "llm")
        self.assertEqual(b["path_label"], "L0-L2 Local LLM")
        self.assertEqual(b["path_ms"], 1412.0)
        self.assertEqual(b["safety_kind"], "clarify")
        self.assertEqual(b["safety_label"], "CLARIFY: ambiguous window")
        self.assertEqual(b["safety_reason"], "ambiguous_window")

    def test_contract_abstain_and_rules_layer(self):
        b = hud.derive_badges({"layer": "rules", "timings": {"total_ms": 9.0},
                               "safety_status": {"kind": "abstain", "reason": "out_of_scope"}})
        self.assertEqual((b["path_kind"], b["safety_kind"]), ("rules", "abstain"))
        self.assertEqual(b["safety_label"], "ABSTAIN: out of scope")
        self.assertEqual(b["path_label"], "Rules path (no LLM)")

    def test_contract_wins_over_fallback_fields(self):
        b = hud.derive_badges({"layer": "L3_fast_path", "mode": "model", "path": {"kind": "model"},
                               "safety_status": {"kind": "abstain", "reason": "x"}})
        self.assertEqual(b["path_kind"], "fast")
        self.assertEqual(b["safety_kind"], "abstain")

    def test_fallback_model_answer_is_llm_and_grounded(self):
        b = hud.derive_badges({"mode": "model", "path": {"kind": "model"}, "timings": {"total_ms": 1300.0}})
        self.assertEqual((b["path_kind"], b["safety_kind"]), ("llm", "grounded"))
        self.assertEqual(b["path_ms"], 1300.0)

    def test_fallback_rules_fallback_is_rules_and_grounded(self):
        b = hud.derive_badges({"mode": "rules_fallback", "path": {"kind": "rules", "model_fallback": "bad"},
                               "timings": {"total_ms": 4.0}})
        self.assertEqual((b["path_kind"], b["safety_kind"]), ("rules", "grounded"))

    def test_fallback_clarify_and_abstain_carry_path_reason(self):
        c = hud.derive_badges({"mode": "clarify", "path": {"kind": "model_clarify", "reason": "no window"}})
        self.assertEqual((c["path_kind"], c["safety_kind"], c["safety_reason"]), ("llm", "clarify", "no window"))
        a = hud.derive_badges({"mode": "abstain", "path": {"kind": "model_abstain", "reason": "out of scope"}})
        self.assertEqual((a["safety_kind"], a["safety_label"]), ("abstain", "ABSTAIN: out of scope"))

    def test_fallback_refused_injection_is_abstain_other_refusal_is_clarify(self):
        inj = hud.derive_badges({"mode": "refused", "reason": "prompt_injection_blocked", "path": {}})
        self.assertEqual((inj["safety_kind"], inj["safety_reason"]), ("abstain", "prompt_injection_blocked"))
        other = hud.derive_badges({"mode": "refused", "path": {"kind": "model_refused", "reason": "unclear unit"}})
        self.assertEqual((other["safety_kind"], other["path_kind"]), ("clarify", "llm"))

    def test_rules_only_status_fallback(self):
        ok = hud.derive_badges({"status": "ok", "path": {"kind": "rules"}})
        self.assertEqual((ok["path_kind"], ok["safety_kind"]), ("rules", "grounded"))
        amb = hud.derive_badges({"status": "ambiguous", "path": {"kind": "rules"}})
        self.assertEqual((amb["safety_kind"], amb["safety_label"]), ("clarify", "CLARIFY: ambiguous"))
        uns = hud.derive_badges({"status": "unsupported", "path": {"kind": "rules"}})
        self.assertEqual((uns["safety_kind"], uns["safety_label"]), ("abstain", "ABSTAIN: unsupported"))
        gone = hud.derive_badges({"status": "outside_retention", "path": {"kind": "rules"}})
        self.assertEqual((gone["safety_kind"], gone["safety_reason"]), ("abstain", "outside_retention"))

    def test_fast_path_marker_in_fallback(self):
        b = hud.derive_badges({"mode": "rules_fallback", "path": {"kind": "rules", "fast_path": "single_mention"}})
        self.assertEqual(b["path_kind"], "fast")

    def test_empty_result_has_no_invented_values(self):
        b = hud.derive_badges({})
        self.assertEqual(b["path_kind"], "rules")
        self.assertIsNone(b["path_ms"])
        self.assertIsNone(b["safety_kind"])
        self.assertEqual(b["safety_label"], "NO SAFETY STATUS")

    def test_router_latency_used_when_total_missing(self):
        b = hud.derive_badges({"layer": "L3_fast_path", "router": {"latency_ms": 0.4}})
        self.assertEqual(b["path_ms"], 0.4)


class FakeTree:
    """Builds a /proc, /sys and cgroup v2 tree under a temporary directory."""

    def __init__(self, root: Path):
        self.proc = root / "proc"
        self.sys = root / "sys"
        self.cg = root / "cgroup"
        self.proc.mkdir()
        self.sys.mkdir()
        self.cg.mkdir()

    def process(self, pid: int, comm: str, cmdline: str = "", rss_kb: int | None = None, cgroup: str | None = None):
        d = self.proc / str(pid)
        _write(d / "comm", comm + "\n")
        _write(d / "cmdline", cmdline)
        if rss_kb is not None:
            _write(d / "status", f"Name:\t{comm}\nVmRSS:\t  {rss_kb} kB\nVmSize:\t 9999 kB\n")
        if cgroup is not None:
            _write(d / "cgroup", f"0::{cgroup}\n")
        return d

    def cgroup_dir(self, rel: str, current: str | None, maximum: str | None):
        d = self.cg / rel.lstrip("/")
        if current is not None:
            _write(d / "memory.current", current + "\n")
        if maximum is not None:
            _write(d / "memory.max", maximum + "\n")
        return d

    def cpufreq(self, khz: str):
        _write(self.sys / "devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", khz + "\n")

    def thermal(self, milli: str):
        _write(self.sys / "class/thermal/thermal_zone0/temp", milli + "\n")


def _fake_run(stdout: str, returncode: int = 0):
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, returncode, stdout=stdout, stderr="")

    run.calls = calls
    return run


def _raising_run(argv, **kwargs):
    raise FileNotFoundError("vcgencmd")


class ReadHudTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.t = FakeTree(Path(self._tmp.name))

    def _populated(self):
        t = self.t
        # wrapper shell (lower pid, cmdline mentions llama-server) must never be picked
        t.process(100, "bash", cmdline="bash\0-c\0llama-server --model x.gguf\0",
                  rss_kb=4096, cgroup="/user.slice/wrapper.scope")
        t.process(200, "llama-server", cmdline="llama-server\0--model\0x.gguf\0",
                  rss_kb=1_572_864, cgroup="/system.slice/vgpt.scope")
        t.cgroup_dir("/system.slice/vgpt.scope", current="1073741824", maximum="2147483648")
        t.cgroup_dir("/user.slice/wrapper.scope", current="5242880000", maximum="max")
        t.cpufreq("1800000")
        t.thermal("52300")
        return t

    def test_populated_tree_reads_each_field(self):
        t = self._populated()
        out = hud.read_hud(proc_root=t.proc, sys_root=t.sys, cgroup_root=t.cg, run=_fake_run("throttled=0x0\n"))
        self.assertEqual(out["llama_rss_mib"], 1536.0)  # 1572864 kB, the wrapper's 4 MiB is ignored
        self.assertEqual(out["cgroup_mem_current_mib"], 1024.0)  # the llama-server cgroup, not the wrapper's
        self.assertEqual(out["cgroup_mem_max_mib"], 2048.0)
        self.assertFalse(out["cgroup_uncapped"])
        self.assertEqual(out["cpu_mhz"], 1800)
        self.assertEqual(out["throttled"], "0x0")
        self.assertEqual(out["temp_c"], 52.3)
        self.assertIsInstance(out["ts"], float)

    def test_memory_max_unlimited_reports_cap_and_flags_it(self):
        t = self.t
        t.process(200, "llama-server", rss_kb=2048, cgroup="/system.slice/vgpt.scope")
        t.cgroup_dir("/system.slice/vgpt.scope", current="524288000", maximum="max")
        out = hud.read_hud(proc_root=t.proc, sys_root=t.sys, cgroup_root=t.cg, mem_cap_mib=2048,
                           run=_fake_run("throttled=0x0\n"))
        self.assertEqual(out["cgroup_mem_max_mib"], 2048)
        self.assertTrue(out["cgroup_uncapped"])
        self.assertEqual(out["cgroup_mem_current_mib"], 500.0)

    def test_wrapper_only_means_no_llama_metrics(self):
        t = self.t
        t.process(100, "bash", cmdline="bash\0llama-server\0", rss_kb=4096, cgroup="/user.slice/w.scope")
        t.cgroup_dir("/user.slice/w.scope", current="1048576", maximum="2147483648")
        out = hud.read_hud(proc_root=t.proc, sys_root=t.sys, cgroup_root=t.cg, run=_fake_run("throttled=0x0\n"))
        self.assertIsNone(out["llama_rss_mib"])
        self.assertIsNone(out["cgroup_mem_current_mib"])
        self.assertIsNone(out["cgroup_mem_max_mib"])

    def test_vcgencmd_nonzero_exit_is_none(self):
        self.t.cpufreq("600000")
        out = hud.read_hud(proc_root=self.t.proc, sys_root=self.t.sys, cgroup_root=self.t.cg,
                           run=_fake_run("", returncode=1))
        self.assertIsNone(out["throttled"])
        self.assertEqual(out["cpu_mhz"], 600)

    def test_vcgencmd_output_is_parsed_from_throttled_line(self):
        run = _fake_run("throttled=0x50005\n")
        out = hud.read_hud(proc_root=self.t.proc, sys_root=self.t.sys, cgroup_root=self.t.cg, run=run)
        self.assertEqual(out["throttled"], "0x50005")
        self.assertEqual(run.calls[0], ["vcgencmd", "get_throttled"])

    def test_empty_roots_return_nones(self):
        out = hud.read_hud(proc_root=self.t.proc, sys_root=self.t.sys, cgroup_root=self.t.cg,
                           run=_raising_run)
        for key in ("llama_rss_mib", "cgroup_mem_current_mib", "cgroup_mem_max_mib", "cgroup_uncapped",
                    "cpu_mhz", "throttled", "temp_c"):
            self.assertIsNone(out[key], key)
        self.assertIsInstance(out["ts"], float)

    def test_missing_roots_return_nones(self):
        missing = Path(self.t.proc) / "does-not-exist"
        out = hud.read_hud(proc_root=missing, sys_root=missing, cgroup_root=missing, run=_raising_run)
        self.assertIsNone(out["llama_rss_mib"])
        self.assertIsNone(out["cpu_mhz"])
        self.assertIsNone(out["temp_c"])
        self.assertIsNone(out["throttled"])

    def test_default_run_on_host_without_vcgencmd_is_none(self):
        # real subprocess.run; on hosts without vcgencmd this is a FileNotFoundError, which must map to None
        out = hud.read_hud(proc_root=self.t.proc, sys_root=self.t.sys, cgroup_root=self.t.cg)
        if not any(os.access(os.path.join(p, "vcgencmd"), os.X_OK) for p in os.environ.get("PATH", "").split(os.pathsep)):
            self.assertIsNone(out["throttled"])

    def test_non_numeric_sources_are_none(self):
        _write(self.t.sys / "devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", "n/a\n")
        _write(self.t.sys / "class/thermal/thermal_zone0/temp", "hot\n")
        out = hud.read_hud(proc_root=self.t.proc, sys_root=self.t.sys, cgroup_root=self.t.cg, run=_raising_run)
        self.assertIsNone(out["cpu_mhz"])
        self.assertIsNone(out["temp_c"])


class CockpitServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.db = helpers.demo_db()
        cls.httpd = server.make_server(cls.db, None, port=0, enable_live=False)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        helpers.cleanup()

    def request(self, method, path, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        headers = {"Host": f"127.0.0.1:{self.port}"}
        data = None
        if method == "POST":
            headers["Origin"] = f"http://127.0.0.1:{self.port}"
            headers["Content-Type"] = "application/json"
            data = json.dumps(body).encode("utf-8")
            headers["Content-Length"] = str(len(data))
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp.status, raw

    def test_api_hud_returns_read_hud_keys_and_latency_field(self):
        status, raw = self.request("GET", "/api/hud")
        self.assertEqual(status, 200)
        data = json.loads(raw)
        for key in ("ts", "llama_rss_mib", "cgroup_mem_current_mib", "cgroup_mem_max_mib",
                    "cpu_mhz", "throttled", "temp_c", "last_latency_ms"):
            self.assertIn(key, data)

    def test_ask_carries_cockpit_badges(self):
        status, raw = self.request("POST", "/api/ask", {
            "question": "What was the daily average battery temperature between 2026-10-03 and 2026-10-07?",
            "vehicle": "synthetic"})
        self.assertEqual(status, 200)
        data = json.loads(raw)
        cockpit = data["cockpit"]
        self.assertIn(cockpit["path_kind"], ("fast", "llm", "rules"))
        self.assertIn(cockpit["safety_kind"], ("grounded", "clarify", "abstain"))
        self.assertTrue(cockpit["safety_label"])
        _, hud_raw = self.request("GET", "/api/hud")
        self.assertEqual(json.loads(hud_raw)["last_latency_ms"], cockpit["path_ms"])

    def test_page_has_cockpit_markup_and_offline_script(self):
        status, raw = self.request("GET", "/")
        html = raw.decode("utf-8")
        self.assertEqual(status, 200)
        for token in ('id="cp-path"', 'id="cp-safety"', 'id="hud-ram"', 'id="hud-thr"', 'src="/js/cockpit.js"'):
            self.assertIn(token, html)
        status, _ = self.request("GET", "/js/cockpit.js")
        self.assertEqual(status, 200)


if __name__ == "__main__":
    unittest.main()
