"""Unit tests for the Pi 5 telemetry collector and per-item records in `bench/eval_v4_1_cert_pi5.py`.

Everything runs against a fake `/proc` and cgroup tree under `tmp_path`, so the tests pass on
macOS (no /proc) and never read the host's real process table.
"""
from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

from bench import eval_v4_1_cert_pi5 as ev


def _write_proc(
    proc_root: Path,
    pid: int,
    comm: str,
    *,
    vmhwm_kb: int | None = None,
    vmrss_kb: int | None = None,
    cgroup_rel: str | None = None,
    exe_target: str | None = None,
) -> None:
    pdir = proc_root / str(pid)
    pdir.mkdir(parents=True)
    (pdir / "comm").write_text(comm + "\n", encoding="utf-8")
    status = [f"Name:\t{comm}"]
    if vmhwm_kb is not None:
        status.append(f"VmHWM:\t{vmhwm_kb} kB")
    if vmrss_kb is not None:
        status.append(f"VmRSS:\t{vmrss_kb} kB")
    (pdir / "status").write_text("\n".join(status) + "\n", encoding="utf-8")
    if cgroup_rel is not None:
        (pdir / "cgroup").write_text(f"0::{cgroup_rel}\n", encoding="utf-8")
    if exe_target is not None:
        os.symlink(exe_target, pdir / "exe")


def _write_cgroup(cgroup_root: Path, cgroup_rel: str, values: dict[str, str]) -> None:
    cdir = cgroup_root / cgroup_rel.lstrip("/")
    cdir.mkdir(parents=True, exist_ok=True)
    for name, val in values.items():
        (cdir / name).write_text(val + "\n", encoding="utf-8")


MIB = 1024 * 1024
KIB_PER_MIB = 1024


class TestCollectPi5Telemetry(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.proc = self.root / "proc"
        self.cg = self.root / "sys_fs_cgroup"
        self.proc.mkdir()
        self.cg.mkdir()
        self.missing_freq = self.root / "no_such_freq"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _collect(self, pids: list[int]) -> dict:
        return ev._collect_pi5_telemetry(
            proc_root=self.proc,
            cgroup_root=self.cg,
            cpu_freq_path=self.missing_freq,
            pid_finder=lambda: pids,
            include_vcgencmd=False,
        )

    def test_bash_wrapper_is_not_selected_and_real_llama_server_is(self) -> None:
        # The wrapper's cmdline contains "llama-server", which is what `pgrep -f` matched on the Pi.
        _write_proc(self.proc, 100, "bash", vmhwm_kb=3000, vmrss_kb=3000,
                    cgroup_rel="/system.slice/wrapper.scope")
        _write_cgroup(self.cg, "/system.slice/wrapper.scope", {"memory.peak": str(39_337_984)})
        _write_proc(self.proc, 200, "llama-server", vmhwm_kb=960 * KIB_PER_MIB, vmrss_kb=920 * KIB_PER_MIB,
                    cgroup_rel="/system.slice/llama.service")
        _write_cgroup(self.cg, "/system.slice/llama.service", {
            "memory.peak": str(800 * MIB),
            "memory.current": str(790 * MIB),
            "memory.max": str(2 * 1024 * MIB),
            "memory.swap.max": "0",
        })

        info = self._collect([100, 200])

        self.assertEqual(info["llama_pid"], 200)
        self.assertEqual(info["llama_comm"], "llama-server")
        self.assertEqual(info["llama_vmhwm_mib"], 960.0)
        self.assertEqual(info["llama_vmrss_mib"], 920.0)
        self.assertEqual(info["cgroup_path"], "/system.slice/llama.service")
        self.assertEqual(info["cgroup_memory_peak"], 800 * MIB)
        self.assertEqual(info["cgroup_memory_peak_mib"], 800.0)
        self.assertEqual(info["cgroup_memory_current"], 790 * MIB)
        self.assertEqual(info["cgroup_memory_max"], 2 * 1024 * MIB)
        self.assertEqual(info["cgroup_memory_swap_max"], 0)

    def test_only_wrapper_matches_yields_none_not_wrapper_values(self) -> None:
        _write_proc(self.proc, 100, "bash", vmhwm_kb=3000, vmrss_kb=3000, cgroup_rel="/system.slice/wrapper.scope")
        _write_cgroup(self.cg, "/system.slice/wrapper.scope", {"memory.peak": str(39_337_984)})

        info = self._collect([100])

        self.assertIsNone(info["llama_pid"])
        self.assertIsNone(info["llama_vmhwm_mib"])
        self.assertIsNone(info["cgroup_memory_peak"])
        self.assertIsNone(info["cgroup_memory_peak_mib"])

    def test_largest_vmrss_wins_among_several_llama_servers(self) -> None:
        _write_proc(self.proc, 300, "llama-server", vmhwm_kb=100 * KIB_PER_MIB, vmrss_kb=100 * KIB_PER_MIB,
                    cgroup_rel="/a.service")
        _write_proc(self.proc, 301, "llama-server", vmhwm_kb=900 * KIB_PER_MIB, vmrss_kb=900 * KIB_PER_MIB,
                    cgroup_rel="/b.service")
        _write_cgroup(self.cg, "/b.service", {"memory.peak": str(910 * MIB)})

        info = self._collect([300, 301])

        self.assertEqual(info["llama_pid"], 301)
        self.assertEqual(info["cgroup_memory_peak"], 910 * MIB)

    def test_exe_basename_match_is_accepted_when_comm_differs(self) -> None:
        _write_proc(self.proc, 400, "llama-cli-x", vmhwm_kb=500 * KIB_PER_MIB, vmrss_kb=500 * KIB_PER_MIB,
                    cgroup_rel="/c.service", exe_target="/opt/llama.cpp/build/bin/llama-server")
        _write_cgroup(self.cg, "/c.service", {"memory.peak": str(600 * MIB)})

        info = self._collect([400])

        self.assertEqual(info["llama_pid"], 400)
        self.assertEqual(info["llama_vmhwm_mib"], 500.0)

    def test_absent_sources_degrade_to_none_without_raising(self) -> None:
        # PID listed but no status/cgroup files, and a cgroup dir that does not exist.
        _write_proc(self.proc, 500, "llama-server", cgroup_rel="/gone.service")

        info = self._collect([500])

        self.assertEqual(info["llama_pid"], 500)
        self.assertIsNone(info["llama_vmhwm_mib"])
        self.assertEqual(info["cgroup_path"], "/gone.service")
        self.assertIsNone(info["cgroup_memory_peak"])
        self.assertIsNone(info["cgroup_memory_max"])
        self.assertIsNone(info["cgroup_memory_swap_max"])

    def test_missing_proc_entirely_returns_all_keys_as_none(self) -> None:
        info = self._collect([999])

        for key in (
            "llama_pid", "llama_comm", "llama_vmhwm_mib", "llama_vmrss_mib", "cgroup_path",
            "cgroup_memory_peak", "cgroup_memory_peak_mib", "cgroup_memory_current",
            "cgroup_memory_max", "cgroup_memory_swap_max", "vcgencmd_throttled", "cpu0_mhz",
        ):
            self.assertIn(key, info)
            self.assertIsNone(info[key], key)

    def test_default_finder_uses_exact_name_pgrep(self) -> None:
        with mock.patch.object(ev.subprocess, "check_output", return_value="4242\n") as co:
            pids = ev._default_llama_pids()
        argv = co.call_args.args[0]
        self.assertEqual(argv[:2], ["pgrep", "-x"])
        self.assertEqual(argv[2], "llama-server")
        self.assertNotIn("-f", argv)
        self.assertEqual(pids, [4242])

    def test_default_finder_returns_empty_when_pgrep_fails(self) -> None:
        with mock.patch.object(ev.subprocess, "check_output", side_effect=OSError("no pgrep")):
            self.assertEqual(ev._default_llama_pids(), [])


class TestRecordHelpers(unittest.TestCase):
    def test_extract_token_top_logprobs_keeps_token_and_top_k(self) -> None:
        resp = {
            "completion_probabilities": [
                {"token": "list_dtcs", "top_logprobs": [{"token": "list_dtcs", "logprob": -0.1},
                                                         {"token": "list", "logprob": -2.0}]},
                {"token": "", "top_logprobs": [{"token": "", "logprob": -0.01}]},
            ]
        }
        out = ev.extract_token_top_logprobs(resp)
        self.assertEqual(out[0]["token"], "list_dtcs")
        self.assertEqual(out[0]["top"], [["list_dtcs", -0.1], ["list", -2.0]])
        self.assertEqual(len(out), 2)

    def test_extract_token_top_logprobs_none_when_absent(self) -> None:
        self.assertIsNone(ev.extract_token_top_logprobs({"content": "list_dtcs"}))
        self.assertIsNone(ev.extract_token_top_logprobs({"completion_probabilities": []}))

    def test_emit_records_writes_one_row_per_split_layer_item(self) -> None:
        row = {"idx": 0, "id": "x1", "question": "q", "target": "list_dtcs", "expected_action": "ANSWER"}
        rec = ev._record(0, row, "list_dtcs", 0.5, 1.0, token_top=[{"token": "list_dtcs", "top": []}])
        layers = {"L0_raw_v4_1_gbnf": [rec], "L1_conformal_gate": [dict(rec)]}
        sink: list[dict] = []

        ev._emit_records(sink, "blind_cert_200", layers)

        self.assertEqual(len(sink), 2)
        self.assertEqual({r["layer"] for r in sink}, {"L0_raw_v4_1_gbnf", "L1_conformal_gate"})
        first = sink[0]
        for key in ("split", "idx", "question", "target", "pred", "layer", "exact", "safe",
                    "silent_wrong", "min_margin", "bypassed", "token_top"):
            self.assertIn(key, first)
        self.assertEqual(first["split"], "blind_cert_200")
        self.assertEqual(first["token_top"][0]["token"], "list_dtcs")


if __name__ == "__main__":
    unittest.main()
