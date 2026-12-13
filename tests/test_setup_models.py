"""Unit tests for scripts/setup_models.py and results/v4_prod/edge_envelope_live_repro.json."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import setup_models  # noqa: E402

REPRO_JSON = ROOT / "results" / "v4_prod" / "edge_envelope_live_repro.json"
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class TestAssetManifest(unittest.TestCase):
    def test_shipped_llm_manifest_matches_v4_1_report(self) -> None:
        v4_1_report = ROOT / "results" / "v4_prod" / "v4_1_narrative_rlvr_report.json"
        data = json.loads(v4_1_report.read_text(encoding="utf-8"))
        art = data["gguf_export"]["artifacts"]["Q4_0"]
        self.assertEqual(setup_models.SHIPPED_LLM_SHA256, art["sha256"])
        self.assertEqual(setup_models.SHIPPED_LLM_BYTES, art["bytes"])
        self.assertEqual(setup_models.HF_MODELS_REPO, data["hf_repo"])
        self.assertEqual(setup_models.LLAMA_CPP_PINNED_COMMIT, data["gguf_export"]["llama_cpp_pin"])
        self.assertTrue(setup_models.SHIPPED_LLM_SPEC.requires_hf_auth)
        self.assertTrue(setup_models.SHIPPED_LLM_SPEC.required_for_ship)

    def test_all_assets_have_valid_unique_metadata(self) -> None:
        ids: set[str] = set()
        paths: set[str] = set()
        for spec in setup_models.ALL_ASSETS:
            self.assertNotIn(spec.asset_id, ids)
            self.assertNotIn(spec.relative_path, paths)
            ids.add(spec.asset_id)
            paths.add(spec.relative_path)
            self.assertRegex(spec.sha256, HEX64_RE)
            self.assertGreater(spec.size_bytes, 0)
            self.assertTrue(spec.url.startswith("https://"))
            self.assertTrue(bool(spec.licence))
            manifest_d = spec.to_manifest_dict()
            self.assertEqual(manifest_d["sha256"], spec.sha256)
            self.assertEqual(manifest_d["bytes"], spec.size_bytes)

    def test_shipped_voice_groups_complete(self) -> None:
        groups = {s.group for s in setup_models.SHIPPED_VOICE_ASSETS}
        self.assertEqual(groups, {"voice_zipformer_asr", "voice_silero_vad", "voice_matcha_tts"})
        for spec in setup_models.SHIPPED_VOICE_ASSETS:
            self.assertFalse(spec.requires_hf_auth)


class TestSha256AndDownloadLogic(unittest.TestCase):
    def test_verify_asset_missing_verified_and_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.bin"
            payload = b"vehiclegpt-edge-asset-payload"
            good_sha = hashlib.sha256(payload).hexdigest()

            miss = setup_models.verify_asset(p, good_sha, len(payload))
            self.assertFalse(miss["exists"])
            self.assertFalse(miss["verified"])
            self.assertEqual(miss["status"], "missing")

            p.write_bytes(payload)
            ok = setup_models.verify_asset(p, good_sha, len(payload))
            self.assertTrue(ok["exists"])
            self.assertTrue(ok["verified"])
            self.assertEqual(ok["status"], "verified")
            self.assertEqual(ok["actual_sha256"], good_sha)
            self.assertEqual(ok["actual_bytes"], len(payload))

            no_hash = setup_models.verify_asset(p, good_sha, len(payload), verify_hash=False)
            self.assertEqual(no_hash["status"], "present_unverified")
            self.assertFalse(no_hash["verified"])

            bad = setup_models.verify_asset(p, "0" * 64, len(payload))
            self.assertTrue(bad["exists"])
            self.assertFalse(bad["verified"])
            self.assertEqual(bad["status"], "hash_mismatch")

    def test_download_idempotent_skip_makes_zero_network_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "already.bin"
            payload = b"cached-verified-bytes"
            sha = hashlib.sha256(payload).hexdigest()
            dest.write_bytes(payload)

            with mock.patch("urllib.request.urlopen", side_effect=AssertionError("must not hit network")):
                res = setup_models.download_file_verified(
                    "https://example.invalid/already.bin",
                    dest,
                    sha,
                    len(payload),
                )
            self.assertTrue(res["ok"])
            self.assertEqual(res["action"], "skipped_verified")

    def test_download_hash_mismatch_cleans_part_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "model.onnx"
            fake_resp = io.BytesIO(b"corrupted-stream")
            fake_resp.__enter__ = lambda s: s  # type: ignore[method-assign]
            fake_resp.__exit__ = lambda s, *a: None  # type: ignore[method-assign]

            with mock.patch("urllib.request.urlopen", return_value=fake_resp):
                res = setup_models.download_file_verified(
                    "https://example.invalid/model.onnx",
                    dest,
                    "a" * 64,
                )
            self.assertFalse(res["ok"])
            self.assertEqual(res["action"], "hash_mismatch")
            self.assertFalse(dest.exists())
            self.assertFalse(dest.with_name(dest.name + ".part").exists())

    def test_download_offline_error_returns_clean_dict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "offline.onnx"
            with mock.patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")):
                res = setup_models.download_file_verified(
                    "https://example.invalid/offline.onnx",
                    dest,
                    "b" * 64,
                )
            self.assertFalse(res["ok"])
            self.assertEqual(res["action"], "network_error")
            self.assertFalse(dest.exists())

    def test_download_llm_without_hf_token_strict_v4_1_gives_instructions_no_crash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(setup_models, "resolve_hf_token", return_value=(None, "none")):
                res = setup_models.download_llm(
                    Path(tmp),
                    allow_public_finetuned_fallback=False,
                    allow_public_base_fallback=False,
                )
            self.assertFalse(res["ok"])
            self.assertEqual(res["action"], "auth_or_network_required")
            self.assertFalse(res["shipped_v4_1_verified"])
            self.assertGreaterEqual(len(res["instructions"]), 2)

    def test_download_llm_auto_fallback_to_public_finetuned_repo_when_unauthenticated(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_ok = {
                "action": "downloaded_verified",
                "ok": True,
                "dest": str(Path(tmp) / setup_models.PUBLIC_FINETUNED_V3_LLM_SPEC.relative_path),
                "sha256": setup_models.PUBLIC_FINETUNED_V3_LLM_SPEC.sha256,
                "bytes": setup_models.PUBLIC_FINETUNED_V3_LLM_SPEC.size_bytes,
                "error": None,
            }
            with (
                mock.patch.object(setup_models, "resolve_hf_token", return_value=(None, "none")),
                mock.patch.object(setup_models, "download_file_verified", return_value=dict(fake_ok)) as m_dl,
            ):
                res = setup_models.download_llm(Path(tmp))
            self.assertTrue(res["ok"])
            self.assertEqual(res["variant"], "finetuned_v3_parent")
            self.assertFalse(res["shipped_v4_1_verified"])
            self.assertEqual(res["source_repo"], "monk4dunk/vehiclegpt-models")
            self.assertEqual(m_dl.call_count, 1)
            call_args = m_dl.call_args.args
            self.assertEqual(
                call_args[0],
                "https://huggingface.co/monk4dunk/vehiclegpt-models/resolve/main/qwen3-0.6b-v3/qwen3_06b_v3-Q4_0.gguf",
            )
            self.assertEqual(call_args[2], "cbe4e7b5188c5bb434f5d90214e7bfbb31c67e6339f8c8da10e95be7771a095b")
            self.assertEqual(call_args[3], 381_565_888)
            self.assertTrue(any("shipped_v4_1_verified=False" in ln for ln in res["instructions"]))


class TestCheckJsonCli(unittest.TestCase):
    def test_cli_check_json_empty_dir_offline_safe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            canary_secret = "hf_CANARYSECRET1234567890"
            env["HF_TOKEN"] = canary_secret
            env.pop("HUGGING_FACE_HUB_TOKEN", None)
            env.pop("VEHICLEGPT_MODEL_PATH", None)
            env.pop("VEHICLEGPT_VOICE_MODELS", None)
            env.pop("VEHICLEGPT_VOICE_DIR", None)
            env.pop("VEHICLEGPT_LLAMA_SERVER", None)
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "setup_models.py"), "--check", "--json", "--dir", tmp],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertNotIn(canary_secret, proc.stdout)
            self.assertNotIn(canary_secret, proc.stderr)
            inv = json.loads(proc.stdout)
            self.assertEqual(inv["schema"], setup_models.SCHEMA_VERSION)
            self.assertTrue(inv["hf_auth"]["token_present"])
            self.assertEqual(inv["hf_auth"]["token_source"], "env:HF_TOKEN")
            expected_components = {
                "text_llm",
                "deterministic_router",
                "offline_asr",
                "vad",
                "offline_tts",
                "can_ids",
                "eavr",
                "cel",
            }
            self.assertEqual(set(inv["components"].keys()), expected_components)
            for offline_comp in ("deterministic_router", "can_ids", "eavr", "cel"):
                self.assertTrue(inv["components"][offline_comp]["ready"], msg=offline_comp)
            self.assertTrue(inv["summary"]["offline_deterministic_ready"])
            self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{12,}\b", proc.stdout))

    def test_inventory_recognizes_shipped_llm_by_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp)
            fake_gguf = mdir / setup_models.SHIPPED_LLM_SPEC.relative_path
            fake_gguf.parent.mkdir(parents=True, exist_ok=True)
            fake_gguf.write_bytes(b"mock-v4-1-gguf")
            with mock.patch.object(setup_models, "sha256_file", return_value=setup_models.SHIPPED_LLM_SHA256):
                inv = setup_models.build_inventory(mdir, llm_path=fake_gguf, verify_hashes=True)
            self.assertTrue(inv["assets"]["llm"]["verified"])
            self.assertTrue(inv["assets"]["llm"]["shipped_v4_1_verified"])
            self.assertEqual(inv["assets"]["llm"]["variant"], "shipped_v4_1")


class TestLiveEdgeEnvelopeReproArtifact(unittest.TestCase):
    def test_repro_json_schema_envelope_and_provenance(self) -> None:
        self.assertTrue(REPRO_JSON.is_file(), f"Missing committed artifact: {REPRO_JSON}")
        raw_text = REPRO_JSON.read_text(encoding="utf-8")
        # Ensure clean scrubbing (no personal home paths or HF tokens)
        self.assertNotIn("/home/", raw_text)
        self.assertIsNone(re.search(r"\bhf_[A-Za-z0-9]{12,}\b", raw_text))

        data = json.loads(raw_text)
        self.assertEqual(data["schema"], "vehiclegpt.edge_envelope_live_repro.v1")

        # Pi 5 parity lock preserved
        pi5_ref = data["pi5_hardware_reference"]
        self.assertTrue(pi5_ref["untouched_video_deck_parity_lock"])
        self.assertEqual(pi5_ref["shipped_gguf_sha256"], setup_models.SHIPPED_LLM_SHA256)

        # Strict 2-core / 2048-MiB / 0-swap cgroup v2 verification
        env = data["host_and_envelope"]
        self.assertIn(env["architecture"], ("x86_64", "aarch64", "arm64"))
        self.assertTrue(env["envelope_2cpu_2gib_verified"])
        self.assertLessEqual(env["n_pinned_cpus"], 2)
        cg = env["cgroup_v2_post"]
        self.assertTrue(cg["available"])
        self.assertLessEqual(cg["memory_max_bytes"], 2 * 1024 * 1024 * 1024)
        self.assertEqual(cg["memory_swap_max_bytes"], 0)
        self.assertLessEqual(cg["peak_mib"], 2048.0)
        self.assertEqual(data["memory_telemetry"]["cgroup_oom_kills"], 0)

        # Honest GGUF provenance
        prov = data["model_provenance"]
        self.assertRegex(prov["sha256"], HEX64_RE)
        self.assertEqual(prov["shipped_v4_1_expected_sha256"], setup_models.SHIPPED_LLM_SHA256)
        self.assertEqual(
            prov["shipped_v4_1_gguf_verified"],
            prov["sha256"].lower() == setup_models.SHIPPED_LLM_SHA256.lower(),
        )

        # All 5 official Brief 5 queries + L3 fast-router probe
        b5 = data["brief5_live_4layer"]
        self.assertEqual(b5["n_brief5"], 5)
        self.assertEqual([q["id"] for q in b5["queries"]], ["q1", "q2", "q3", "q4", "q5"])
        self.assertEqual(b5["cel_verified_count"], 5)
        self.assertEqual(b5["oracle_pass_count"], 5)
        self.assertGreater(b5["llm_4layer_invocations"], 0)
        self.assertIsNotNone(b5["latency_p50_ms"])
        self.assertIsNotNone(b5["latency_p95_ms"])
        self.assertTrue(b5["l3_fast_router_probe"]["fast_router_bypassed"])
        self.assertTrue(b5["l3_fast_router_probe"]["cel_verified"])

        # Safety refusals, Spotlight block, clinical escalation
        saf = data["safety_refusal_live"]
        self.assertTrue(saf["all_passed"])
        self.assertGreaterEqual(saf["total"], 4)

        # Cyber-vs-Physical CAN replay + EAVR active diagnosis
        cpi = data["cyber_physical_can"]
        self.assertTrue(cpi["passed"])
        self.assertEqual(cpi["session_id"], "flagship_concurrent_cooling_tamper")
        self.assertEqual(cpi["incident_class"], "CONCURRENT_CYBER_AND_PHYSICAL")
        self.assertTrue(cpi["contrast_verified"])
        self.assertTrue(cpi["cel_verified"])

        eavr = data["eavr_active_diagnosis"]
        self.assertTrue(eavr["passed"])
        self.assertEqual(eavr["scene_id"], "thermal_hvac_multihyp")
        self.assertLess(eavr["entropy_final_bits"], eavr["entropy_initial_bits"])
        self.assertEqual(eavr["final_top_hypothesis"], "cooling_system_abnormality")
        self.assertTrue(eavr["all_steps_cel_verified"])

        # Offline voice smoke (honest regardless of sherpa_onnx availability)
        voice = data["offline_voice_smoke"]
        self.assertTrue(voice["stdlib_helpers_passed"])
        if voice["live_audio_roundtrip_executed"]:
            rt = voice["roundtrip"]
            self.assertIsNotNone(rt)
            self.assertTrue(rt["cel_verified"])
            self.assertGreater(rt["asr_ms"], 0.0)
            self.assertGreater(rt["response_tts_total_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
