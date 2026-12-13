#!/usr/bin/env python3
"""Idempotent, SHA-256-verified model and offline voice asset bootstrapper for VehicleGPT.

Pure Python standard library (zero third-party dependencies). Verifies and optionally
downloads the shipped Qwen3-0.6B-v4.1-Q4_0 GGUF and Sherpa-ONNX offline voice stack
(Zipformer-EN int8 ASR, Silero VAD v5, Matcha-TTS + Vocos vocoder), and emits a crisp
human-readable or ``--json`` readiness inventory covering every inference component.

Examples::

    python3 scripts/setup_models.py --check
    python3 scripts/setup_models.py --check --json
    python3 scripts/setup_models.py --download-voice --dir models/
    python3 scripts/setup_models.py --download-llm --dir models/
    python3 scripts/setup_models.py --all --dir models/
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SCHEMA_VERSION = "vehiclegpt.model_inventory.v1"

HF_MODELS_REPO = "vhmaadhav/vehiclegpt-models"
HF_PUBLIC_MODELS_REPO = "monk4dunk/vehiclegpt-models"
HF_V4_1_SUBDIR = "qwen3-0.6b-v4.1"
SHIPPED_LLM_FILENAME = "Qwen3-0.6B-v4.1-Q4_0.gguf"
SHIPPED_LLM_HF_FILENAME = "qwen3_0.6b_v4_1-Q4_0.gguf"
SHIPPED_LLM_SHA256 = "c97c45e077209382c822645a349e096a40207983ad9f32bd79c1c02fa1701d59"
SHIPPED_LLM_BYTES = 381_565_792
LLAMA_CPP_PINNED_COMMIT = "184862801a8747ca9fc0a84501419581aa9d37aa"


@dataclass(frozen=True)
class AssetSpec:
    """Pinned, checksum-verified binary asset."""

    asset_id: str
    group: str
    relative_path: str
    sha256: str
    size_bytes: int
    licence: str
    url: str
    requires_hf_auth: bool = False
    required_for_ship: bool = True
    description: str = ""

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "group": self.group,
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "bytes": self.size_bytes,
            "licence": self.licence,
            "url": self.url,
            "requires_hf_auth": self.requires_hf_auth,
            "required_for_ship": self.required_for_ship,
            "description": self.description,
        }


SHIPPED_LLM_SPEC = AssetSpec(
    asset_id="llm_qwen3_0.6b_v4_1_q4_0",
    group="llm",
    relative_path=f"qwen3_0.6b_v4_1/gguf/{SHIPPED_LLM_HF_FILENAME}",
    sha256=SHIPPED_LLM_SHA256,
    size_bytes=SHIPPED_LLM_BYTES,
    licence="Apache-2.0 (base: Qwen/Qwen3-0.6B)",
    url=f"https://huggingface.co/{HF_MODELS_REPO}/resolve/main/{HF_V4_1_SUBDIR}/{SHIPPED_LLM_HF_FILENAME}",
    requires_hf_auth=True,
    required_for_ship=True,
    description="Shipped VehicleGPT v4.1 DARE-TIES 4-parent Qwen3-0.6B Q4_0 GGUF (cert_616 winner).",
)

PUBLIC_FINETUNED_V3_LLM_SPEC = AssetSpec(
    asset_id="llm_qwen3_0.6b_v3_public_finetuned_q4_0",
    group="llm_public_finetuned",
    relative_path="qwen3_0.6b_v3/gguf/qwen3_06b_v3-Q4_0.gguf",
    sha256="cbe4e7b5188c5bb434f5d90214e7bfbb31c67e6339f8c8da10e95be7771a095b",
    size_bytes=381_565_888,
    licence="Apache-2.0 (VehicleGPT fine-tuned Qwen3-0.6B v3)",
    url=f"https://huggingface.co/{HF_PUBLIC_MODELS_REPO}/resolve/main/qwen3-0.6b-v3/qwen3_06b_v3-Q4_0.gguf",
    requires_hf_auth=False,
    required_for_ship=False,
    description="Public zero-auth Apache-2.0 fine-tuned VehicleGPT Qwen3-0.6B v3 Q4_0 GGUF (monk4dunk/vehiclegpt-models).",
)

PUBLIC_FINETUNED_FASTCALL_LLM_SPEC = AssetSpec(
    asset_id="llm_qwen3_0.6b_fastcall_public_finetuned_q4_0",
    group="llm_public_finetuned",
    relative_path="qwen3_0.6b_fastcall/gguf/Qwen3-0.6B-fastcall-Q4_0.gguf",
    sha256="ff22297b407bc713e962e0149b18d5b2095b50caec0f99545b4f0483db3c336b",
    size_bytes=381_565_792,
    licence="Apache-2.0 (VehicleGPT fine-tuned Qwen3-0.6B fast_call SFT)",
    url=f"https://huggingface.co/{HF_PUBLIC_MODELS_REPO}/resolve/main/qwen3-0.6b-fastcall/Qwen3-0.6B-fastcall-Q4_0.gguf",
    requires_hf_auth=False,
    required_for_ship=False,
    description="Public zero-auth Apache-2.0 fine-tuned VehicleGPT Qwen3-0.6B fast_call Q4_0 GGUF (monk4dunk/vehiclegpt-models).",
)

PUBLIC_BASE_LLM_SPEC = AssetSpec(
    asset_id="llm_qwen3_0.6b_public_base_q4_0",
    group="llm_fallback",
    relative_path="qwen3_0.6b_base/Qwen3-0.6B-Q4_0.gguf",
    sha256="33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb",
    size_bytes=382_156_480,
    licence="Apache-2.0 (Qwen/Qwen3-0.6B public Q4_0 GGUF)",
    url="https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf",
    requires_hf_auth=False,
    required_for_ship=False,
    description="Public Apache-2.0 base Qwen3-0.6B Q4_0 fallback when private HF auth is unavailable.",
)

# Checksum-verified VehicleGPT development/predecessor GGUF checkpoints (distinct from shipped v4.1).
KNOWN_LLM_VARIANTS: dict[str, dict[str, Any]] = {
    SHIPPED_LLM_SHA256: {
        "variant": "shipped_v4_1",
        "label": "Qwen3-0.6B-v4.1-Q4_0 (shipped cert_616 winner)",
        "is_shipped_v4_1": True,
        "bytes": SHIPPED_LLM_BYTES,
        "licence": "Apache-2.0",
    },
    "cbe4e7b5188c5bb434f5d90214e7bfbb31c67e6339f8c8da10e95be7771a095b": {
        "variant": "finetuned_v3_parent",
        "label": "Qwen3-0.6B-v3-Q4_0 (fine-tuned VehicleGPT v3 parent)",
        "is_shipped_v4_1": False,
        "bytes": 381_565_888,
        "licence": "Apache-2.0",
    },
    "ff22297b407bc713e962e0149b18d5b2095b50caec0f99545b4f0483db3c336b": {
        "variant": "finetuned_fastcall_v1",
        "label": "Qwen3-0.6B-fastcall-Q4_0 (fine-tuned VehicleGPT fast_call SFT)",
        "is_shipped_v4_1": False,
        "bytes": 381_565_792,
        "licence": "Apache-2.0",
    },
    PUBLIC_BASE_LLM_SPEC.sha256: {
        "variant": "public_base_q4_0",
        "label": "Qwen3-0.6B-Q4_0 (public Apache-2.0 base, unsloth/Qwen3-0.6B-GGUF)",
        "is_shipped_v4_1": False,
        "bytes": PUBLIC_BASE_LLM_SPEC.size_bytes,
        "licence": "Apache-2.0",
    },
    "cd9926366a2935f2b8a22d1804eedf73a15911ac356cc61c44ffa671879243a2": {
        "variant": "minicpm5_1b_fastcall_v1",
        "label": "MiniCPM5-1B-fastcall-Q4_0 (Stage 2 frozen 1B predecessor)",
        "is_shipped_v4_1": False,
        "bytes": 664_952_128,
        "licence": "Apache-2.0",
    },
}

VOICE_ZIPFORMER_ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        asset_id="asr_zipformer_encoder_int8",
        group="voice_zipformer_asr",
        relative_path="sherpa-onnx-zipformer-en-2023-06-26/encoder-epoch-99-avg-1.int8.onnx",
        sha256="52a48f46c17b19a36fe3927c4d59479bb16eeb2493313ed82c4bf775c2cb8bc8",
        size_bytes=68_778_564,
        licence="Apache-2.0",
        url="https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-en-2023-06-26/resolve/main/encoder-epoch-99-avg-1.int8.onnx",
        description="Sherpa-ONNX Zipformer-EN INT8 transducer encoder.",
    ),
    AssetSpec(
        asset_id="asr_zipformer_decoder_int8",
        group="voice_zipformer_asr",
        relative_path="sherpa-onnx-zipformer-en-2023-06-26/decoder-epoch-99-avg-1.int8.onnx",
        sha256="783cd6b23b8db8e14a43804ecf972ae96e71499cce799e334ab95c961800d797",
        size_bytes=1_307_236,
        licence="Apache-2.0",
        url="https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-en-2023-06-26/resolve/main/decoder-epoch-99-avg-1.int8.onnx",
        description="Sherpa-ONNX Zipformer-EN INT8 transducer decoder.",
    ),
    AssetSpec(
        asset_id="asr_zipformer_joiner_int8",
        group="voice_zipformer_asr",
        relative_path="sherpa-onnx-zipformer-en-2023-06-26/joiner-epoch-99-avg-1.int8.onnx",
        sha256="48de5d6467a2ab1e72cb5c4d828330be06524d877bc458118b6a4198ca031357",
        size_bytes=259_335,
        licence="Apache-2.0",
        url="https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-en-2023-06-26/resolve/main/joiner-epoch-99-avg-1.int8.onnx",
        description="Sherpa-ONNX Zipformer-EN INT8 transducer joiner.",
    ),
    AssetSpec(
        asset_id="asr_zipformer_tokens",
        group="voice_zipformer_asr",
        relative_path="sherpa-onnx-zipformer-en-2023-06-26/tokens.txt",
        sha256="49e3c2646595fd907228b3c6787069658f67b17377c60aeb8619c4551b2316fb",
        size_bytes=5_048,
        licence="Apache-2.0",
        url="https://huggingface.co/csukuangfj/sherpa-onnx-zipformer-en-2023-06-26/resolve/main/tokens.txt",
        description="Sherpa-ONNX Zipformer-EN SentencePiece BPE token table (automotive hotwords).",
    ),
)

VOICE_VAD_ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        asset_id="vad_silero_v5",
        group="voice_silero_vad",
        relative_path="silero_vad.onnx",
        sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        size_bytes=643_854,
        licence="MIT",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        description="Silero VAD v5 ONNX voice-activity detector.",
    ),
)

VOICE_MATCHA_TTS_ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        asset_id="tts_matcha_acoustic",
        group="voice_matcha_tts",
        relative_path="matcha-icefall-en_US-ljspeech/model-steps-3.onnx",
        sha256="f8e8bae6f731310a1cda0012871ed5e91b0d19f1e2ceff077f62922bba95e3c1",
        size_bytes=74_157_257,
        licence="MIT (Matcha-TTS) / CC0 (LJSpeech)",
        url="https://huggingface.co/csukuangfj/matcha-icefall-en_US-ljspeech/resolve/main/model-steps-3.onnx",
        description="Matcha-TTS English acoustic model (3-step flow matching).",
    ),
    AssetSpec(
        asset_id="tts_matcha_tokens",
        group="voice_matcha_tts",
        relative_path="matcha-icefall-en_US-ljspeech/tokens.txt",
        sha256="bcb4a50830e9402112fe8cb57d53ae8523908868a5015f2040dde5f5fd231697",
        size_bytes=954,
        licence="MIT (Matcha-TTS) / CC0 (LJSpeech)",
        url="https://huggingface.co/csukuangfj/matcha-icefall-en_US-ljspeech/resolve/main/tokens.txt",
        description="Matcha-TTS phoneme token table.",
    ),
    AssetSpec(
        asset_id="tts_vocos_vocoder",
        group="voice_matcha_tts",
        relative_path="vocos-22khz-univ.onnx",
        sha256="0574a135aa1db2de6e181050db2ec528496cacd4a4701fc5d7faf9f9804c0081",
        size_bytes=53_884_024,
        licence="MIT (Vocos)",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/vocoder-models/vocos-22khz-univ.onnx",
        description="Vocos 22 kHz universal neural vocoder.",
    ),
    AssetSpec(
        asset_id="tts_en_us_lexicon",
        group="voice_matcha_tts",
        relative_path="lexicon-en-us.txt",
        sha256="8b67ae549a465eee78f92ecb74644ad90c3c58ce65f19c68baf85878a10ef73a",
        size_bytes=6_305_773,
        licence="BSD / MIT (CMUdict-derived Sherpa-ONNX US English lexicon)",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/lexicon-en-us.txt",
        description="US English pronunciation lexicon for Matcha-TTS.",
    ),
)

VOICE_MOONSHINE_FALLBACK_ASSETS: tuple[AssetSpec, ...] = (
    AssetSpec(
        asset_id="asr_moonshine_preprocess",
        group="voice_moonshine_asr_optional",
        relative_path="sherpa-onnx-moonshine-tiny-en-int8/preprocess.onnx",
        sha256="f33addce61a143460fe753b5ee5b7db255e5140b5b779c065b94f6c83ff0bf4e",
        size_bytes=6_800_738,
        licence="MIT",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2",
        required_for_ship=False,
        description="Optional Moonshine Tiny EN INT8 ASR preprocessor (fallback).",
    ),
    AssetSpec(
        asset_id="asr_moonshine_encode",
        group="voice_moonshine_asr_optional",
        relative_path="sherpa-onnx-moonshine-tiny-en-int8/encode.int8.onnx",
        sha256="8774dfba578de027ec6595c2c654a0836434489bc963a0db124a7f181f571acb",
        size_bytes=18_249_187,
        licence="MIT",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2",
        required_for_ship=False,
        description="Optional Moonshine Tiny EN INT8 ASR encoder (fallback).",
    ),
    AssetSpec(
        asset_id="asr_moonshine_uncached_decode",
        group="voice_moonshine_asr_optional",
        relative_path="sherpa-onnx-moonshine-tiny-en-int8/uncached_decode.int8.onnx",
        sha256="216737000dd5881a17aa043f6bbd286add33e4c3b0ae257153e2ec15438bdc41",
        size_bytes=53_216_096,
        licence="MIT",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2",
        required_for_ship=False,
        description="Optional Moonshine Tiny EN INT8 ASR uncached decoder (fallback).",
    ),
    AssetSpec(
        asset_id="asr_moonshine_cached_decode",
        group="voice_moonshine_asr_optional",
        relative_path="sherpa-onnx-moonshine-tiny-en-int8/cached_decode.int8.onnx",
        sha256="2aff28bba6a03d8dcf5c9feac45462629bae37317442299f28115ad09da773f6",
        size_bytes=45_264_830,
        licence="MIT",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2",
        required_for_ship=False,
        description="Optional Moonshine Tiny EN INT8 ASR cached decoder (fallback).",
    ),
    AssetSpec(
        asset_id="asr_moonshine_tokens",
        group="voice_moonshine_asr_optional",
        relative_path="sherpa-onnx-moonshine-tiny-en-int8/tokens.txt",
        sha256="1165c2aeb9f72f457a83be2d459a09054f27490acd9b41bd43794dfd25e296ea",
        size_bytes=436_688,
        licence="MIT",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-int8.tar.bz2",
        required_for_ship=False,
        description="Optional Moonshine Tiny EN INT8 ASR tokens (fallback).",
    ),
)

SHIPPED_VOICE_ASSETS: tuple[AssetSpec, ...] = (
    VOICE_ZIPFORMER_ASSETS + VOICE_VAD_ASSETS + VOICE_MATCHA_TTS_ASSETS
)

ALL_ASSETS: tuple[AssetSpec, ...] = (
    (SHIPPED_LLM_SPEC, PUBLIC_FINETUNED_V3_LLM_SPEC, PUBLIC_FINETUNED_FASTCALL_LLM_SPEC)
    + SHIPPED_VOICE_ASSETS
    + VOICE_MOONSHINE_FALLBACK_ASSETS
)


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Compute streaming SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_hf_token() -> tuple[str | None, str]:
    """Read HF token from standard env or cache file without ever logging its value."""
    env_tok = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    if env_tok:
        return env_tok, "env:HF_TOKEN"
    for cand in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ):
        try:
            if cand.is_file():
                val = cand.read_text(encoding="utf-8").strip()
                if val:
                    return val, f"cache:~/{cand.relative_to(Path.home()).as_posix()}"
        except OSError:
            continue
    return None, "none"


def verify_asset(
    path: Path,
    expected_sha256: str,
    expected_bytes: int | None = None,
    *,
    verify_hash: bool = True,
) -> dict[str, Any]:
    """Verify presence, byte length, and SHA-256 checksum of a single asset on disk."""
    if not path.is_file():
        return {
            "exists": False,
            "status": "missing",
            "verified": False,
            "expected_sha256": expected_sha256,
            "actual_sha256": None,
            "expected_bytes": expected_bytes,
            "actual_bytes": None,
        }
    actual_bytes = path.stat().st_size
    if not verify_hash:
        size_ok = expected_bytes is None or actual_bytes == expected_bytes
        return {
            "exists": True,
            "status": "present_unverified" if size_ok else "size_mismatch",
            "verified": False,
            "expected_sha256": expected_sha256,
            "actual_sha256": None,
            "expected_bytes": expected_bytes,
            "actual_bytes": actual_bytes,
        }
    actual_sha = sha256_file(path)
    hash_ok = actual_sha.lower() == expected_sha256.lower()
    size_ok = expected_bytes is None or actual_bytes == expected_bytes
    ok = hash_ok and size_ok
    return {
        "exists": True,
        "status": "verified" if ok else "hash_mismatch",
        "verified": ok,
        "expected_sha256": expected_sha256,
        "actual_sha256": actual_sha,
        "expected_bytes": expected_bytes,
        "actual_bytes": actual_bytes,
    }


def download_file_verified(
    url: str,
    dest: Path,
    expected_sha256: str,
    expected_bytes: int | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Idempotently download ``url`` to ``dest`` atomically and verify SHA-256."""
    existing = verify_asset(dest, expected_sha256, expected_bytes, verify_hash=True)
    if existing["verified"]:
        return {
            "action": "skipped_verified",
            "ok": True,
            "dest": str(dest),
            "sha256": existing["actual_sha256"],
            "bytes": existing["actual_bytes"],
            "error": None,
        }

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(dest.name + ".part")
    req_headers = {"User-Agent": "VehicleGPT-SetupModels/1.0"}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            digest = hashlib.sha256()
            written = 0
            with tmp_path.open("wb") as out_fh:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
        actual_sha = digest.hexdigest()
        if actual_sha.lower() != expected_sha256.lower():
            tmp_path.unlink(missing_ok=True)
            return {
                "action": "hash_mismatch",
                "ok": False,
                "dest": str(dest),
                "sha256": actual_sha,
                "expected_sha256": expected_sha256,
                "bytes": written,
                "error": (
                    f"SHA-256 mismatch for {dest.name}: got {actual_sha[:16]}..., "
                    f"expected {expected_sha256[:16]}..."
                ),
            }
        if expected_bytes is not None and written != expected_bytes:
            tmp_path.unlink(missing_ok=True)
            return {
                "action": "size_mismatch",
                "ok": False,
                "dest": str(dest),
                "sha256": actual_sha,
                "bytes": written,
                "expected_bytes": expected_bytes,
                "error": f"Byte count mismatch for {dest.name}: got {written}, expected {expected_bytes}",
            }
        tmp_path.replace(dest)
        return {
            "action": "downloaded_verified",
            "ok": True,
            "dest": str(dest),
            "sha256": actual_sha,
            "bytes": written,
            "error": None,
        }
    except urllib.error.HTTPError as exc:
        tmp_path.unlink(missing_ok=True)
        return {
            "action": "http_error",
            "ok": False,
            "dest": str(dest),
            "http_status": exc.code,
            "error": f"HTTP {exc.code} downloading {dest.name} ({exc.reason})",
        }
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        tmp_path.unlink(missing_ok=True)
        return {
            "action": "network_error",
            "ok": False,
            "dest": str(dest),
            "error": f"Network/IO error downloading {dest.name}: {exc}",
        }


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError):
        return False


def _discover_llama_server(explicit: Path | None = None) -> str | None:
    if explicit is not None and explicit.is_file() and os.access(explicit, os.X_OK):
        return str(explicit)
    env_bin = os.environ.get("VEHICLEGPT_LLAMA_SERVER", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    on_path = shutil.which("llama-server")
    if on_path:
        return on_path
    for cand in (ROOT / "bin" / "llama-server", Path("/usr/local/bin/llama-server")):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _discover_voice_dir(models_dir: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    for env_key in ("VEHICLEGPT_VOICE_MODELS", "VEHICLEGPT_VOICE_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            p = Path(raw)
            if p.is_dir():
                return p
    for cand in (models_dir / "voice", ROOT / "voice" / "models"):
        if cand.is_dir():
            return cand
    return models_dir / "voice"


def _discover_llm_path(models_dir: Path, explicit: Path | None = None) -> Path:
    if explicit is not None:
        return explicit
    env_model = os.environ.get("VEHICLEGPT_MODEL_PATH", "").strip()
    if env_model:
        return Path(env_model)
    candidates = (
        models_dir / SHIPPED_LLM_SPEC.relative_path,
        models_dir / SHIPPED_LLM_FILENAME,
        models_dir / SHIPPED_LLM_HF_FILENAME,
        models_dir / PUBLIC_FINETUNED_V3_LLM_SPEC.relative_path,
        models_dir / "qwen3_06b_v3-Q4_0.gguf",
        models_dir / PUBLIC_FINETUNED_FASTCALL_LLM_SPEC.relative_path,
        models_dir / "Qwen3-0.6B-fastcall-Q4_0.gguf",
        models_dir / PUBLIC_BASE_LLM_SPEC.relative_path,
        models_dir / "Qwen3-0.6B-Q4_0.gguf",
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    return models_dir / SHIPPED_LLM_SPEC.relative_path


def _check_asset_group(
    base_dir: Path,
    specs: tuple[AssetSpec, ...],
    *,
    verify_hashes: bool,
) -> dict[str, Any]:
    files: dict[str, Any] = {}
    verified_count = 0
    present_count = 0
    for spec in specs:
        target = base_dir / spec.relative_path
        res = verify_asset(
            target,
            spec.sha256,
            spec.size_bytes,
            verify_hash=verify_hashes,
        )
        res["asset_id"] = spec.asset_id
        res["relative_path"] = spec.relative_path
        res["licence"] = spec.licence
        files[spec.asset_id] = res
        if res["exists"]:
            present_count += 1
        if res["verified"]:
            verified_count += 1
    total = len(specs)
    all_ready = (verified_count == total) if verify_hashes else (present_count == total)
    return {
        "ready": all_ready,
        "verified_count": verified_count,
        "present_count": present_count,
        "total_count": total,
        "files": files,
    }


def _inspect_llm_file(path: Path, *, verify_hashes: bool) -> dict[str, Any]:
    if not path.is_file():
        return {
            "exists": False,
            "status": "missing",
            "verified": False,
            "shipped_v4_1_verified": False,
            "variant": None,
            "variant_label": None,
            "filename": path.name,
            "expected_sha256": SHIPPED_LLM_SHA256,
            "actual_sha256": None,
            "expected_bytes": SHIPPED_LLM_BYTES,
            "actual_bytes": None,
        }
    actual_bytes = path.stat().st_size
    if not verify_hashes:
        return {
            "exists": True,
            "status": "present_unverified",
            "verified": False,
            "shipped_v4_1_verified": False,
            "variant": "unverified",
            "variant_label": path.name,
            "filename": path.name,
            "expected_sha256": SHIPPED_LLM_SHA256,
            "actual_sha256": None,
            "expected_bytes": SHIPPED_LLM_BYTES,
            "actual_bytes": actual_bytes,
        }
    actual_sha = sha256_file(path)
    known = KNOWN_LLM_VARIANTS.get(actual_sha)
    if known is not None:
        is_shipped = bool(known["is_shipped_v4_1"])
        return {
            "exists": True,
            "status": "verified" if is_shipped else "verified_alternate_checkpoint",
            "verified": True,
            "shipped_v4_1_verified": is_shipped,
            "variant": known["variant"],
            "variant_label": known["label"],
            "filename": path.name,
            "expected_sha256": SHIPPED_LLM_SHA256,
            "actual_sha256": actual_sha,
            "expected_bytes": SHIPPED_LLM_BYTES,
            "actual_bytes": actual_bytes,
        }
    return {
        "exists": True,
        "status": "hash_mismatch",
        "verified": False,
        "shipped_v4_1_verified": False,
        "variant": "unknown_gguf",
        "variant_label": f"Unrecognized GGUF ({path.name})",
        "filename": path.name,
        "expected_sha256": SHIPPED_LLM_SHA256,
        "actual_sha256": actual_sha,
        "expected_bytes": SHIPPED_LLM_BYTES,
        "actual_bytes": actual_bytes,
    }


def build_inventory(
    models_dir: Path,
    *,
    voice_dir: Path | None = None,
    llm_path: Path | None = None,
    llama_binary: Path | None = None,
    verify_hashes: bool = True,
) -> dict[str, Any]:
    """Inspect all VehicleGPT model assets and inference subsystems."""
    eff_voice_dir = _discover_voice_dir(models_dir, explicit=voice_dir)
    eff_llm_path = _discover_llm_path(models_dir, explicit=llm_path)
    llama_bin = _discover_llama_server(explicit=llama_binary)
    hf_tok, hf_source = resolve_hf_token()
    sherpa_installed = _module_available("sherpa_onnx")

    llm_info = _inspect_llm_file(eff_llm_path, verify_hashes=verify_hashes)
    zipformer_info = _check_asset_group(eff_voice_dir, VOICE_ZIPFORMER_ASSETS, verify_hashes=verify_hashes)
    vad_info = _check_asset_group(eff_voice_dir, VOICE_VAD_ASSETS, verify_hashes=verify_hashes)
    matcha_info = _check_asset_group(eff_voice_dir, VOICE_MATCHA_TTS_ASSETS, verify_hashes=verify_hashes)
    moonshine_info = _check_asset_group(eff_voice_dir, VOICE_MOONSHINE_FALLBACK_ASSETS, verify_hashes=verify_hashes)

    router_ready = _module_available("demo.pipeline") and _module_available("demo.agent.fast_router")
    can_ready = _module_available("cansec") and _module_available("cyber_physical")
    eavr_ready = _module_available("demo.eavr_engine") and _module_available("qsig") and _module_available("diag")
    cel_ready = _module_available("cel")

    asr_assets_ready = bool(zipformer_info["ready"] or moonshine_info["ready"])
    asr_engine = (
        "zipformer-en-int8+hotwords"
        if zipformer_info["ready"]
        else ("moonshine-tiny-en-int8" if moonshine_info["ready"] else None)
    )

    llm_instructions: list[str] = []
    if not llm_info["exists"]:
        llm_instructions.append(
            f"Run `python3 scripts/setup_models.py --download-llm --dir {models_dir}` "
            f"(downloads shipped v4.1 with {HF_MODELS_REPO} HF_TOKEN, or auto-falls back to "
            f"public zero-auth fine-tuned Qwen3-0.6B v3 from {HF_PUBLIC_MODELS_REPO})."
        )
        llm_instructions.append(
            "Or download the public Apache-2.0 base fallback with: "
            f"python3 scripts/setup_models.py --download-llm --allow-public-base-fallback --dir {models_dir}"
        )
    elif not llm_info["shipped_v4_1_verified"]:
        llm_instructions.append(
            f"Loaded {llm_info['variant_label']}. For exact shipped v4.1 parity "
            f"(SHA-256 {SHIPPED_LLM_SHA256[:16]}...), fetch from {HF_MODELS_REPO}."
        )
    if llama_bin is None:
        llm_instructions.append(
            f"Build llama-server (pinned commit {LLAMA_CPP_PINNED_COMMIT[:12]}) "
            "or set VEHICLEGPT_LLAMA_SERVER=/path/to/llama-server."
        )

    voice_instructions: list[str] = []
    if not (zipformer_info["ready"] and vad_info["ready"] and matcha_info["ready"]):
        voice_instructions.append(
            f"Download offline voice assets (Apache-2.0/MIT, no HF_TOKEN needed): "
            f"python3 scripts/setup_models.py --download-voice --dir {models_dir}"
        )
    if not sherpa_installed:
        voice_instructions.append(
            "Install sherpa-onnx in Python 3.10-3.12 (e.g. `pip install sherpa-onnx` "
            "or `uv run --python 3.12 --with sherpa-onnx ...`)."
        )

    components: dict[str, dict[str, Any]] = {
        "text_llm": {
            "ready": bool(llm_info["verified"] and llama_bin is not None),
            "gguf_present": bool(llm_info["exists"]),
            "gguf_verified": bool(llm_info["verified"]),
            "shipped_v4_1_verified": bool(llm_info["shipped_v4_1_verified"]),
            "active_variant": llm_info["variant"],
            "llama_server_found": llama_bin is not None,
            "llama_cpp_pinned_commit": LLAMA_CPP_PINNED_COMMIT,
            "requires_gguf": True,
            "instructions": llm_instructions,
        },
        "deterministic_router": {
            "ready": router_ready,
            "layers": ["L3_CalibratedFastRouter", "rules_sql_tools", "spotlight_guard", "safety_override"],
            "requires_gguf": False,
            "instructions": [] if router_ready else ["Run from repository root so `demo` is importable."],
        },
        "offline_asr": {
            "ready": bool(asr_assets_ready and sherpa_installed),
            "assets_ready": asr_assets_ready,
            "zipformer_ready": bool(zipformer_info["ready"]),
            "moonshine_fallback_ready": bool(moonshine_info["ready"]),
            "runtime_installed": sherpa_installed,
            "active_engine": asr_engine,
            "instructions": voice_instructions if not (asr_assets_ready and sherpa_installed) else [],
        },
        "vad": {
            "ready": bool(vad_info["ready"] and sherpa_installed),
            "assets_ready": bool(vad_info["ready"]),
            "runtime_installed": sherpa_installed,
            "engine": "silero_vad_v5" if vad_info["ready"] else None,
            "instructions": voice_instructions if not (vad_info["ready"] and sherpa_installed) else [],
        },
        "offline_tts": {
            "ready": bool(matcha_info["ready"] and sherpa_installed),
            "assets_ready": bool(matcha_info["ready"]),
            "runtime_installed": sherpa_installed,
            "engine": "matcha-icefall-en_US-ljspeech+vocos" if matcha_info["ready"] else None,
            "instructions": voice_instructions if not (matcha_info["ready"] and sherpa_installed) else [],
        },
        "can_ids": {
            "ready": can_ready,
            "modules": ["cansec", "cyber_physical"],
            "requires_gguf": False,
            "instructions": [] if can_ready else ["Run from repository root so `cansec`/`cyber_physical` import."],
        },
        "eavr": {
            "ready": eavr_ready,
            "modules": ["demo.eavr_engine", "qsig", "diag"],
            "requires_gguf": False,
            "instructions": [] if eavr_ready else ["Run from repository root so `demo`/`qsig`/`diag` import."],
        },
        "cel": {
            "ready": cel_ready,
            "modules": ["cel"],
            "requires_gguf": False,
            "instructions": [] if cel_ready else ["Run from repository root so `cel` is importable."],
        },
    }

    ready_count = sum(1 for c in components.values() if c["ready"])
    actionable: list[str] = []
    for step in llm_instructions + voice_instructions:
        if step not in actionable:
            actionable.append(step)

    return {
        "schema": SCHEMA_VERSION,
        "models_dir": str(models_dir),
        "voice_dir": str(eff_voice_dir),
        "verify_hashes": verify_hashes,
        "hf_auth": {
            "token_present": hf_tok is not None,
            "token_source": hf_source,
            "shipped_hf_repo": HF_MODELS_REPO,
            "public_finetuned_hf_repo": HF_PUBLIC_MODELS_REPO,
        },
        "components": components,
        "assets": {
            "llm": llm_info,
            "voice_zipformer_asr": zipformer_info,
            "voice_silero_vad": vad_info,
            "voice_matcha_tts": matcha_info,
            "voice_moonshine_asr_optional": moonshine_info,
        },
        "summary": {
            "ready_components": ready_count,
            "total_components": len(components),
            "offline_deterministic_ready": all(
                components[k]["ready"] for k in ("deterministic_router", "can_ids", "eavr", "cel")
            ),
            "full_llm_ready": components["text_llm"]["ready"],
            "shipped_v4_1_llm_verified": bool(llm_info["shipped_v4_1_verified"]),
            "full_voice_ready": all(
                components[k]["ready"] for k in ("offline_asr", "vad", "offline_tts")
            ),
            "actionable_steps": actionable,
        },
    }


def download_llm(
    models_dir: Path,
    *,
    allow_public_finetuned_fallback: bool = True,
    allow_public_base_fallback: bool = False,
    public_checkpoint: str = "v3",
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Download and SHA-256-verify shipped v4.1 GGUF, with zero-auth public fine-tuned fallback.

    Order:
      1. Exact shipped ``Qwen3-0.6B-v4.1-Q4_0.gguf`` from ``vhmaadhav/vehiclegpt-models``
         (idempotent skip if already verified on disk; attempted first whenever an HF token is present).
      2. When private ``vhmaadhav/vehiclegpt-models`` is unauthenticated or returns 401/403/404 and
         ``allow_public_finetuned_fallback`` is True (default), downloads our public zero-auth
         Apache-2.0 fine-tuned VehicleGPT checkpoint (``qwen3_06b_v3-Q4_0.gguf`` or
         ``Qwen3-0.6B-fastcall-Q4_0.gguf``) from ``monk4dunk/vehiclegpt-models``, strictly verifying
         SHA-256 and reporting honest provenance (``shipped_v4_1_verified: False``).
      3. Optional ``allow_public_base_fallback`` downloads public ``unsloth/Qwen3-0.6B-GGUF``.
    """
    tok, tok_source = resolve_hf_token()
    shipped_dest = models_dir / SHIPPED_LLM_SPEC.relative_path
    existing = verify_asset(shipped_dest, SHIPPED_LLM_SPEC.sha256, SHIPPED_LLM_SPEC.size_bytes)
    if existing["verified"]:
        return {
            "ok": True,
            "action": "skipped_verified",
            "variant": "shipped_v4_1",
            "shipped_v4_1_verified": True,
            "source_repo": HF_MODELS_REPO,
            "dest": str(shipped_dest),
            "sha256": existing["actual_sha256"],
            "bytes": existing["actual_bytes"],
            "instructions": [],
        }

    headers: dict[str, str] = {}
    if tok:
        headers["Authorization"] = f"Bearer {tok}"

    if tok is not None:
        res = download_file_verified(
            SHIPPED_LLM_SPEC.url,
            shipped_dest,
            SHIPPED_LLM_SPEC.sha256,
            SHIPPED_LLM_SPEC.size_bytes,
            headers=headers,
            timeout=timeout,
        )
        if res["ok"]:
            res["variant"] = "shipped_v4_1"
            res["shipped_v4_1_verified"] = True
            res["source_repo"] = HF_MODELS_REPO
            res["instructions"] = []
            return res
        primary_err = res.get("error") or "download failed"
    else:
        primary_err = (
            f"No HF_TOKEN found ({tok_source}); private repo {HF_MODELS_REPO} requires authentication."
        )

    if allow_public_finetuned_fallback:
        spec = (
            PUBLIC_FINETUNED_FASTCALL_LLM_SPEC
            if public_checkpoint == "fastcall"
            else PUBLIC_FINETUNED_V3_LLM_SPEC
        )
        variant_name = (
            "finetuned_fastcall_v1" if public_checkpoint == "fastcall" else "finetuned_v3_parent"
        )
        pub_dest = models_dir / spec.relative_path
        pub_res = download_file_verified(
            spec.url,
            pub_dest,
            spec.sha256,
            spec.size_bytes,
            timeout=timeout,
        )
        pub_res["variant"] = variant_name
        pub_res["shipped_v4_1_verified"] = False
        pub_res["source_repo"] = HF_PUBLIC_MODELS_REPO
        pub_res["shipped_v4_1_error"] = primary_err
        if pub_res["ok"]:
            pub_res["instructions"] = [
                f"Verified public Apache-2.0 fine-tuned VehicleGPT checkpoint `{pub_dest.name}` "
                f"from https://huggingface.co/{HF_PUBLIC_MODELS_REPO} "
                f"(SHA-256 {spec.sha256[:16]}..., zero auth required).",
                f"Honest provenance: this is `{variant_name}` (`shipped_v4_1_verified=False`). "
                f"For exact shipped v4.1 parity (SHA-256 {SHIPPED_LLM_SHA256[:16]}...), "
                f"set HF_TOKEN with read access to {HF_MODELS_REPO}.",
            ]
            return pub_res
        if not allow_public_base_fallback:
            pub_res["instructions"] = [
                f"Public fine-tuned download from {HF_PUBLIC_MODELS_REPO} failed ({pub_res.get('error')}).",
                "If offline, VehicleGPT deterministic inference runs with zero downloads: "
                "python3 -m demo.infer --suite brief5",
            ]
            return pub_res

    if allow_public_base_fallback:
        fb_dest = models_dir / PUBLIC_BASE_LLM_SPEC.relative_path
        fb_res = download_file_verified(
            PUBLIC_BASE_LLM_SPEC.url,
            fb_dest,
            PUBLIC_BASE_LLM_SPEC.sha256,
            PUBLIC_BASE_LLM_SPEC.size_bytes,
            timeout=timeout,
        )
        fb_res["variant"] = "public_base_q4_0"
        fb_res["shipped_v4_1_verified"] = False
        fb_res["source_repo"] = "unsloth/Qwen3-0.6B-GGUF"
        fb_res["shipped_v4_1_error"] = primary_err
        fb_res["instructions"] = (
            [
                f"Downloaded public base Qwen3-0.6B-Q4_0 fallback. For shipped v4.1 parity "
                f"(SHA-256 {SHIPPED_LLM_SHA256[:16]}...), authenticate HF_TOKEN for {HF_MODELS_REPO}."
            ]
            if fb_res["ok"]
            else [
                "Offline or network unavailable. VehicleGPT deterministic inference runs with zero downloads: "
                "python3 -m demo.infer --suite brief5"
            ]
        )
        return fb_res

    return {
        "ok": False,
        "action": "auth_or_network_required",
        "variant": None,
        "shipped_v4_1_verified": False,
        "dest": str(shipped_dest),
        "error": primary_err,
        "instructions": [
            f"1. Set HF_TOKEN with read access to {HF_MODELS_REPO} and re-run: "
            f"python3 scripts/setup_models.py --download-llm --dir {models_dir}",
            f"2. Or omit --require-shipped-v4-1 to auto-fetch our public zero-auth fine-tuned "
            f"VehicleGPT Qwen3-0.6B v3 from https://huggingface.co/{HF_PUBLIC_MODELS_REPO}.",
            "3. Or run completely offline without a GGUF: python3 -m demo.infer --suite brief5",
        ],
    }


def download_voice(voice_dir: Path, *, timeout: float = 180.0) -> dict[str, Any]:
    """Download and SHA-256-verify all shipped offline voice assets (no HF_TOKEN needed)."""
    results: list[dict[str, Any]] = []
    ok_all = True
    for spec in SHIPPED_VOICE_ASSETS:
        dest = voice_dir / spec.relative_path
        res = download_file_verified(
            spec.url,
            dest,
            spec.sha256,
            spec.size_bytes,
            timeout=timeout,
        )
        res["asset_id"] = spec.asset_id
        res["group"] = spec.group
        results.append(res)
        if not res["ok"]:
            ok_all = False
    return {
        "ok": ok_all,
        "voice_dir": str(voice_dir),
        "downloaded_or_verified": sum(1 for r in results if r["ok"]),
        "total": len(results),
        "results": results,
        "instructions": (
            []
            if ok_all
            else [
                "Some voice assets could not be downloaded (offline or network error). "
                "Re-run `python3 scripts/setup_models.py --download-voice` once online; "
                "already-verified files are skipped idempotently."
            ]
        ),
    }


def format_human_report(inv: dict[str, Any]) -> str:
    """Format a concise, judge-friendly terminal readiness table."""
    lines = [
        "=== VehicleGPT Model & Offline Inference Readiness ===",
        f"Models dir : {inv['models_dir']}",
        f"Voice dir  : {inv['voice_dir']}",
        f"HF auth    : {'present (' + inv['hf_auth']['token_source'] + ')' if inv['hf_auth']['token_present'] else 'absent (offline / public-only mode)'}",
        "",
        f"{'Component':<22} | {'Status':<8} | Details",
        "-" * 78,
    ]
    comps = inv["components"]
    detail_map = {
        "text_llm": (
            f"variant={comps['text_llm']['active_variant'] or 'none'}, "
            f"v4.1_sha256={'OK' if comps['text_llm']['shipped_v4_1_verified'] else 'NO'}, "
            f"llama-server={'OK' if comps['text_llm']['llama_server_found'] else 'MISSING'}"
        ),
        "deterministic_router": "L3 CalibratedFastRouter + SQL tools + Spotlight + Safety Override",
        "offline_asr": (
            f"assets={'OK' if comps['offline_asr']['assets_ready'] else 'MISSING'} "
            f"({comps['offline_asr']['active_engine'] or 'none'}), "
            f"sherpa_onnx={'OK' if comps['offline_asr']['runtime_installed'] else 'MISSING'}"
        ),
        "vad": (
            f"assets={'OK' if comps['vad']['assets_ready'] else 'MISSING'} "
            f"({comps['vad']['engine'] or 'none'}), "
            f"sherpa_onnx={'OK' if comps['vad']['runtime_installed'] else 'MISSING'}"
        ),
        "offline_tts": (
            f"assets={'OK' if comps['offline_tts']['assets_ready'] else 'MISSING'} "
            f"({comps['offline_tts']['engine'] or 'none'}), "
            f"sherpa_onnx={'OK' if comps['offline_tts']['runtime_installed'] else 'MISSING'}"
        ),
        "can_ids": "cansec + cyber_physical offline replay",
        "eavr": "demo.eavr_engine + qsig + diag Bayesian EIG",
        "cel": "cel Claim-Evidence Ledger SHA-256 numeric provenance",
    }
    for name, c in comps.items():
        badge = "READY" if c["ready"] else "PENDING"
        lines.append(f"{name:<22} | {badge:<8} | {detail_map.get(name, '')}")
    summ = inv["summary"]
    lines.append("-" * 78)
    lines.append(
        f"Ready: {summ['ready_components']}/{summ['total_components']} components | "
        f"Offline deterministic: {'YES' if summ['offline_deterministic_ready'] else 'NO'} | "
        f"Live LLM: {'YES' if summ['full_llm_ready'] else 'NO'} | "
        f"Live Voice: {'YES' if summ['full_voice_ready'] else 'NO'}"
    )
    if summ["actionable_steps"]:
        lines.append("")
        lines.append("Next steps:")
        for step in summ["actionable_steps"]:
            lines.append(f"  - {step}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="Verify checksums and print readiness inventory")
    ap.add_argument("--download-llm", action="store_true", help="Download and verify the GGUF LLM")
    ap.add_argument("--download-voice", action="store_true", help="Download and verify offline voice assets")
    ap.add_argument("--all", action="store_true", help="Download and verify both LLM and voice assets")
    ap.add_argument("--dir", default=str(ROOT / "models"), help="Base models directory (default: models/)")
    ap.add_argument("--voice-dir", default=None, help="Explicit voice models directory override")
    ap.add_argument("--llm-path", default=None, help="Explicit GGUF file path override")
    ap.add_argument("--llama-binary", default=None, help="Explicit llama-server binary path override")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON inventory to stdout")
    ap.add_argument("--no-verify-hash", action="store_true", help="Skip SHA-256 computation during --check")
    ap.add_argument(
        "--allow-public-finetuned-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Auto-fallback to public zero-auth fine-tuned VehicleGPT checkpoint on "
            f"{HF_PUBLIC_MODELS_REPO} when private {HF_MODELS_REPO} is unauthenticated (default: on)"
        ),
    )
    ap.add_argument(
        "--public-checkpoint",
        choices=("v3", "fastcall"),
        default="v3",
        help="Public fine-tuned checkpoint to fetch on fallback (default: v3)",
    )
    ap.add_argument(
        "--require-shipped-v4-1",
        action="store_true",
        help="Disable public fallbacks and require exact shipped v4.1 GGUF from vhmaadhav/vehiclegpt-models",
    )
    ap.add_argument(
        "--allow-public-base-fallback",
        action="store_true",
        help="Fallback to public Apache-2.0 Qwen3-0.6B-Q4_0.gguf when fine-tuned downloads are unavailable",
    )
    ap.add_argument("--strict", action="store_true", help="Exit 1 if any component is not ready")
    ap.add_argument("--timeout", type=float, default=180.0, help="HTTP timeout per asset in seconds")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    models_dir = Path(args.dir)
    voice_dir = Path(args.voice_dir) if args.voice_dir else None
    llm_path = Path(args.llm_path) if args.llm_path else None
    llama_bin = Path(args.llama_binary) if args.llama_binary else None

    do_llm = bool(args.download_llm or args.all)
    do_voice = bool(args.download_voice or args.all)
    actions: dict[str, Any] = {}
    rc = 0

    if do_llm:
        allow_pub_ft = bool(args.allow_public_finetuned_fallback and not args.require_shipped_v4_1)
        allow_pub_base = bool(args.allow_public_base_fallback and not args.require_shipped_v4_1)
        llm_dl = download_llm(
            models_dir,
            allow_public_finetuned_fallback=allow_pub_ft,
            allow_public_base_fallback=allow_pub_base,
            public_checkpoint=args.public_checkpoint,
            timeout=args.timeout,
        )
        actions["download_llm"] = llm_dl
        if not llm_dl["ok"]:
            rc = 2

    if do_voice:
        eff_voice = _discover_voice_dir(models_dir, explicit=voice_dir)
        voice_dl = download_voice(eff_voice, timeout=args.timeout)
        actions["download_voice"] = voice_dl
        if not voice_dl["ok"]:
            rc = 2

    inv = build_inventory(
        models_dir,
        voice_dir=voice_dir,
        llm_path=llm_path,
        llama_binary=llama_bin,
        verify_hashes=not args.no_verify_hash,
    )
    if actions:
        inv["actions"] = actions

    if args.json:
        print(json.dumps(inv, indent=2, ensure_ascii=False))
    else:
        print(format_human_report(inv))
        for name, act in actions.items():
            status = "OK" if act.get("ok") else f"INCOMPLETE ({act.get('error', 'see details')})"
            print(f"\n[{name}] {status}")
            for line in act.get("instructions") or []:
                print(f"  {line}")

    if args.strict and inv["summary"]["ready_components"] < inv["summary"]["total_components"]:
        return 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
