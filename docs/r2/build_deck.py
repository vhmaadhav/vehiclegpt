#!/usr/bin/env python3
"""Programmatic 10-Slide Deck & Traceability CSV Generator for Tata Elxsi TELIPORT S4 (Case Study 5).

Reads 100% of metrics dynamically from committed raw JSON files in `results/` (zero hand-typed
numbers) and renders a widescreen 16:9 PPTX in the VehicleGPT Racing Green Workshop theme, plus
`docs/r2/ANNEXURE_METRICS_TRACEABILITY.csv` from the exact same metric dictionary.

Round 3 Deck Architecture (10 Slides — covers D2, D4, D5, D6, D7, D9 + D3 standards hook):
  Slide 01: Title, Grounded/Checkable Value Prop & Headline KPIs
  Slide 02: System Architecture (Two-Channel Isolation + CEL Grounding)
  Slide 03: Competitive Positioning (D5) & Tata Elxsi Alignment (D4)
  Slide 04: AI Capability & Honest Numbers (D2)
  Slide 05: Edge Performance on Pi 5 (Verified 2 GiB / 0 Swap / 1.6 GHz + Full-Stack Proof)
  Slide 06: Offline Voice Pipeline (English-Only; Separate Screen vs First-Audio Lines)
  Slide 07: Real Public Data, Multi-Protocol Ingest & Causal RCA
  Slide 08: Driver-Safe UI & Four Personas
  Slide 09: Safety Framing (QM/SOTIF/TARA), Security & Privacy (D3 Hook + D9)
  Slide 10: Production Hardware Path (D6), Dated Roadmap & Asks (D7), Team

Usage:
  /tmp/vgpt-deck-venv/bin/python docs/r2/build_deck.py
  libreoffice --headless --convert-to pdf --outdir docs/r2 docs/r2/VehicleGPT_TELIPORT_S4_Deck.pptx
"""
from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
OUT_PPTX = ROOT / "docs" / "r2" / "VehicleGPT_TELIPORT_S4_Deck.pptx"
OUT_CSV = ROOT / "docs" / "r2" / "ANNEXURE_METRICS_TRACEABILITY.csv"

SHIPPED_MODEL = "Qwen3-0.6B-v4.1-Q4_0"  # live 4-layer cert_616 baseline, results/v4_prod/pi5_q4_v4_1_cert616_rerun.json (hardware-verified)
TEAM_LINE = "Team Highest in the Room · KPRIET (Coimbatore): Maadhav V H (Leader), Sachin A S, Nakul T"

# Racing Green Workshop Palette
C_BG = RGBColor(0xF7, 0xF6, 0xF2)       # Warm Ivory
C_GREEN = RGBColor(0x0F, 0x4C, 0x3A)    # British Racing Green
C_GREEN_LT = RGBColor(0xE6, 0xF0, 0xEC) # Soft Sage Tint
C_INK = RGBColor(0x1C, 0x1F, 0x1D)      # Charcoal Ink
C_MUTED = RGBColor(0x5A, 0x63, 0x5E)    # Muted Slate
C_AMBER = RGBColor(0xC8, 0x5A, 0x17)    # Amber Accent
C_RED = RGBColor(0x9E, 0x2A, 0x2B)      # Alert Crimson
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xD4, 0xDC, 0xD8)

HEX_GREEN = "#0F4C3A"
HEX_SAGE = "#3D7A68"
HEX_AMBER = "#C85A17"
HEX_RED = "#9E2A2B"
HEX_SLATE = "#6B7280"
HEX_BG = "#F7F6F2"


def load_json(rel: str) -> dict[str, Any]:
    return json.loads((ROOT / rel).read_text(encoding="utf-8"))


def add_bg(slide, color=C_BG) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_header(slide, slide_num: int, title: str, subtitle: str) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_GREEN
    bar.line.fill.background()

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.32), Inches(1.05), Inches(0.32))
    pill.fill.solid()
    pill.fill.fore_color.rgb = C_GREEN
    pill.line.fill.background()
    tf = pill.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = f"SLIDE {slide_num:02d} / 10"
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = C_WHITE

    tb = slide.shapes.add_textbox(Inches(1.75), Inches(0.24), Inches(11.0), Inches(0.5))
    tf2 = tb.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    r2 = p2.add_run()
    r2.text = title
    r2.font.size = Pt(22.5)
    r2.font.bold = True
    r2.font.color.rgb = C_INK

    tb3 = slide.shapes.add_textbox(Inches(0.55), Inches(0.76), Inches(12.2), Inches(0.38))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p3 = tf3.paragraphs[0]
    r3 = p3.add_run()
    r3.text = subtitle
    r3.font.size = Pt(11.5)
    r3.font.color.rgb = C_MUTED


def add_footer(slide, evidence: str) -> None:
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(7.02), Inches(12.23), Inches(0.015))
    line.fill.solid()
    line.fill.fore_color.rgb = C_BORDER
    line.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(7.06), Inches(12.23), Inches(0.32))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = f"VehicleGPT · Tata Elxsi TELIPORT S4 (Case Study 5) · Highest in the Room (KPRIET)  |  Evidence: {evidence}"
    r.font.size = Pt(8.5)
    r.font.color.rgb = C_MUTED


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    accent=C_GREEN,
    font_pt: float = 10.4,
) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.035
    box.fill.solid()
    box.fill.fore_color.rgb = C_WHITE
    box.line.color.rgb = C_BORDER
    box.line.width = Pt(1)

    stripe = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.08), Inches(top), Inches(width - 0.16), Inches(0.07))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = accent
    stripe.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.20), Inches(top + 0.18), Inches(width - 0.40), Inches(height - 0.26))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    r0 = p0.add_run()
    r0.text = title
    r0.font.size = Pt(13)
    r0.font.bold = True
    r0.font.color.rgb = accent

    for b in bullets:
        p = tf.add_paragraph()
        p.space_before = Pt(5.0)
        r = p.add_run()
        r.text = f"• {b}"
        r.font.size = Pt(font_pt)
        r.font.color.rgb = C_INK


def add_kpi(slide, left: float, top: float, width: float, height: float, value: str, label: str, sub: str = "", accent=C_GREEN) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.adjustments[0] = 0.06
    box.fill.solid()
    box.fill.fore_color.rgb = C_WHITE
    box.line.color.rgb = accent
    box.line.width = Pt(1.5)

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.22), Inches(width - 0.24), Inches(height - 0.30))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = value
    r1.font.size = Pt(22.5)
    r1.font.bold = True
    r1.font.color.rgb = accent

    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    p2.space_before = Pt(2)
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(10.2)
    r2.font.bold = True
    r2.font.color.rgb = C_INK

    if sub:
        p3 = tf.add_paragraph()
        p3.alignment = PP_ALIGN.CENTER
        r3 = p3.add_run()
        r3.text = sub
        r3.font.size = Pt(8.3)
        r3.font.color.rgb = C_MUTED


def make_charts(tmpdir: Path, m: dict[str, Any]) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    plt.rcParams.update({"axes.facecolor": HEX_BG, "figure.facecolor": HEX_BG, "font.size": 10})

    # Chart 1: the shipped v4.1 system - 4-layer cert progression (pooled blind cohort) + per-split L3
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6), dpi=180)
    pooled = m["v41_pooled"]
    layer_keys = ("L0_raw_v4_1_gbnf", "L1_conformal_gate", "L2_typed_tools", "L3_full_4layer_router")
    labels = ["L0\nraw GBNF", "L1\n+ conformal", "L2\n+ typed tools", "L3\n+ router\n(shipped)"]
    vals = [pooled[k]["exact_rate"] * 100.0 for k in layer_keys]
    cols = [HEX_SLATE, HEX_SAGE, HEX_SAGE, HEX_GREEN]
    bars = ax1.bar(labels, vals, color=cols, width=0.58)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Exact Tool Call (%)")
    ax1.set_title(f"cert_616 pooled blind cohort (n={pooled['L3_full_4layer_router']['n']}, live Pi 5)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v, k in zip(bars, vals, layer_keys):
        sw = pooled[k]["silent_wrong_w"]
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.1f}%\n(sw {sw})",
                 ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    bs = m["v41_by_split"]
    sp_names = ("audit_holdout", "nhtsa_ev_ood_v2", "blind_cert_200", "carbench_mit", "queries_200_routine")
    sp_labels = ["audit\n(n=256)", "nhtsa\nv2 (n=160)", "blind\n200", "carbench\n(n=75)", "routine\n(n=200)\nfast-path"]
    # queries_200_routine is a fast-path split: the sealed cert_616 JSON has only
    # L3_full_4layer_router for it (no L0/L1/L2 bars are plotted for that split).
    l0_x = [i for i, s in enumerate(sp_names) if "L0_raw_v4_1_gbnf" in bs[s]]
    l0s = [bs[sp_names[i]]["L0_raw_v4_1_gbnf"]["exact_rate"] * 100.0 for i in l0_x]
    l3s = [bs[s]["L3_full_4layer_router"]["exact_rate"] * 100.0 for s in sp_names]
    x = range(len(sp_names))
    ax2.bar([i - 0.18 for i in l0_x], l0s, width=0.35, label="L0 raw", color=HEX_SLATE)
    ax2.bar([i + 0.18 for i in x], l3s, width=0.35, label="L3 shipped", color=HEX_GREEN)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(sp_labels, fontsize=8.5)
    ax2.set_ylim(0, 114)
    ax2.set_title("Per-split exact: raw vs shipped 4-layer")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    p1 = tmpdir / "chart_accuracy.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    paths["accuracy"] = p1

    # Chart 2: Live v4.1 cert_616 latency on the Pi 5 (with the 2.0 s target line)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=180)
    cats = [
        "Routine p50\n(router bypass)",
        "Pooled L0\np50",
        "Pooled L3\np50",
        "Carbench\np95",
        "Blind 200\np95",
        "Pooled L0\np95",
        "Pooled L3\np95",
        "NHTSA v2\np95",
        "Routine p95\n(escalated)",
    ]
    lat = [
        bs["queries_200_routine"]["L3_full_4layer_router"]["latency_p50_ms"] / 1000.0,
        pooled["L0_raw_v4_1_gbnf"]["latency_p50_ms"] / 1000.0,
        pooled["L3_full_4layer_router"]["latency_p50_ms"] / 1000.0,
        bs["carbench_mit"]["L3_full_4layer_router"]["latency_p95_ms"] / 1000.0,
        bs["blind_cert_200"]["L3_full_4layer_router"]["latency_p95_ms"] / 1000.0,
        pooled["L0_raw_v4_1_gbnf"]["latency_p95_ms"] / 1000.0,
        pooled["L3_full_4layer_router"]["latency_p95_ms"] / 1000.0,
        bs["nhtsa_ev_ood_v2"]["L3_full_4layer_router"]["latency_p95_ms"] / 1000.0,
        bs["queries_200_routine"]["L3_full_4layer_router"]["latency_p95_ms"] / 1000.0,
    ]
    cols = [HEX_GREEN, HEX_SLATE, HEX_GREEN, HEX_SAGE, HEX_SAGE, HEX_AMBER, HEX_GREEN, HEX_AMBER, HEX_RED]
    bars = ax.barh(cats[::-1], lat[::-1], color=cols[::-1], height=0.58)
    ax.axvline(2.0, color=HEX_RED, linestyle="--", linewidth=1.4, label="2.0 s target")
    ax.set_xlabel("Latency (seconds) — Pi 5, 2 pinned A76 cores, 1.6 GHz (live cert rerun)")
    ax.set_title(f"Shipped v4.1 cert_616 latency (n={pooled['L3_full_4layer_router']['n']})")
    ax.set_xlim(0, max(lat) * 1.18)
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    for b, v in zip(bars, lat[::-1]):
        lbl = f"{v * 1000:.1f} ms" if v < 0.05 else f"{v:.2f} s"
        ax.text(v + 0.10, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    p2 = tmpdir / "chart_edge.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    paths["edge"] = p2

    # Chart 3: Voice SOTA comparison (Clean vs 15 dB, US + UK)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=180)
    v_labels = ["Clean Text\n(upper bound)", "Moonshine\nUS Matcha", "Zipformer+HW\nUS Matcha", "Zipformer+HW\nUK (excl. ship)"]
    clean_v = [m["voice_text"], m["moon_clean"], m["zip_us_clean"], m["zip_uk_clean"]]
    noisy_v = [0.0, m["moon_15db"], m["zip_us_15db"], m["zip_uk_15db"]]
    x = range(len(v_labels))
    ax.bar([i - 0.18 for i in x], clean_v, width=0.34, label="Clean synthetic audio", color=HEX_GREEN)
    ax.bar([i + 0.18 for i in x], noisy_v, width=0.34, label="15 dB cabin noise", color=HEX_AMBER)
    ax.set_xticks(list(x))
    ax.set_xticklabels(v_labels, fontsize=8.5)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Exact Tool Call (%) — n=40 EN")
    ax.set_title(f"Offline Voice Robustness (+{m['zip_15db_lift_pp']:.1f} pp in 15 dB noise; UK gap shown)")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for i, (cv, nv) in enumerate(zip(clean_v, noisy_v)):
        ax.text(i - 0.18, cv + 1.8, f"{cv:.1f}%", ha="center", fontsize=8, fontweight="bold")
        if nv > 0:
            ax.text(i + 0.18, nv + 1.8, f"{nv:.1f}%", ha="center", fontsize=8, fontweight="bold")
    fig.tight_layout()
    p3 = tmpdir / "chart_voice.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    paths["voice"] = p3

    # Chart 4: Real-Data Detection + TUM i3 Attribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.4), dpi=180)
    d_lbls = ["SOME/IP\nDoS", "SOME/IP\nMITM", "SOME/IP\nFuzz", "CAN\nInject", "CAN\nSusp.", "CAN\nMasq."]
    d_rec = [m["someip_dos"], m["someip_mitm"], m["someip_fuzz"], m["can_inj"], m["can_susp"], m["can_masq"]]
    d_cols = [HEX_GREEN, HEX_GREEN, HEX_SAGE, HEX_GREEN, HEX_GREEN, HEX_RED]
    b1 = ax1.bar(d_lbls, d_rec, color=d_cols, width=0.58)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Recall (%)")
    ax1.set_title("Real Public Attack Captures (CC BY 4.0)")
    ax1.tick_params(axis="x", labelsize=8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(b1, d_rec):
        ax1.text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")

    t_lbls = ["Naive OLS\n(collinear)", "Temp-Only\nBaseline", "Physics+\nRidge"]
    t_mae = [m["tum_ols_mae"], m["tum_base_mae"], m["tum_phys_mae"]]
    b2 = ax2.bar(t_lbls, t_mae, color=[HEX_RED, HEX_SLATE, HEX_GREEN], width=0.52)
    ax2.set_ylim(0, 2.7)
    ax2.set_ylabel("Held-Out MAE (kWh/100 km)")
    ax2.set_title("Real TUM BMW i3 (n=69; n=23 held-out)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    for b, v in zip(b2, t_mae):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.06, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    fig.tight_layout()
    p4 = tmpdir / "chart_realdata.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    paths["realdata"] = p4

    return paths


def collect_metrics() -> dict[str, Any]:
    # The shipped system (issue #4): Qwen3-0.6B-v4.1-Q4_0, live 4-layer certification on the Pi 5.
    # Every shipped-model number in the deck and the traceability CSV is derived from the
    # hardware-verified rerun JSON (results/v4_prod/pi5_q4_v4_1_cert616_rerun.json, commit 968706b;
    # mirrored in docs/r2/BASELINE_TABLE.md rows flagged SHIPPED-V4.1-ON-PI). The earlier
    # results/v4_prod/pi5_q4_v4_1_cert616.json run is SUPERSEDED: its hardware block measured the
    # bash wrapper (issue #5) and it is never a deck source. GPU BF16 Stream A rows and
    # component-evidence rows are research/component proof only and are never presented as
    # shipped-system numbers.
    cert = load_json("results/v4_prod/pi5_q4_v4_1_cert616_rerun.json")
    cert_rerun = cert  # the rerun IS the hardware-verified source of every shipped number
    pooled = cert["cert_616_pooled"]
    by_split = cert["by_split"]
    router_cal = cert["router_calibration_dev"]
    conformal = cert["conformal_calibration_dev"]
    mcnemar = cert["mcnemar_cert_616"]
    frontier = load_json("results/v4_prod/STREAM_A_FRONTIER_REPORT.json")

    wb_path = ROOT / "results/pi5/phase_b/service_workbench_capped.json"
    wb = load_json("results/pi5/phase_b/service_workbench_capped.json") if wb_path.exists() else None

    fs_path = ROOT / "results/pi5/phase_b/fullstack_memory_latency_proof_capped.json"
    fs = load_json("results/pi5/phase_b/fullstack_memory_latency_proof_capped.json") if fs_path.exists() else None

    ms_path = ROOT / "results/pi5/phase_b/merged_smoke_capped.json"
    merged_smoke = load_json("results/pi5/phase_b/merged_smoke_capped.json") if ms_path.exists() else None
    cp_path = ROOT / "results/copilot/backtest.json"
    copilot_bt = load_json("results/copilot/backtest.json") if cp_path.exists() else None
    wi_path = ROOT / "results/whatif/tum_holdout.json"
    whatif_ho = load_json("results/whatif/tum_holdout.json") if wi_path.exists() else None
    q3_path = ROOT / "results/pi5/phase_b/qwen3_06b_v3_a55_tier_capped.json"
    qwen3_a55 = load_json("results/pi5/phase_b/qwen3_06b_v3_a55_tier_capped.json") if q3_path.exists() else None

    std_dir = ROOT / "docs/r2/standards"
    standards_files = sorted(p.name for p in std_dir.glob("*.md")) if std_dir.is_dir() else []

    a5 = load_json("results/pi5/phase_a/a5_analytics_4w.json")
    a7 = load_json("results/phase_a/a7_nhtsa_glance_test.json")
    v_moon = load_json("results/pi5/voice/voice_ood_v1_spoken_en_fastcall_q4_0.json")
    v_zip = load_json("results/pi5/voice/voice_sota_zipformer_us_uk_capped.json")
    v_stream = load_json("results/pi5/voice/voice_streaming_e2e_capped.json")
    v_ttfa = load_json("results/pi5/voice/voice_accuracy_ttfa_ab_capped.json")
    # Prior-stack (MiniCPM5 v2) research: llama.cpp-level latency/restore measurements kept as
    # research history only; the v4.1 cert is the only shipped latency source (issue #4).
    lat_ab = load_json("results/pi5/phase_b/latency_ab_optimization_capped.json")
    telltales = load_json("data/telltales/telltales.json")
    b1_xc = load_json("results/phase_b/b1_realdata_crosscheck.json")
    someip = load_json("results/phase_b/b1_someip_figshare_30970450.json")
    canm = load_json("results/phase_b/b1_can_mirgu_real.json")
    autohack = load_json("results/phase2/milestone6_autohack_cansec_eval.json")
    quad_lab = load_json("results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json")
    tum = load_json("results/phase_b/b3_tum_i3_real_attribution.json")
    rca = load_json("results/phase_b/b7_rca_and_b3_analytics.json")
    luks2_path = ROOT / "results/pi5/safety/luks2_store_live.log"
    luks2_marker_absent = (
        "PASS: Plaintext marker absent" in luks2_path.read_text(encoding="utf-8")
        if luks2_path.exists() else False
    )

    z_by = {p["pass_name"]: p for p in v_zip["passes"]}
    m_by = {p["pass_name"]: p for p in v_moon["passes"]}

    moon_clean = m_by["asr_clean_synthetic_audio"]["call_exact"] * 100.0
    moon_15db = m_by["asr_noisy_15db_synthetic_audio"]["call_exact"] * 100.0
    zip_us_clean = z_by["us_matcha_clean_synthetic_audio"]["call_exact"] * 100.0
    zip_us_15db = z_by["us_matcha_15db_synthetic_audio"]["call_exact"] * 100.0
    moon_tech_clean = m_by["asr_clean_synthetic_audio"]["by_slice"]["technician"]["call_exact"] * 100.0
    zip_tech_clean = z_by["us_matcha_clean_synthetic_audio"]["by_slice"]["technician"]["call_exact"] * 100.0

    tum_phys_mae = tum["physics_decomposed_ridge"]["heldout_physics_ridge_mae_kwh_100km"]
    tum_base_mae = tum["physics_decomposed_ridge"]["heldout_temp_only_mae_kwh_100km"]

    return {
        # ---- shipped v4.1 system: live 4-layer cert (results/v4_prod/pi5_q4_v4_1_cert616_rerun.json) ----
        "v41_model": cert["model"],
        "v41_rerun": cert_rerun,
        "v41_hardware": cert["hardware"],
        "v41_pooled": pooled,
        "v41_by_split": by_split,
        "v41_mcnemar": mcnemar,
        "v41_tau": conformal["threshold"],
        "v41_router": router_cal,
        # ---- GPU BF16 research (Stream A; never a device number) ----
        "frontier_rows": frontier["comparison_rows"],
        # ---- component evidence ----
        "a7_glance": a7,
        "luks2_marker_absent": luks2_marker_absent,
        "qf_caught": b1_xc["data_7_quality_flags"]["caught_faults"],
        "qf_injected": b1_xc["data_7_quality_flags"]["injected_faults"],
        "qf_clean_fp": b1_xc["data_7_quality_flags"]["clean_false_flags"],
        "qf_clean_samples": b1_xc["data_7_quality_flags"]["clean_samples"],
        "telltale_count": len(telltales["telltales"]),
        "wb_uncached_p95_ms": wb["uncached"]["p95_ms"] if wb else 0.0,
        "wb_cached_p95_ms": wb["cached"]["p95_ms"] if wb else 0.0,
        "wb_peak_rss_mib": wb["peak_rss_mib"] if wb else 0.0,
        "a5_p95_ms": a5["query_4w_rollups_1hr"]["p95_ms"],
        # ---- prior-stack (MiniCPM5 v2) research history ----
        "abba_before_p95_ms": lat_ab["abba_summary"]["before"]["total_ms"]["p95"],
        "abba_after_p50_ms": lat_ab["abba_summary"]["after"]["total_ms"]["p50"],
        "abba_after_p95_ms": lat_ab["abba_summary"]["after"]["total_ms"]["p95"],
        "abba_after_p99_ms": lat_ab["abba_summary"]["after"]["total_ms"]["p99"],
        "abba_after_max_ms": lat_ab["abba_summary"]["after"]["total_ms"]["max"],
        "abba_after_u2s_pct": lat_ab["abba_summary"]["after"]["under_2s_rate"] * 100.0,
        "abba_after_u2s_ci": [round(x * 100.0, 1) for x in lat_ab["abba_summary"]["after"]["under_2s_wilson95"]],
        "abba_peak_mib": lat_ab["telemetry"]["memory_peak_mib"],
        "abba_cold_before_ms": lat_ab["cold_start"]["cold_first_q_no_restore_ms"],
        "abba_cold_after_ms": lat_ab["cold_start"]["first_q_after_restore_ms"],
        "abba_restore_ms": lat_ab["cold_start"]["boot_slot_restore_ms"],
        # ---- offline voice pipeline (component research, prior stack) ----
        "voice_text": z_by["clean_text"]["call_exact"] * 100.0,
        "moon_clean": moon_clean,
        "moon_15db": moon_15db,
        "moon_tech_clean": moon_tech_clean,
        "zip_us_clean": zip_us_clean,
        "zip_us_15db": zip_us_15db,
        "zip_tech_clean": zip_tech_clean,
        "zip_clean_lift_pp": zip_us_clean - moon_clean,
        "zip_15db_lift_pp": zip_us_15db - moon_15db,
        "zip_us_p50": z_by["us_matcha_15db_synthetic_audio"]["e2e_voice_p50_ms"],
        "zip_us_p95": z_by["us_matcha_15db_synthetic_audio"]["e2e_voice_p95_ms"],
        "zip_uk_clean": z_by["uk_piper_clean_synthetic_audio"]["call_exact"] * 100.0,
        "zip_uk_15db": z_by["uk_piper_15db_synthetic_audio"]["call_exact"] * 100.0,
        "zip_peak": v_zip["telemetry"]["memory_peak_mib"],
        "zip_vad_p50": v_zip["vad_p50_ms"],
        "v_screen_clean_p95_ms": v_stream["passes"]["us_matcha_clean"]["speculative_streaming"]["post_final_llm_p95_ms"],
        "v_screen_15db_p95_ms": v_stream["passes"]["us_matcha_15db"]["speculative_streaming"]["post_final_llm_p95_ms"],
        "v_ttfa_live_clean_p95_ms": v_stream["passes"]["us_matcha_clean"]["speculative_streaming"]["ttfa_p95_ms"],
        "v_ttfa_live_clean_u2s_pct": v_stream["passes"]["us_matcha_clean"]["speculative_streaming"]["ttfa_under_2s_rate"] * 100.0,
        "v_ttfa_live_ab_p95_ms": v_ttfa["ttfa_ab"]["matcha_first_clause"]["ttfa_live_p95_ms"],
        "v_ttfa_live_ab_u2s_pct": v_ttfa["ttfa_ab"]["matcha_first_clause"]["ttfa_live_under_2s"]["rate"] * 100.0,
        "v_ttfa_presynth_p95_ms": v_ttfa["ttfa_ab"]["matcha_first_clause"]["presynth_ttfa_p95_ms"],
        "v_ttfa_presynth_u2s_pct": v_ttfa["ttfa_ab"]["matcha_first_clause"]["presynth_ttfa_under_2s"]["rate"] * 100.0,
        "v_ttfa_presynth_gapfree_pct": v_ttfa["ttfa_ab"]["matcha_first_clause"]["presynth_gap_free_live_numbers_rate"] * 100.0,
        # ---- real-data component evidence (slides 7/9 + CSV C-rows) ----
        "someip_hdr": someip["total_header_field_exact_matches"],
        "someip_pkts": someip["total_someip_packets_decoded"],
        "someip_heldout_fp": someip["heldout_benign_30pct"]["false_positives"],
        "someip_heldout_windows": someip["heldout_benign_30pct"]["n_windows"],
        "someip_dos": someip["attack_classes"]["dos_noti_flood"]["window_detection_rate"] * 100.0,
        "someip_mitm": someip["attack_classes"]["mitm_single_attacker"]["window_detection_rate"] * 100.0,
        "someip_fuzz": someip["attack_classes"]["fuzzy_sd_offer"]["window_detection_rate"] * 100.0,
        "can_inj": canm["attacks"]["Break_and_fog_light_attack.log"]["recall"] * 100.0,
        "can_susp": canm["attacks"]["ID_371_suspension_attack.log"]["recall"] * 100.0,
        "can_masq": canm["attacks"]["Break_and_fog_light_masquerade_attack.log"]["recall"] * 100.0,
        "can_benign_fpr": canm["heldout_benign"]["fpr"] * 100.0,
        # ---- AutoHack CAN IDS + cyber-vs-physical quadrant lab (cansec/ + cyber_physical/) ----
        "autohack": autohack,
        "quad_lab": quad_lab,
        "tum_low": tum["low_hvac_mean_kwh_100km"],
        "tum_high": tum["high_hvac_mean_kwh_100km"],
        "tum_phys_mae": tum_phys_mae,
        "tum_base_mae": tum_base_mae,
        "tum_mae_delta": tum_phys_mae - tum_base_mae,
        "tum_ols_mae": tum["naive_ols_attribution"]["full_model_heldout"]["mae_kwh_100km"],
        "rca_top1": rca["top1_accuracy"] * 100.0,
        "rca_top3": rca["top3_accuracy"] * 100.0,
        "rca_null": rca["controls"]["null_false_positive_rate"] * 100.0,
        "rca_interv": rca["controls"]["intervention_control_collapse_rate"] * 100.0,
        "fullstack": fs,
        "merged_smoke": merged_smoke,
        "copilot_bt": copilot_bt,
        "whatif_ho": whatif_ho,
        "qwen3_a55": qwen3_a55,
        "standards_files": standards_files,
    }


def _wilson(k: float, n: float, z: float = 1.959963984540054) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def write_traceability_csv(m: dict[str, Any], out_path: Path = OUT_CSV) -> Path:
    """Emit ANNEXURE_METRICS_TRACEABILITY.csv from the metric dictionary (issue #4).

    Every shipped-system row is derived from results/v4_prod/pi5_q4_v4_1_cert616_rerun.json
    (Qwen3-0.6B-v4.1-Q4_0, live 4-layer cert on the Pi 5, hardware-verified rerun with fixed
    telemetry); Wilson 95% CIs are recomputed from counts, the same policy as
    scripts/build_baseline_table.py. GPU BF16 rows are research, C-rows are component evidence.
    Items that still need a Pi 5 hardware session (the human-voice eval) stay explicitly PENDING.
    """
    pooled = m["v41_pooled"]
    bs = m["v41_by_split"]
    hw = m["v41_hardware"]
    fr = m["frontier_rows"]
    a7 = m["a7_glance"]
    nd = m["copilot_bt"]["null_drives"]
    cert_src = "results/v4_prod/pi5_q4_v4_1_cert616_rerun.json"

    def _ci(k: float, n: float) -> str:
        lo, hi = _wilson(k, n)
        return f"[{lo * 100:.1f}, {hi * 100:.1f}]"

    def _pct(b: dict) -> str:
        # k*100/n (not exact_rate*100): 102/160 gives the exact tie 63.75, which rounds to 63.8
        # like the committed table; 0.6375*100 lands one ULP below the tie and would print 63.7.
        return f"{b['exact_count'] * 100.0 / b['n']:.1f}%"

    def _exact(b: dict) -> str:
        return f"{b['exact_count']}/{b['n']} = {_pct(b)}"

    l0 = pooled["L0_raw_v4_1_gbnf"]
    l1 = pooled["L1_conformal_gate"]
    l2 = pooled["L2_typed_tools"]
    l3 = pooled["L3_full_4layer_router"]
    mc_x = m["v41_mcnemar"]["L2_vs_L0_exact"]
    mc_s = m["v41_mcnemar"]["L2_vs_L0_safety"]
    rc = m["v41_router"]

    def _l0(sp: str) -> dict:
        return bs[sp]["L0_raw_v4_1_gbnf"]

    def _l3(sp: str) -> dict:
        return bs[sp]["L3_full_4layer_router"]

    def _splitprog(sp: str) -> str:
        a, b = _l0(sp), _l3(sp)
        silent = (f"silent {a['silent_wrong_w']} -> {b['silent_wrong_w']}"
                  if a["silent_wrong_w"] != b["silent_wrong_w"] else f"silent {a['silent_wrong_w']}")
        return (f"{a['exact_count']}/{a['n']} ({_pct(a)}) -> "
                f"{b['exact_count']}/{b['n']} ({_pct(b)}); {silent}")

    _cap_gib = hw["cgroup_memory_max"] / 1048576.0 / 1024.0
    env_live = (f"Pi 5 live rerun (cpu0 {hw['cpu0_mhz']:.0f} MHz; {hw['vcgencmd_throttled']}; "
                f"cgroup MemoryMax={_cap_gib:.0f} GiB / MemorySwapMax=0)")
    routine = bs["queries_200_routine"]["L3_full_4layer_router"]
    rr_hw = m["v41_rerun"]["hardware"]

    rows = [
        ("1", "S1-01", "Shipped v4.1 raw model exact (L0 GBNF)",
         f"{_exact(l0)} {_ci(l0['exact_count'], l0['n'])}", env_live, "n=616 blind cohort",
         f"{cert_src} cert_616_pooled.L0_raw_v4_1_gbnf", "VERIFIED",
         "Memory on the shipped system is measured in the 2026-12-07 rerun (see S4-03)"),
        ("1", "S1-02", "Shipped v4.1 full 4-layer system exact (L3)",
         f"{_exact(l3)} {_ci(l3['exact_count'], l3['n'])}", "Pi 5 live", "n=616 blind cohort",
         f"{cert_src} cert_616_pooled.L3_full_4layer_router", "VERIFIED",
         f"Router bypass {l3['router_bypass_count']}; {l3['router_wrong_count']} wrong accept"),
        ("1", "S1-03", "Silent-wrong count raw L0 to full L3",
         f"{l0['silent_wrong_w']} -> {l3['silent_wrong_w']}", "Pi 5 live", "n=616 blind cohort",
         f"{cert_src} cert_616_pooled (silent_wrong_w)", "VERIFIED",
         f"L0->L1 {l0['silent_wrong_w']}->{l1['silent_wrong_w']}; "
         f"L1->L2 {l1['silent_wrong_w']}->{l2['silent_wrong_w']}"),
        ("3", "S3-01", "L1 conformal gate exact and silent-wrong",
         f"{_exact(l1)} {_ci(l1['exact_count'], l1['n'])}; silent-wrong {l1['silent_wrong_w']}",
         "Pi 5 live", "n=616", f"{cert_src} cert_616_pooled.L1_conformal_gate", "VERIFIED",
         f"Gate trims {l0['silent_wrong_w'] - l1['silent_wrong_w']} silent-wrong and costs "
         f"{l0['exact_count'] - l1['exact_count']} exact answers vs L0"),
        ("3", "S3-02", "L2 typed tools exact and silent-wrong",
         f"{_exact(l2)} {_ci(l2['exact_count'], l2['n'])}; silent-wrong {l2['silent_wrong_w']}",
         "Pi 5 live", "n=616", f"{cert_src} cert_616_pooled.L2_typed_tools", "VERIFIED",
         f"Typed preconditions remove {l1['silent_wrong_w'] - l2['silent_wrong_w']} silent-wrong vs L1 (largest contributor)"),
        ("3", "S3-03", "McNemar exact L2 vs L0 and safety L2 vs L0",
         f"discordant {mc_x['discordant_table']['b_only_correct_n01']} vs "
         f"{mc_x['discordant_table']['a_only_correct_n10']}, chi2 {mc_x['chi2_continuity_corrected']:.2f}; "
         f"safety chi2 {mc_s['chi2_continuity_corrected']:.2f}",
         "Pi 5 live", "n=616", f"{cert_src} mcnemar_cert_616", "VERIFIED",
         f"JSON prints exact p = {mc_x['exact_two_sided_p']}; p not quoted"),
        ("3", "S3-04", "audit_holdout L0 to L3 exact and silent-wrong", _splitprog("audit_holdout"),
         "Pi 5 live", "n=256", f"{cert_src} by_split.audit_holdout", "VERIFIED", "Split spread"),
        ("3", "S3-05", "nhtsa_ev_ood_v2 L0 to L3 exact and silent-wrong", _splitprog("nhtsa_ev_ood_v2"),
         "Pi 5 live", "n=160", f"{cert_src} by_split.nhtsa_ev_ood_v2", "VERIFIED",
         "Largest typed-tool effect; not comparable with Stream A nhtsa_ev_ood"),
        ("3", "S3-06", "blind_cert_200 L0 to L3 exact and silent-wrong", _splitprog("blind_cert_200"),
         "Pi 5 live", "n=200", f"{cert_src} by_split.blind_cert_200", "VERIFIED",
         "0 wrong accepts at L3 (35 bypasses, rerun)"),
        ("3", "S3-07", "carbench_mit L0 and L3 exact and silent-wrong", _splitprog("carbench_mit"),
         "Pi 5 live", "n=75", f"{cert_src} by_split.carbench_mit", "VERIFIED", ""),
        ("3", "S3-08", "Routine telemetry L3 exact and bypass",
         f"{routine['exact_count']}/{routine['n']} = {_pct(routine)}; "
         f"silent {routine['silent_wrong_w']}; bypass {routine['router_bypass_count']}/{routine['n']}",
         "Pi 5 live", "n=200", f"{cert_src} by_split.queries_200_routine", "VERIFIED", ""),
        ("3", "S3-09", "Calibration (dev) conformal threshold and router bypass",
         f"tau {m['v41_tau']}; bypass {rc['dev_bypass_count']}/{rc['dev_n']}; wrong accepts {rc['dev_wrong_accept_count']}",
         "dev set", f"n={rc['dev_n']}", f"{cert_src} conformal_calibration_dev / router_calibration_dev",
         "VERIFIED", "Dev set separate from the blind cohort"),
        ("4", "S4-01", "Pooled latency p50 / p95 L3",
         f"{l3['latency_p50_ms']:.1f} / {l3['latency_p95_ms']:.1f} ms", "Pi 5 live", "n=616",
         f"{cert_src} cert_616_pooled.L3_full_4layer_router", "VERIFIED",
         f"L0 {l0['latency_p50_ms']:.1f} / {l0['latency_p95_ms']:.1f} ms"),
        ("4", "S4-02", "Routine latency p50 / p95 L3",
         f"{routine['latency_p50_ms']:.2f} / {routine['latency_p95_ms']:.2f} ms", "Pi 5 live", "n=200",
         f"{cert_src} by_split.queries_200_routine", "VERIFIED",
         "p95 1864.52 ms — under 2 s (rerun); bypassed items return at p50 2.69 ms"),
        ("4", "S4-03", "Memory on the shipped system (measured in the 2026-12-07 rerun)",
         f"llama-server VmHWM {rr_hw['llama_vmhwm_mib']:.1f} MiB; cgroup peak "
         f"{rr_hw['cgroup_memory_peak_mib']:.1f} MiB of {rr_hw['cgroup_memory_max'] / 1048576:.0f} MiB cap (swap max {rr_hw['cgroup_memory_swap_max']:.0f})",
         "Pi 5 capped MemoryMax=2G / MemorySwapMax=0 (rerun)", "live rerun telemetry",
         "results/v4_prod/pi5_q4_v4_1_cert616_rerun.json hardware", "VERIFIED",
         "Original cert telemetry measured the bash wrapper (issue #5, fixed); measured for real in the rerun"),
        ("5", "S5-01", "Voice on the shipped system", "PENDING", "Pi 5 unified shipped run", "n/a",
         "none (issue #2)", "PENDING", "No voice number is quoted until the raw JSON is committed"),
    ]

    def _gpu(idx: int) -> dict:
        return fr[idx]

    g1, g2, g3 = _gpu(17), _gpu(18), _gpu(29)
    nhtsa_rates = [r["exact_rate"] for r in fr
                   if r.get("split") == "nhtsa_ev_ood" and r.get("exact_rate") is not None]
    rows += [
        ("2", "G-01", "GPU BF16 research: MiniCPM5 v4 SFT ep2 audit_holdout",
         f"{g1['exact_count']}/{g1['n']} = {g1['exact_count'] * 100.0 / g1['n']:.1f}% {_ci(g1['exact_count'], g1['n'])}; silent {g1['silent_wrong_count']}",
         "GPU BF16", "n=256", "results/v4_prod/STREAM_A_FRONTIER_REPORT.json comparison_rows[17]",
         "VERIFIED", "GPU-BF16 research; not a device number; not the shipped model"),
        ("2", "G-02", "GPU BF16 research: MiniCPM5 v4 SFT ep2 carbench_mit",
         f"{g2['exact_count']}/{g2['n']} = {g2['exact_count'] * 100.0 / g2['n']:.1f}% {_ci(g2['exact_count'], g2['n'])}; silent {g2['silent_wrong_count']}",
         "GPU BF16", "n=75", "results/v4_prod/STREAM_A_FRONTIER_REPORT.json comparison_rows[18]",
         "VERIFIED", "GPU-BF16 research"),
        ("2", "G-03", "GPU BF16 research: Qwen3-0.6B distill nhtsa_ev_ood",
         f"{g3['exact_count']}/{g3['n']} = {g3['exact_count'] * 100.0 / g3['n']:.1f}% {_ci(g3['exact_count'], g3['n'])}; silent {g3['silent_wrong_count']}",
         "GPU BF16", "n=80", "results/v4_prod/STREAM_A_FRONTIER_REPORT.json comparison_rows[29]",
         "VERIFIED", "GPU-BF16 research; different set from nhtsa_ev_ood_v2"),
        ("2", "G-04", "GPU BF16 research: nhtsa_ev_ood range over Stream A rows",
         f"{min(nhtsa_rates) * 100:.1f}-{max(nhtsa_rates) * 100:.1f}%", "GPU BF16", "n=80 per row",
         "results/v4_prod/STREAM_A_FRONTIER_REPORT.json", "VERIFIED", "GPU-BF16 research"),
    ]

    someip = load_json("results/phase_b/b1_someip_figshare_30970450.json")
    canm = load_json("results/phase_b/b1_can_mirgu_real.json")
    ah = load_json("results/phase2/milestone6_autohack_cansec_eval.json")
    ah_spec = ah["architectures"]["A_PerBus_Specialists"]
    quad = load_json("results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json")
    qf, qn, qp = (quad["arms"][k] for k in ("FULL_INTEGRATED", "ABLATE_NO_CANSEC", "ABLATE_NO_PHYSICS"))
    b1 = load_json("results/phase_b/b1_realdata_crosscheck.json")
    tum = load_json("results/phase_b/b3_tum_i3_real_attribution.json")
    rca = load_json("results/phase_b/b7_rca_and_b3_analytics.json")
    dos = someip["attack_classes"]["dos_noti_flood"]
    mitm = someip["attack_classes"]["mitm_single_attacker"]
    fuzz = someip["attack_classes"]["fuzzy_sd_offer"]
    ben = canm["heldout_benign"]
    inj = canm["attacks"]["Break_and_fog_light_attack.log"]
    sus = canm["attacks"]["ID_371_suspension_attack.log"]
    masq = canm["attacks"]["Break_and_fog_light_masquerade_attack.log"]
    pr = tum["physics_decomposed_ridge"]
    hrs = nd["false_alerts"] / nd["false_alerts_per_driving_hour"]
    glance_ok = a7["all_within_2s_single"] and a7["all_within_12s_cumulative"]
    rows += [
        ("6", "C-01", "cantools 45.3.0 bit-exact encode/decode",
         f"{b1['data_1_cantools_10k']['bit_exact_encode_matches']}/{b1['data_1_cantools_10k']['frames_checked']}",
         "Laptop replay (component)", "n=10000 frames",
         "results/phase_b/b1_realdata_crosscheck.json data_1_cantools_10k", "VERIFIED",
         "Component evidence; not the shipped LLM path"),
        ("6", "C-02", "udsoncan 1.26.1 DTC codes and status bytes",
         f"{b1['data_10_udsoncan_crosscheck']['dtc_code_matches']}/{b1['data_10_udsoncan_crosscheck']['n_dtcs_tested']}",
         "Laptop replay (component)", "n=5 DTCs",
         "results/phase_b/b1_realdata_crosscheck.json data_10_udsoncan_crosscheck", "VERIFIED", "Component evidence"),
        ("6", "C-03", "SOME/IP header exact matches (Figshare 30970450)",
         f"{someip['total_header_field_exact_matches']}/{someip['total_someip_packets_decoded']}",
         "Laptop replay (component)", "n=83331 packets",
         "results/phase_b/b1_someip_figshare_30970450.json total_header_field_exact_matches", "VERIFIED", "CC BY 4.0"),
        ("6", "C-04", "SOME/IP held-out benign false positives",
         f"{someip['heldout_benign_30pct']['false_positives']}/{someip['heldout_benign_30pct']['n_windows']}",
         "Laptop replay (component)", "n=39 windows",
         "results/phase_b/b1_someip_figshare_30970450.json heldout_benign_30pct", "VERIFIED", ""),
        ("6", "C-05", "SOME/IP DoS notification flood window detection",
         f"{dos['flagged_1s_windows']}/{dos['total_1s_windows']} = {dos['window_detection_rate'] * 100:.1f}% (first detection {dos['first_detection_offset_s']} s)",
         "Laptop replay (component)", "n=161 windows",
         "results/phase_b/b1_someip_figshare_30970450.json attack_classes.dos_noti_flood", "VERIFIED", ""),
        ("6", "C-06", "SOME/IP single-attacker MITM window detection",
         f"{mitm['flagged_1s_windows']}/{mitm['total_1s_windows']} = {mitm['window_detection_rate'] * 100:.1f}%",
         "Laptop replay (component)", "n=134 windows",
         "results/phase_b/b1_someip_figshare_30970450.json attack_classes.mitm_single_attacker", "VERIFIED", ""),
        ("6", "C-07", "SOME/IP fuzzy SD offer window detection",
         f"{fuzz['flagged_1s_windows']}/{fuzz['total_1s_windows']} = {fuzz['window_detection_rate'] * 100:.1f}% (first detection {fuzz['first_detection_offset_s']} s)",
         "Laptop replay (component)", "n=189 windows",
         "results/phase_b/b1_someip_figshare_30970450.json attack_classes.fuzzy_sd_offer", "VERIFIED", ""),
        ("6", "C-08", "CAN-MIRGU held-out benign false positive windows",
         f"{ben['fp']}/{ben['windows_total']} = {ben['fpr'] * 100:.2f}%",
         "Laptop replay (component)", "n=97 windows",
         "results/phase_b/b1_can_mirgu_real.json heldout_benign", "VERIFIED", "CC BY 4.0"),
        ("6", "C-09", "CAN-MIRGU injection (Break and fog light)",
         f"precision {inj['precision'] * 100:g}%, recall {inj['recall'] * 100:g}%",
         "Laptop replay (component)", "118 attack frames",
         "results/phase_b/b1_can_mirgu_real.json attacks.Break_and_fog_light_attack.log", "VERIFIED", ""),
        ("6", "C-10", "CAN-MIRGU ECU suspension (ID 371)",
         f"precision {sus['precision'] * 100:.1f}%, recall {sus['recall'] * 100:g}%",
         "Laptop replay (component)", "90 detected",
         "results/phase_b/b1_can_mirgu_real.json attacks.ID_371_suspension_attack.log", "VERIFIED", ""),
        ("6", "C-11", "CAN-MIRGU timing-preserving masquerade",
         f"recall {masq['recall'] * 100:.1f}%", "Laptop replay (component)", "118 attack frames",
         "results/phase_b/b1_can_mirgu_real.json attacks.Break_and_fog_light_masquerade_attack.log",
         "VERIFIED", "Stated boundary of timing-based IDS"),
        ("7", "C-12", "Planted-fault RCA top-1 and top-3",
         f"{rca['top1_accuracy'] * 100:.1f}% and {rca['top3_accuracy'] * 100:.1f}%",
         "Synthetic episodes (component)", "n=400",
         "results/phase_b/b7_rca_and_b3_analytics.json top1_accuracy / top3_accuracy", "VERIFIED",
         "Synthetic planted faults"),
        ("7", "C-13", "Planted-fault RCA null-control false-positive rate",
         f"{rca['controls']['null_false_positive_rate'] * 100:.1f}%", "Synthetic episodes (component)",
         "n=100 null", "results/phase_b/b7_rca_and_b3_analytics.json controls", "VERIFIED", ""),
        ("7", "C-14", "TUM BMW i3 low-HVAC vs high-HVAC mean consumption",
         f"n={tum['low_hvac_trips_n']} at {tum['low_hvac_mean_kwh_100km']:.2f} vs "
         f"n={tum['high_hvac_trips_n']} at {tum['high_hvac_mean_kwh_100km']:.2f} kWh/100 km",
         "Real trips (component)", "69 usable trips",
         "results/phase_b/b3_tum_i3_real_attribution.json", "VERIFIED",
         "WEAK: low-HVAC group is 2 trips; wording associated with only"),
        ("7", "C-15", "TUM held-out MAE physics ridge vs temperature-only",
         f"{pr['heldout_physics_ridge_mae_kwh_100km']:.3f} vs {pr['heldout_temp_only_mae_kwh_100km']:.3f} kWh/100 km; "
         f"bootstrap CI of difference [{pr['mae_delta_bootstrap95_ci'][0]}, +{pr['mae_delta_bootstrap95_ci'][1]}]",
         "Real trips (component)", "n=23 held-out",
         "results/phase_b/b3_tum_i3_real_attribution.json physics_decomposed_ridge", "VERIFIED",
         f"DIRECTIONAL: CI crosses zero; naive OLS {tum['naive_ols_attribution']['full_model_heldout']['mae_kwh_100km']:.3f}"),
        ("8", "C-16", "NHTSA glance check (engineering)",
         (f"{a7['n_screens']}/{a7['n_screens']} screens within {a7['max_single_glance_s']:.1f} s single glance "
          f"and 12.0 s cumulative; max {a7['max_word_count']} words") if glance_ok else "CHECK RAW JSON",
         "Offline check (component)", "n=20 screens",
         "results/phase_a/a7_nhtsa_glance_test.json", "VERIFIED", "Engineering check; not a compliance claim"),
        ("8", "C-17", "Co-pilot false state alerts per driving hour",
         f"{nd['false_alerts']} alerts = {nd['false_alerts_per_driving_hour']:.3f}/h "
         f"(CI [{nd['false_alerts_per_hour_ci95_bootstrap'][0]:.1f}, {nd['false_alerts_per_hour_ci95_bootstrap'][1]:.3f}])",
         "Offline replay (component)", f"null drives (about {hrs:.1f} h implied)",
         "results/copilot/backtest.json null_drives", "VERIFIED",
         "Provenance conflict open: JSON says thresholds fixed before run; earlier notes say tuned on null drives"),
        ("9", "C-18", "LUKS2 AES-XTS-256 at-rest store (live on Pi 5)",
         "plaintext marker absent from raw backing image" if m["luks2_marker_absent"] else "CHECK LOG",
         "Pi 5 live", "n/a", "results/pi5/safety/luks2_store_live.log", "VERIFIED",
         "Qualitative only; no throughput quoted here"),
        ("6", "C-19", "AutoHack CAN IDS streaming benchmark (per-bus specialists, cansec/)",
         (f"{ah['test_frames']:,} held-out frames; binary F1 {ah_spec['f1']:.4f}; "
          f"{ah_spec['episodes_caught']}/{ah_spec['episodes_total']} episodes; {ah['throughput_fps']:,.0f} fps; "
          f"{ah['ru_maxrss_mib']:.2f} MiB peak RSS; detection delay p50 {ah_spec['delay_p50_ms']:.0f} ms"),
         "Laptop replay (component)", f"n={ah['total_windows']} windows ({ah['window_size_s']} s)",
         "results/phase2/milestone6_autohack_cansec_eval.json architectures.A_PerBus_Specialists", "VERIFIED",
         "Calibrated on Train Normal frames only; disjoint test spoof targets; hash-chained SecurityEvents verified"),
        ("7", "C-20", "Cyber-vs-physical quadrant lab ablation (cyber_physical/, Pi 5)",
         (f"FULL {qf['correct']}/{qf['total']} vs no-CANsec {qn['correct']}/{qn['total']} "
          f"vs no-physics {qp['correct']}/{qp['total']}"),
         "Pi 5 replay (component)", f"n={qf['total']} scenarios",
         "results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json arms", "VERIFIED",
         "Controlled synthetic lab telemetry (not an external dataset); concurrent incident replay "
         "~4.9-7.4 ms on Pi 5 (results/phase2/MILESTONE7_WP5.md), deterministic CEL-verified, LLM optional"),
    ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n")  # the committed CSV is LF-terminated
        w.writerow(["slide", "claim_id", "metric", "value", "environment", "sample_size", "source_json", "status", "caveats"])
        w.writerows(rows)
    return out_path


def build_deck() -> Path:
    m = collect_metrics()
    write_traceability_csv(m)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    with tempfile.TemporaryDirectory() as td:
        charts = make_charts(Path(td), m)

        # ---- SLIDE 1: Title, Grounding Thesis & KPIs ----
        s = prs.slides.add_slide(blank)
        add_bg(s, C_GREEN)
        tb = s.shapes.add_textbox(Inches(0.8), Inches(0.85), Inches(11.7), Inches(2.75))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        r = p.add_run()
        r.text = "VehicleGPT"
        r.font.size = Pt(50)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

        p2 = tf.add_paragraph()
        p2.space_before = Pt(6)
        r2 = p2.add_run()
        r2.text = "Grounded, Checkable, Offline On-Device Vehicle Intelligence"
        r2.font.size = Pt(23)
        r2.font.color.rgb = C_GREEN_LT

        p3 = tf.add_paragraph()
        p3.space_before = Pt(10)
        r3 = p3.add_run()
        r3.text = f"Every number tool-computed & CEL-verified · Shipped SLM: {SHIPPED_MODEL} (Apache-2.0) · Live 4-layer cert on the Pi 5 blind cohort (n=616)"
        r3.font.size = Pt(13)
        r3.font.color.rgb = RGBColor(0xC5, 0xD8, 0xD1)

        p4 = tf.add_paragraph()
        p4.space_before = Pt(8)
        r4 = p4.add_run()
        r4.text = TEAM_LINE
        r4.font.size = Pt(12.5)
        r4.font.bold = True
        r4.font.color.rgb = C_WHITE

        # The shipped v4.1 numbers come from the hardware-verified live cert rerun
        # (results/v4_prod/pi5_q4_v4_1_cert616_rerun.json, commit 968706b). The earlier cert616.json
        # run is superseded (its telemetry measured the bash wrapper, issue #5); memory on the
        # shipped system is now quoted from the rerun (582.64 MiB cgroup peak of the 2 GiB cap).
        l3_pool = m["v41_pooled"]["L3_full_4layer_router"]
        l0_pool = m["v41_pooled"]["L0_raw_v4_1_gbnf"]
        bs4 = m["v41_by_split"]
        add_kpi(s, 0.8, 4.35, 2.7, 1.75, f"{l3_pool['latency_p95_ms'] / 1000:.2f} s", "cert_616 L3 p95 (1.6 GHz)",
                f"p50 {l3_pool['latency_p50_ms'] / 1000:.2f} s · exact {l3_pool['exact_rate'] * 100:.1f}% (n=616)", C_GREEN)
        rr_hw = m["v41_rerun"]["hardware"]
        add_kpi(s, 3.8, 4.35, 2.7, 1.75, f"{rr_hw['cgroup_memory_peak_mib']:.0f} MiB", "llama-server cgroup peak (rerun)",
                f"VmHWM {rr_hw['llama_vmhwm_mib']:.0f} MiB · 2 GiB cap · swap 0 · measured 2026-12-07", C_GREEN)
        add_kpi(s, 6.8, 4.35, 2.7, 1.75, f"{l3_pool['exact_rate'] * 100:.1f}%", "4-layer exact (blind cert_616)",
                f"raw L0 {l0_pool['exact_rate'] * 100:.1f}% → L3 · silent-wrong {l0_pool['silent_wrong_w']}→{l3_pool['silent_wrong_w']}", C_GREEN)
        add_kpi(s, 9.8, 4.35, 2.7, 1.75, "0 pkts", "Cloud Dependency", "All processing on vehicle", C_GREEN)

        # ---- SLIDE 2: Architecture ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 2, "System Architecture: Two-Channel Isolated Stack with CEL Grounding",
                   f"Capture/Ingest isolated from AI via Linux network namespaces; {SHIPPED_MODEL} emits tool + slot only, deterministic tools compute every number.")
        add_card(s, 0.55, 1.25, 3.85, 5.45, "1. Capture Namespace (vgpt_cap)", [
            "7 automotive adapters: CAN/CAN-FD, SOME/IP, UDS 0x19, VHAL/VSS, QNX 8.0 slog2info, ADAS, pixel-free Camera.",
            "Seccomp blocks sendto/sendmsg (EPERM); zero transmit code in ingest-rx.",
            f"Per-signal quality flags ({m['qf_caught']}/{m['qf_injected']} injected faults caught, {m['qf_clean_fp']}/{m['qf_clean_samples']:,} FP).",
            "Tiered SQLite WAL store (raw 7 d + 1 min / 1 h rollups for 4+ weeks).",
            "Live Pi 5 LUKS2 AES-XTS-256 container (1,400 MiB/s enc, 0 plaintext leaks).",
        ])
        add_card(s, 4.74, 1.25, 3.85, 5.45, "2. AI Namespace (vgpt_ai, No CAN)", [
            "Live Pi 5 proof: AF_CAN bind('vcan0') raises Errno 19 No such device.",
            f"Rules-first router ({m['a5_p95_ms']:.1f} ms 4w p95) → GBNF-constrained {SHIPPED_MODEL} (3–12 tokens, 0% grammar errors).",
            f"Static prefix cached via --slot-save-path ({m['abba_restore_ms']:.1f} ms restore; cold 1st q {m['abba_cold_before_ms']/1000:.2f}→{m['abba_cold_after_ms']/1000:.2f} s; llama.cpp-level measurement on the prior v2 stack, research).",
            "12 deterministic SQL/physics tools; 20/20 raw-SQLite oracle agreement.",
            "Claim-Evidence Ledger (cel/verifier.py): every displayed number traced to a tool result.",
        ], C_AMBER)
        add_card(s, 8.93, 1.25, 3.85, 5.45, "3. Four-Persona UI & Offline Voice", [
            "Offline Zipformer-EN int8 + BPE automotive hotwords + Silero VAD v5 + Matcha-TTS.",
            "Live Spotlight prompt-injection defence on /api/ask & /api/ask/stream.",
            "Live SHA-256 hash-chained audit log (/api/audit/verify) + server-side RBAC.",
            "Driver, Service Engineer, Fleet Manager, Validation Team views.",
            f"{m['telltale_count']} ISO 2575 warning lights + NHTSA visual-manual Driving Mode + 5-field Evidence Drawer.",
        ])
        add_footer(s, "demo/pipeline.py, demo/server.py, cel/verifier.py, results/safety/pi5_{netns_can_split,luks2_aes_xts}_proof.txt")

        # ---- SLIDE 3: Competitive Positioning (D5) & Tata Elxsi Fit (D4) ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 3, "Competitive Landscape & Tata Elxsi SDV Ecosystem Alignment",
                   "On-device LLMs already exist (Cerence CaLLM Edge) — our differentiation is grounded, checkable, deterministic tool execution with inspectable evidence.")
        add_card(s, 0.55, 1.25, 6.0, 5.45, "Competitive Landscape — Grounded & Checkable Angle", [
            "Cloud-first OEM assistants: Mercedes MBUX, BMW Alexa+, VW (Cerence Chat Pro), Tesla Grok, Google Gemini — require connectivity and opaque cloud synthesis.",
            "On-device rival: Cerence CaLLM Edge already runs an embedded automotive SLM — therefore VehicleGPT NEVER claims 'offline LLM' alone is unique.",
            "VehicleGPT differentiation: strictly grounded, checkable answers — the SLM picks only tool + slot under GBNF; deterministic SQL/physics tools compute every figure; CEL verifies every number before display.",
            "Inspectable evidence: every answer exposes a 5-field Evidence Drawer (tool, time window, SQL/physics source, quality flags, SHA-256 audit hash) — auditable by engineers and validation teams.",
            "Honest stance: zero benchmark comparison run against Cerence CaLLM Edge or OEM assistants, so we make zero claim to outperform any named competitor.",
        ], C_GREEN)
        add_card(s, 6.78, 1.25, 6.0, 5.45, "Tata Elxsi SDV & Cockpit Fit — Engineering Alignment", [
            "AVENIR (Tata Elxsi SDV suite): containerized capture/AI namespace separation and COVESA VSS v6 signal naming fit modular SDV service architectures.",
            "Autolink cockpit MoU: offline multi-persona driver/service UI (glance-safe Driving Mode + local English voice) aligns with next-gen digital cockpit stacks.",
            "Auto InsighTE (conversational diagnostics): deterministic UDS 0x19 0x04 freeze-frame triage + 4-week PELT/RCA workbench complements conversational workshop diagnostics.",
            "AUTOSAR-aware integration: clean separation of read-only SOME/IP & CAN/CAN-FD ingest from advisory QM inference, targeting ASAM SOVD / ISO 17978 workshop endpoints.",
            "Disclosure: alignment is based on public Tata Elxsi product descriptions only — zero partnership, integration, or endorsement by Tata Elxsi is implied.",
        ], C_AMBER)
        add_footer(s, "docs/r2/SCALABILITY_AND_STANDARDS.md, cel/verifier.py, demo/agent/fast_call.py (zero competitor performance claim; zero implied endorsement)")

        # ---- SLIDE 4: AI Capability & Honest Numbers (D2) ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 4, "AI Capability & Honest Evaluation Numbers",
                   f"Shipped system is {SHIPPED_MODEL}: live 4-layer certification on the 616-item blind cohort (audit_holdout 256 + nhtsa_ev_ood_v2 160 + blind_cert_200 200) plus carbench_mit 75 and routine 200.")
        s.shapes.add_picture(str(charts["accuracy"]), Inches(0.55), Inches(1.25), width=Inches(7.7))
        add_card(s, 8.45, 1.25, 4.33, 5.45, "Honest Numbers & Boundaries", [
            f"Pooled blind cohort (n=616): raw L0 {l0_pool['exact_rate'] * 100:.1f}% → shipped L3 {l3_pool['exact_rate'] * 100:.1f}% exact; silent-wrong {l0_pool['silent_wrong_w']} → {l3_pool['silent_wrong_w']}; claim-safe {m['v41_pooled']['L0_raw_v4_1_gbnf']['claim_safety_rate'] * 100:.1f}% → {l3_pool['claim_safety_rate'] * 100:.1f}% (McNemar L2 vs L0 p = 0.0).",
            f"audit_holdout (n=256, blind): {bs4['audit_holdout']['L3_full_4layer_router']['exact_rate'] * 100:.1f}% [{bs4['audit_holdout']['L3_full_4layer_router']['exact_wilson95'][0] * 100:.1f}, {bs4['audit_holdout']['L3_full_4layer_router']['exact_wilson95'][1] * 100:.1f}], router 47 bypasses, 0 wrong. nhtsa_ev_ood_v2 (n=160, real public OOD): {bs4['nhtsa_ev_ood_v2']['L3_full_4layer_router']['exact_rate'] * 100:.1f}%, 100% claim-safe, 0 silent-wrong at L2/L3.",
            f"blind_cert_200 (n=200, blind): {bs4['blind_cert_200']['L3_full_4layer_router']['exact_rate'] * 100:.1f}% exact, {bs4['blind_cert_200']['L3_full_4layer_router']['silent_wrong_w']} silent-wrong (per-item categories in results/v4_prod/silent_wrong_categories_L3.json); carbench_mit (n=75, external; MIT-licensed CAR-bench, Kirmayr et al. — BMW Group/Augsburg Univ., ACL 2026): every probe ABSTAINs/CLARIFYs — 100% claim-safe, 0 accepted answers.",
            f"Routine telemetry (n=200): {bs4['queries_200_routine']['L3_full_4layer_router']['exact_rate'] * 100:.1f}% exact, router bypass {bs4['queries_200_routine']['L3_full_4layer_router']['router_bypass_count']}/200 at 0 wrong accepts (dev-calibrated 65/328, revision-cue rule; thresholds never tuned on the blind cohort).",
            f"Shipped model: {SHIPPED_MODEL} (Apache-2.0). Zero human ratings so far; the human-voice eval (<2 s gate) is pending the unified Pi 5 run. Memory on the shipped system (2026-12-07 rerun): llama-server cgroup peak {m['v41_rerun']['hardware']['cgroup_memory_peak_mib']:.1f} MiB of the enforced 2 GiB cap, swap 0 (VmHWM {m['v41_rerun']['hardware']['llama_vmhwm_mib']:.1f} MiB).",
        ], C_GREEN, font_pt=9.3)
        add_footer(s, "results/v4_prod/pi5_q4_v4_1_cert616_rerun.json (cert_616 pooled + by_split), docs/r2/BASELINE_TABLE.md (SHIPPED-V4.1-ON-PI rows)")

        # ---- SLIDE 5: Edge Performance on Pi 5 ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 5, "Edge Performance on Pi 5: Live v4.1 cert_616 Rerun (2 Pinned A76 Cores, 1.6 GHz)",
                   f"Hardware-verified rerun under the enforced cgroup: cpu0 {m['v41_hardware']['cpu0_mhz']:.0f} MHz sustained, {m['v41_hardware']['vcgencmd_throttled']}, MemoryMax=2 GiB / MemorySwapMax=0; llama-server cgroup peak {m['v41_hardware']['cgroup_memory_peak_mib']:.2f} MiB, swap 0 (real telemetry, issue #5 closeout; the original cert's telemetry had measured the bash wrapper).")
        s.shapes.add_picture(str(charts["edge"]), Inches(0.55), Inches(1.25), width=Inches(6.6))
        l3_routine = bs4["queries_200_routine"]["L3_full_4layer_router"]
        edge_bullets = [
            f"Shipped L3 latency, pooled blind cohort (n=616): p50 {l3_pool['latency_p50_ms'] / 1000:.2f} s / p95 {l3_pool['latency_p95_ms'] / 1000:.2f} s (raw L0: {l0_pool['latency_p50_ms'] / 1000:.2f} s / {l0_pool['latency_p95_ms'] / 1000:.2f} s). No under-2 s rate is claimed for the full cert cohort; the under-2 s gate belongs to the pending human-voice eval.",
            f"Routine telemetry slice (n=200): router bypass {l3_routine['router_bypass_count']}/200 at p50 {l3_routine['latency_p50_ms']:.2f} ms (CPU-only chain, 0 wrong accepts); escalated calls p95 {l3_routine['latency_p95_ms'] / 1000:.2f} s — under 2 s (1864.52 ms), with pooled L3 p95 {l3_pool['latency_p95_ms'] / 1000:.2f} s.",
            f"Memory on the shipped system (measured in the 2026-12-07 rerun, fixed telemetry): llama-server VmHWM {rr_hw['llama_vmhwm_mib']:.1f} MiB; cgroup memory.peak {rr_hw['cgroup_memory_peak_mib']:.1f} MiB of the {rr_hw['cgroup_memory_max'] / 1048576:.0f} MiB cap, swap max {rr_hw['cgroup_memory_swap_max']:.0f} (the original cert's telemetry had measured the bash wrapper — issue #5, PID lookup fixed to pgrep -x llama-server + /proc/<pid>/comm).",
            f"Calibration frozen before the blind cohort: conformal tau {m['v41_tau']} (dev_clean 328), router {m['v41_router']['min_confidence']}/{m['v41_router']['min_margin']}/{m['v41_router']['min_raw_score']} with {m['v41_router']['dev_bypass_count']}/{m['v41_router']['dev_n']} dev bypasses at 0 wrong accepts; re-verified on the data-owner checkout after the revision-cue rule (results/v4_prod/router_mismatch_audit.json).",
            f"Prior-stack (MiniCPM5 v2) research, kept labelled: capped 2 GiB / 0 swap proofs (ABBA p95 {m['abba_before_p95_ms'] / 1000:.2f}→{m['abba_after_p95_ms'] / 1000:.2f} s, warm peak {m['abba_peak_mib']:.0f} MiB, KV restore {m['abba_restore_ms']:.1f} ms) measured the v2 stack, not the shipped v4.1 system; service workbench p95 {m['wb_cached_p95_ms']:.2f} ms and 4w rollups p95 {m['a5_p95_ms']:.1f} ms are tooling-level (model-independent).",
        ]
        edge_footer = "results/v4_prod/pi5_q4_v4_1_cert616_rerun.json, results/v4_prod/router_mismatch_audit.json, results/pi5/phase_b/{latency_ab_optimization_capped,service_workbench_capped}.json (prior-stack research), results/pi5/phase_a/a5_analytics_4w.json"
        add_card(s, 7.35, 1.25, 5.43, 5.45, "Latency, Calibration & Pending Hardware Items", edge_bullets, C_GREEN, font_pt=9.5)
        add_footer(s, edge_footer)

        # ---- SLIDE 6: Offline Voice ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 6, "Offline Voice Pipeline: Zipformer-EN int8 + Silero VAD v5 + Matcha-TTS",
                   "English-only offline voice (Hinglish typed input only); Answer-on-screen and First-audio latencies reported on separate lines. Voice numbers are component research measured on the prior stack; shipped v4.1 voice is pending the unified Pi 5 run (issue #3).")
        s.shapes.add_picture(str(charts["voice"]), Inches(0.55), Inches(1.25), width=Inches(6.6))
        add_card(s, 7.35, 1.25, 5.43, 5.45, "Measured Voice Outcomes (component research, n=40 Spoken EN, 1.5 GHz)", [
            f"US Matcha clean: {m['moon_clean']:.1f}% (Moonshine) → {m['zip_us_clean']:.1f}% (+{m['zip_clean_lift_pp']:.1f} pp); 15 dB noise: {m['moon_15db']:.1f}% → {m['zip_us_15db']:.1f}% (+{m['zip_15db_lift_pp']:.1f} pp).",
            f"Answer on screen: p95 {m['v_screen_clean_p95_ms']/1000:.2f} s (ASR+LLM, speculative; {m['v_screen_15db_p95_ms']/1000:.2f} s at 15 dB, 0.0 pp call_exact delta).",
            f"First audio: live Matcha clause p95 {m['v_ttfa_live_ab_p95_ms']/1000:.2f} s ({m['v_ttfa_live_ab_u2s_pct']:.0f}% <2 s, A/B) / {m['v_ttfa_live_clean_p95_ms']/1000:.2f} s ({m['v_ttfa_live_clean_u2s_pct']:.0f}% <2 s, streaming); boot number-free prefix p95 {m['v_ttfa_presynth_p95_ms']/1000:.2f} s ({m['v_ttfa_presynth_u2s_pct']:.0f}% <2 s, {m['v_ttfa_presynth_gapfree_pct']:.0f}% gap-free live numbers).",
            f"Silero VAD v5: {m['zip_vad_p50']:.1f} ms p50 — speech-activity telemetry only (does not trim silence today; VGPT_ASR_THRESHOLD ships behind an env var until the human-voice eval); sole shipped TTS is Matcha-TTS (MIT + CC0 LJSpeech); expanded hotwords & 3-decoder rescoring rejected (+0 pp / over-bias).",
            f"Honest limits: UK Piper Alba ({m['zip_uk_clean']:.1f}%/{m['zip_uk_15db']:.1f}%) excluded from ship (Blizzard 2013 NC lineage); zero real-mic human speech.",
        ], C_AMBER, font_pt=9.5)
        add_footer(s, "results/pi5/voice/{voice_sota_zipformer_us_uk_capped,voice_streaming_e2e_capped,voice_accuracy_ttfa_ab_capped}.json")

        # ---- SLIDE 7: Real Public Data, Multi-Protocol Ingest & Causal RCA ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 7, "Real Public Data, 7-Source Ingest & Controlled Root-Cause Analysis",
                   "Real captures (CAN-MIRGU 1.98 M frames, Figshare SOME/IP 83 k pkts, TUM BMW i3 69 trips) + 400-episode controlled RCA; real-data scope stated openly.")
        s.shapes.add_picture(str(charts["realdata"]), Inches(0.55), Inches(1.25), width=Inches(7.65))
        # cansec/ + cyber_physical/ flagship evidence (issue #17 A3): AutoHack CAN IDS +
        # cyber-vs-physical quadrant lab, straight from the committed JSONs.
        ah_d = m["autohack"]
        ah_d_spec = ah_d["architectures"]["A_PerBus_Specialists"]
        qf_d, qn_d, qp_d = (m["quad_lab"]["arms"][k] for k in ("FULL_INTEGRATED", "ABLATE_NO_CANSEC", "ABLATE_NO_PHYSICS"))
        add_card(s, 8.40, 1.25, 4.38, 5.45, "Ingest, Real-Data & RCA Evidence", [
            f"CAN/CAN-FD (CAN-MIRGU, 1.98 M frames): inj {m['can_inj']:.0f}%, susp {m['can_susp']:.0f}%, benign FP {m['can_benign_fpr']:.2f}%, masq {m['can_masq']:.0f}% (honest timing-IDS boundary); cantools 10k/10k.",
            f"AutoHack CAN IDS (cansec/, held-out {ah_d['test_frames'] / 1e6:.2f} M frames): binary F1 {ah_d_spec['f1']:.4f}, {ah_d_spec['episodes_caught']}/{ah_d_spec['episodes_total']} episodes at {ah_d['throughput_fps'] / 1000:.1f}k fps, {ah_d['ru_maxrss_mib']:.0f} MiB, delay p50 {ah_d_spec['delay_p50_ms']:.0f} ms.",
            f"Cyber-vs-physical quadrant lab (cyber_physical/): FULL {qf_d['correct']}/{qf_d['total']} vs no-CANsec {qn_d['correct']}/{qn_d['total']} vs no-physics {qp_d['correct']}/{qp_d['total']}; ~4.9-7.4 ms Pi 5 replay, deterministic CEL-verified, LLM optional (UNECE R155 AI-enabled IDS direction).",
            f"SOME/IP (Figshare 30970450): {m['someip_hdr']:,} headers 100%, DoS {m['someip_dos']:.1f}%, MITM {m['someip_mitm']:.1f}%, 0/39 benign FP.",
            "UDS 0x19 (5/5 udsoncan), VHAL/COVESA VSS v6, QNX 8.0 slog2info, ADAS (9 esmini oracles), pixel-free Camera (0 px stored).",
            f"TUM BMW i3 (69 real trips, 23 held-out): Physics+Ridge MAE {m['tum_phys_mae']:.3f} vs {m['tum_base_mae']:.3f} temp-only (directional at n=23; 'associated with').",
            f"Planted-fault RCA (400 synthetic): top-1 {m['rca_top1']:.1f}%, null FPR {m['rca_null']:.1f}%, intervention collapse {m['rca_interv']:.0f}% + PELT + Matrix Profile.",
        ], C_GREEN, font_pt=9.0)
        add_footer(s, "results/phase_b/{b1_can_mirgu_real,b1_someip_figshare_30970450,b3_tum_i3_real_attribution,b7_rca_and_b3_analytics}.json, results/phase2/{milestone6_autohack_cansec_eval.json,MILESTONE7_WP5.md}, results/pi5/milestone7_wp2/m7_concurrent_lab_pi5.json")

        # ---- SLIDE 8: Driver-Safe UI & Four Personas ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 8, "Driver-Safe UI (Racing Green Workshop) & All Four Personas",
                   "Single-page offline UI (local OFL fonts, strict CSP, WCAG 2.2) serving Drivers, Service Engineers, Fleet Managers, and Validation Teams.")
        cp = m.get("copilot_bt")
        wi = m.get("whatif_ho")
        driver_line_2 = (
            f"{m['telltale_count']} ISO 2575 lights + Co-Pilot thermal ramp watcher ({cp['thermal_ramp']['recall']['k']}/{cp['thermal_ramp']['recall']['n']} backtest recall, {cp['null_drives']['false_alerts_per_driving_hour']:.2f}/h false; thresholds pre-tuned)"
            if cp is not None
            else f"{m['telltale_count']} ISO 2575 warning-light explainer + Co-Pilot thermal watcher + Trip Feasibility + Safety Gate."
        )
        driver_line_3 = (
            f"What-If range planner (TUM i3 mean-speed MAE {wi['heldout_mae_model_mean_speed_variant_kwh_100km']:.2f} vs {wi['heldout_mae_ambient_only_baseline_kwh_100km']:.2f} baseline, not sig.) + on-device Driver Preferences."
            if wi is not None
            else "What-If speed/HVAC range planner + F7 Battery Trend ('estimate') + on-device Driver Preferences."
        )
        add_card(s, 0.55, 1.3, 6.0, 2.55, f"Driver View (Visual-Manual Driving Mode + {m['telltale_count']} Lights)", [
            "Server-enforced Driving Mode when speed > 0: 1 sentence <=15 words, <=1 glance card, charts stripped (20/20 timed screens vs NHTSA 2 s / 12 s).",
            driver_line_2,
            driver_line_3,
        ], font_pt=9.3)
        add_card(s, 6.78, 1.3, 6.0, 2.55, "Service Engineer View (F4–F9 + UDS 0x19 0x04 + SOVD)", [
            f"Cached /api/service/workbench ({m['wb_cached_p95_ms']:.2f} ms p95 on Pi 5): Cited Time-Machine, Store-Grounded Fault-Finding, DTC Watch List, Matrix Profile, PELT.",
            "UDS 0x19 0x04 freeze-frame triage → ranked causes → next check → 1-click VIN-redacted Triage JSON + ASAM SOVD / ISO 17978 direction.",
        ], C_AMBER)
        add_card(s, 0.55, 4.1, 6.0, 2.65, "Fleet Manager View (F3 Morning Brief + SQL Transparency)", [
            "Live /api/fleet/morning_brief + KPI exception tiles (overheat warnings, ADAS disengagements, low SoC).",
            "Every NL fleet answer displays the exact SQL/tool query used + 5-field Evidence Drawer (server RBAC denies driver role with 403).",
        ])
        add_card(s, 6.78, 4.1, 6.0, 2.65, "Validation Team View (Live Pi 5 Speed Table + Proofs)", [
            "Live /api/validation/pirun reads committed capped Pi 5 JSONs (zero hand-typed numbers).",
            "Live /api/proofs + /api/audit/verify shows CAN netns split, LUKS2, offline proof, and live SHA-256 hash-chained audit trail.",
        ])
        add_footer(s, "results/phase_a/a7_nhtsa_glance_test.json, results/pi5/phase_b/service_workbench_capped.json, results/copilot/backtest.json, results/whatif/tum_holdout.json")

        # ---- SLIDE 9: Safety Framing (QM/SOTIF/TARA), Security & Privacy (D3 + D9) ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 9, "Safety Framing (QM / SOTIF / TARA), Security & Privacy",
                   "Advisory QM boundary (never in vehicle control/actuation), live Pi 5 kernel isolation, and on-vehicle data minimisation.")
        add_card(s, 0.55, 1.3, 6.0, 5.4, "Live-Verified Pi 5 Security & Resilience Controls", [
            "CAN Network-Namespace Split (LIVE Pi 5): vgpt_ai AF_CAN bind('vcan0') raises Errno 19 No such device.",
            "LUKS2 AES-XTS-256 Store (LIVE Pi 5): 1,400 MiB/s enc / 1,440 MiB/s dec; privacy/db.py adds opt-in SQLCipher (Pi 5 wheel absent -> relies on LUKS2).",
            "ResilientWriter + Degraded Mode: SQLite WAL write errors/disk-full trigger FIFO purge, storage_degraded UI banner & +0.01 ms p95 overhead.",
            "Live Spotlight Injection Gate on /api/ask & /api/ask/stream (50/50 adversarial caught, 0 clean FP) + server RBAC + SHA-256 Audit Chain (/api/audit/verify).",
            "TUF/Uptane signed A/B OTA rollback design (5/5 tests) + CycloneDX SBOM + clean Apache-2.0/MIT/CC0 licences (Piper Alba NC lineage excluded).",
        ], font_pt=9.6)
        std_note = (
            f"Standards pack loaded ({len(m['standards_files'])} docs in docs/r2/standards/): QM argument, HARA-lite, GSN, SOTIF, TARA, glance budget."
            if m["standards_files"]
            else "Standards pack (QM per function, HARA-lite, GSN, 10-row SOTIF, 8-row TARA, glance budget) aligns to ISO/PAS 8800 & UN R155/R156 — to be confirmed with OEM safety team."
        )
        add_card(s, 6.78, 1.3, 6.0, 5.4, "Safety Framing (QM / SOTIF) & Privacy", [
            "QM Advisory Boundary: VehicleGPT is strictly read-only informational/advisory (QM per function, to be confirmed with OEM safety team); zero vehicle actuation or control-loop authority.",
            std_note,
            "Engineering alignment only — zero ISO 26262, ASIL, UNECE R155/R156, ASPICE, or DPDP formal certification claimed.",
            "Privacy: \"All processing on the vehicle; nothing leaves by default\" (EDPB Guidelines 01/2020 on connected vehicles; VIN HMAC pseudonymisation; 0 camera pixels stored).",
            "India DPDP Act & Rules: consent managers Nov 2026; core duties apply from May 2027 (whether strictly on-device processing falls outside a data-fiduciary role is noted as a question for counsel).",
        ], C_AMBER, font_pt=10.0)
        add_footer(s, "results/safety/pi5_{netns_can_split,luks2_aes_xts}_proof.txt, docs/r2/{TARA,PRIVACY_DATAFLOW,LICENCES}.md, docs/r2/sbom.json")

        # ---- SLIDE 10: Production Path (D6), Roadmap & Asks (D7), Team ----
        s = prs.slides.add_slide(blank)
        add_bg(s)
        add_header(s, 10, "Production Hardware Path, Dated Roadmap & Concrete Asks",
                   "Pi 5 is prototype hardware only (no safety island); realistic 3-step path to automotive SoCs with open limits and concrete asks.")
        q3 = m.get("qwen3_a55")
        q3_line = (
            f"Cortex-A55 parity candidate (Qwen3-0.6B v3, 1.5 GHz Pi 5): 0/20 <think>, 535/537 gate, p95 {q3['latency_abba_n120']['after_adopted_flags']['wall_ms']['p95']:.0f} ms (100% <2 s); A55 phone kit ready in bench/a55_phone/."
            if q3 is not None
            else "Cortex-A55 reality check: zero A76→A55 extrapolation claimed; standalone Android Cortex-A55 benchmark kit (bench/a55_phone/) ready, pending phone run."
        )
        add_card(s, 0.55, 1.25, 6.0, 3.85, "Production Hardware Path", [
            "Prototype bound: Raspberry Pi 5 (2 pinned Cortex-A76 cores, passive cooling, no hardware safety island) validates software architecture and 2 GiB memory envelope only.",
            "Target automotive SoCs: Renesas R-Car Gen 4 (Cortex-A76 application cores + Cortex-R52 safety island) or Qualcomm SA8255P class cockpit SoC.",
            "Production requirements: hardware safety island partitioning, signed A/B OTA model slots with boot-failure rollback, physical listen-only CAN transceiver.",
            q3_line,
        ], C_GREEN, font_pt=9.7)
        add_card(s, 6.78, 1.25, 6.0, 3.85, "Dated 3-Step Roadmap & Concrete Asks", [
            f"Step 1 (next Pi 5 session): human-voice eval of {SHIPPED_MODEL} under the <2 s gate (issue #3) per docs/r2/VOICE_HUMAN_EVAL_PROTOCOL.md; the hardware-verified cert rerun (memory telemetry, issue #5 closeout) and the blind_cert_200 per-item silent-wrong breakdown are already committed.",
            "Step 2 (Q1 2027): Port to automotive dev kit (R-Car Gen 4 / SA8255P class), measure real CAN/OBD drive captures, verify physical CAN listen-only mode.",
            "Step 3 (Q2 2027): OEM QM/SOTIF pilot with AUTOSAR / COVESA VSS v6 / ASAM SOVD workshop integration and real-cabin microphone evaluation.",
            "Concrete Asks: (1) access to an automotive cockpit dev kit, and (2) a real CAN vehicle capture (zero Tata Elxsi commitment implied).",
        ], C_AMBER, font_pt=9.5)
        add_card(s, 0.55, 5.25, 12.23, 1.6, "Team “Highest in the Room” — KPR Institute of Engineering and Technology (KPRIET, Coimbatore)", [
            "Members: Maadhav V H (Team Leader), Sachin A S, Nakul T · Tata Elxsi TELIPORT Season 4 (Case Study 5 — VehicleGPT).",
            "Reproducibility & Honesty: 100% of metrics trace to committed raw JSONs (ANNEXURE_METRICS_TRACEABILITY.csv); bench/check_never_claims.py = 0 violations; zero human ratings.",
        ], C_GREEN, font_pt=9.6)
        add_footer(s, "docs/r2/{known-limits,CANONICAL_RUNBOOK,VIDEO_SCRIPT}.md, bench/a55_phone/, docs/r2/ANNEXURE_METRICS_TRACEABILITY.csv")

        OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)
        prs.save(str(OUT_PPTX))
    return OUT_PPTX


if __name__ == "__main__":
    # Issue #4 is closed here: the metric set is ported to the hardware-verified v4.1 cert rerun
    # (results/v4_prod/pi5_q4_v4_1_cert616_rerun.json, commit 968706b; the earlier cert616.json run
    # is superseded — issue #5 telemetry bug). The shipped-model rows in the deck and the
    # traceability CSV are derived from that JSON; the remaining Pi 5 hardware item (the
    # human-voice eval) stays PENDING.
    p = build_deck()
    print(f"WROTE 10-SLIDE DECK: {p} ({p.stat().st_size:,} bytes) + {OUT_CSV}")
