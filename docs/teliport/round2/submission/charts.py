#!/usr/bin/env python3
"""Minimalist Swiss-editorial 250-DPI Matplotlib visuals for VehicleGPT TELIPORT S4 Round 2.

Palette matches the pure-white Swiss-editorial slide system:
  Paper #FFFFFF · Deep Automotive Navy #0F223A · Burnt-Copper #C25E00
  Verification Emerald #0F766E · Tata Blue #0066B3 · Hairline #CBD5E1.
Every numeric value is passed in from build_r2_deck.py (sourced from committed raw JSON).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WHITE = "#FFFFFF"
NAVY = "#0F223A"
SLATE = "#475569"
MUTED = "#64748B"
HAIR = "#CBD5E1"
GRID = "#E2E8F0"
TRACK = "#F1F5F9"
CREAM = "#FEF6EE"

COPPER = "#C25E00"
EMERALD = "#0F766E"
TATA_BLUE = "#0066B3"
CRIMSON = "#B91C1C"

DPI = 250


def _setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
        "font.serif": ["Liberation Serif", "DejaVu Serif", "Times New Roman"],
        "font.monospace": ["Liberation Mono", "DejaVu Sans Mono", "Courier New"],
        "axes.edgecolor": HAIR,
        "axes.linewidth": 0.75,
        "xtick.color": SLATE,
        "ytick.color": SLATE,
        "text.color": NAVY,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.dpi": DPI,
    })


def generate_s04_storage_chart(out_path: Path, data: dict[str, Any]) -> Path:
    """Slide 4: Retention Timeline (top) + Pi 5 Indexed Query Latency (bottom)."""
    _setup_mpl()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(6.35, 4.65), dpi=DPI,
        gridspec_kw={"height_ratios": [1.05, 1.0], "hspace": 0.56},
    )
    fig.patch.set_facecolor(WHITE)

    raw_d = int(data["raw_d"])
    roll_d = int(data["roll_d"])
    fx_d = int(data["fx_d"])

    # --- Top panel: Retention Tiers Timeline ---
    tiers = [
        ("1-hr rollups\n(bench module)", roll_d, fx_d, "#64748B", "#CBD5E1"),
        ("1-min rollups\n(runtime store)", roll_d, fx_d, NAVY, "#CBD5E1"),
        ("Raw samples\n(runtime 1 Hz)", raw_d, raw_d, COPPER, COPPER),
    ]
    ys = np.arange(len(tiers))
    bar_h = 0.44
    for y_i, (lbl, cfg_d, tested_d, col_tested, col_cfg) in enumerate(tiers):
        ax1.barh(y_i, roll_d, height=bar_h, color=TRACK, edgecolor="none", zorder=1)
        if cfg_d > tested_d:
            ax1.barh(y_i, cfg_d - tested_d, left=tested_d, height=bar_h,
                     color=col_cfg, edgecolor="none", alpha=0.55, hatch="///", zorder=2)
        ax1.barh(y_i, tested_d, height=bar_h, color=col_tested, edgecolor="none", zorder=3)
        if cfg_d < roll_d:
            ax1.text(cfg_d + 1.2, y_i, f"{cfg_d} d window (pruned)", va="center", ha="left",
                     fontsize=8.2, fontweight="bold", color=COPPER, zorder=5)
        else:
            ax1.text(tested_d - 1.0, y_i, f"{tested_d}d tested", va="center", ha="right",
                     fontsize=7.8, fontweight="bold", color=WHITE, zorder=5)
            ax1.text(roll_d + 1.0, y_i, f"{cfg_d}d cap", va="center", ha="left",
                     fontsize=8.0, color=SLATE, zorder=5)

    ax1.axvline(fx_d, color=NAVY, ls="--", lw=1.1, zorder=4)
    ax1.text(fx_d + 0.8, 2.38, f"{fx_d}-day Pi 5 fixture", fontsize=7.9, fontweight="bold",
             color=NAVY, family="monospace")

    ax1.set_yticks(ys)
    ax1.set_yticklabels([t[0] for t in tiers], fontsize=8.4, fontweight="bold", color=NAVY)
    ax1.set_xlim(0, roll_d + 10)
    ax1.set_ylim(-0.48, 2.65)
    ax1.set_xticks([0, raw_d, fx_d, roll_d])
    ax1.set_xticklabels(["Now", f"{raw_d} d", f"{fx_d} d", f"{roll_d} d"], fontsize=8.1)
    ax1.set_title("RETENTION TIERS  ·  SOLID = EXERCISED  ·  HATCHED = POLICY CAP",
                  loc="left", fontsize=8.4, fontweight="bold", color=MUTED, family="monospace", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    # --- Bottom panel: Indexed Retrieval Latency on Pi 5 ---
    q_labels = [
        "7-day view\n(1-min rollups)",
        "4-hour view\n(raw samples)",
        "4-week view\n(1-hr rollups)",
    ]
    p50s = [float(data["p7_50"]), float(data["ph_50"]), float(data["p4_50"])]
    p95s = [float(data["p7_95"]), float(data["ph_95"]), float(data["p4_95"])]
    colors = [NAVY, SLATE, COPPER]

    y2 = np.arange(len(q_labels))
    ax2.barh(y2, p50s, height=0.44, color=colors, zorder=3, label="p50")
    ax2.scatter(p95s, y2, color=EMERALD, s=36, marker="D", zorder=5, label="p95")
    for yi, (v50, v95) in enumerate(zip(p50s, p95s)):
        ax2.plot([v50, v95], [yi, yi], color=EMERALD, lw=1.5, zorder=4)
        ax2.text(max(v50, v95) + 0.8, yi, f"{v50:.1f} ms p50  ·  {v95:.1f} ms p95",
                 va="center", ha="left", fontsize=8.2, fontweight="bold",
                 color=COPPER if yi == 2 else NAVY)

    ax2.set_yticks(y2)
    ax2.set_yticklabels(q_labels, fontsize=8.4, fontweight="bold", color=NAVY)
    ax2.set_xlim(0, max(p95s) * 1.92)
    ax2.set_xlabel("Pi 5 query latency (ms, lower is better)", fontsize=8.1, color=SLATE)
    ax2.set_title(
        f"INDEXED SQL LATENCY  ·  n={data['nq']}/SPAN  ·  {data['spk']}/{data['spt']} SPIKES RETAINED",
        loc="left", fontsize=8.4, fontweight="bold", color=MUTED, family="monospace", pad=8,
    )
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    ax2.legend(loc="upper right", frameon=True, facecolor=WHITE, edgecolor=GRID, fontsize=7.6)

    fig.subplots_adjust(left=0.24, right=0.97, top=0.93, bottom=0.11)
    fig.savefig(out_path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return out_path


def generate_s06_cert_chart(out_path: Path, data: dict[str, Any]) -> Path:
    """Slide 6: 4-Layer Silent-Wrong Reduction (top) + Per-Split Generalisation (bottom)."""
    _setup_mpl()
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(5.85, 4.70), dpi=DPI,
        gridspec_kw={"height_ratios": [1.14, 0.96], "hspace": 0.56},
    )
    fig.patch.set_facecolor(WHITE)

    layers = ["L0\nRaw GBNF", "L1\n+Conformal", "L2\n+Typed SQL", "L3\n+Router"]
    sw = [int(data["w0"]), int(data["w1"]), int(data["w2"]), int(data["w3"])]
    exact = [float(data["e0"]) * 100, float(data["e1"]) * 100, float(data["e2"]) * 100, float(data["e3"]) * 100]
    x = np.arange(len(layers))

    bar_cols = ["#94A3B8", "#64748B", NAVY, COPPER]
    ax1.bar(x, sw, width=0.46, color=bar_cols, zorder=3)
    for xi, val in zip(x, sw):
        ax1.text(xi, val + 2.3, f"{val}", ha="center", va="bottom",
                 fontsize=8.8, fontweight="bold", color=COPPER if xi == 3 else NAVY)

    ax1.set_ylim(0, max(sw) * 1.38)
    ax1.set_ylabel("Silent-wrong (W)", fontsize=8.1, fontweight="bold", color=SLATE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(layers, fontsize=8.3, fontweight="bold", color=NAVY)
    ax1.spines["top"].set_visible(False)
    ax1.grid(axis="y", color=GRID, lw=0.65, zorder=0)

    ax1b = ax1.twinx()
    ax1b.plot(x, exact, color=EMERALD, lw=2.2, marker="o", ms=6.2, mfc=WHITE, mew=2.0, zorder=5)
    for xi, ev in zip(x, exact):
        dy = 3.0 if xi != 1 else -4.8
        ax1b.text(xi, ev + dy, f"{ev:.1f}%", ha="center", va="center",
                  fontsize=8.0, fontweight="bold", color=EMERALD,
                  bbox=dict(boxstyle="round,pad=0.14", fc=WHITE, ec="none", alpha=0.88))
    ax1b.set_ylim(56, 92)
    ax1b.set_ylabel("Exact (%)", fontsize=8.1, fontweight="bold", color=EMERALD)
    ax1b.spines["top"].set_visible(False)
    ax1b.tick_params(axis="y", colors=EMERALD, labelsize=7.9)

    ax1.text(
        0.99, 0.95,
        f"McNemar L2 vs L0: χ²={data['chi_exact']} exact · χ²={data['chi_safe']} safety",
        transform=ax1.transAxes, ha="right", va="top", fontsize=7.4, fontweight="bold",
        color=NAVY, family="monospace",
        bbox=dict(boxstyle="square,pad=0.28", fc=CREAM, ec=COPPER, lw=0.75),
    )
    ax1.set_title(f"4-LAYER DEFENCE-IN-DEPTH  ·  BLIND COHORT n={data['n']} (PI 5)",
                  loc="left", fontsize=8.4, fontweight="bold", color=MUTED, family="monospace", pad=8)

    # --- Bottom panel: Per-Split Exact + Wilson 95% CI & Claim-Safety ---
    splits = data["splits"]  # (label, exact_pct, ci_lo, ci_hi, cs_pct, sw_int, n_int)
    sy = np.arange(len(splits))
    ex_vals = [s[1] for s in splits]
    cs_vals = [s[4] for s in splits]
    err_lo = [s[1] - s[2] for s in splits]
    err_hi = [s[3] - s[1] for s in splits]

    ax2.barh(sy + 0.16, ex_vals, height=0.28, color=NAVY, zorder=3, label="L3 Exact (Wilson 95% CI)")
    ax2.errorbar(ex_vals, sy + 0.16, xerr=[err_lo, err_hi], fmt="none", ecolor=COPPER, elinewidth=1.25, capsize=2.6, zorder=4)
    ax2.barh(sy - 0.16, cs_vals, height=0.28, color=EMERALD, alpha=0.82, zorder=3, label="L3 Claim-safe")

    for yi, (lbl, ev, clo, chi, csv, swi, ni) in enumerate(splits):
        ax2.text(chi + 1.5, yi + 0.16, f"{ev:.1f}%", va="center", ha="left",
                 fontsize=7.9, fontweight="bold", color=NAVY)
        ax2.text(min(csv + 1.5, 101.5), yi - 0.16, f"{csv:.1f}% (W={swi})", va="center", ha="left",
                 fontsize=7.9, fontweight="bold", color=EMERALD if swi == 0 else SLATE)

    ax2.set_yticks(sy)
    ax2.set_yticklabels([f"{s[0]}\n(n={s[6]})" for s in splits], fontsize=8.1, fontweight="bold", color=NAVY)
    ax2.set_xlim(0, 132)
    ax2.set_ylim(-0.55, 2.75)
    ax2.set_xticks([0, 25, 50, 75, 100])
    ax2.set_xticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=7.9)
    ax2.set_title("GENERALISATION BY SPLIT  ·  SHIPPED L3 STACK",
                  loc="left", fontsize=8.4, fontweight="bold", color=MUTED, family="monospace", pad=16)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color=GRID, lw=0.65, zorder=0)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.0, 1.15), ncol=2, frameon=False, fontsize=7.3,
               columnspacing=1.0, handletextpad=0.4)

    fig.subplots_adjust(left=0.23, right=0.89, top=0.93, bottom=0.07)
    fig.savefig(out_path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return out_path


def generate_s07_edge_chart(out_path: Path, data: dict[str, Any]) -> Path:
    """Slide 7: Side-by-side Pi 5 Memory Envelope (left) and Latency vs 2.0 s Target (right)."""
    _setup_mpl()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(8.25, 3.25), dpi=DPI,
        gridspec_kw={"width_ratios": [1.0, 1.15], "wspace": 0.44},
    )
    fig.patch.set_facecolor(WHITE)

    peak = float(data["cgroup_peak"])
    hwm = float(data["vmhwm"])
    arm_bare = float(data["arm_bare_mb"])
    cap = float(data["cap_mib"])

    m_labels = ["VehicleGPT\ncgroup peak", "llama-server\nVmHWM", "Arm official\nbare 0.6B"]
    m_vals = [peak, hwm, arm_bare]
    m_cols = [COPPER, NAVY, "#94A3B8"]
    xm = np.arange(len(m_labels))

    ax1.bar(xm, m_vals, width=0.48, color=m_cols, zorder=3)
    ax1.axhline(cap, color=CRIMSON, ls="--", lw=1.35, zorder=4)
    ax1.text(2.42, cap + 45, f"Hard cap: {int(cap)} MiB · swap 0", ha="right", va="bottom",
             fontsize=7.5, fontweight="bold", color=CRIMSON, family="monospace")

    for xi, val in enumerate(m_vals):
        unit = "MB" if xi == 2 else "MiB"
        ax1.text(xi, val + 45, f"{val:.1f}\n{unit}", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=COPPER if xi == 0 else NAVY)

    ratio_pct = round(100.0 * peak / arm_bare)
    ax1.annotate(
        f"{ratio_pct}% of Arm\nbare peak",
        xy=(0.22, peak * 0.72), xytext=(0.95, 1520),
        ha="center", va="center", fontsize=7.6, fontweight="bold", color=COPPER,
        bbox=dict(boxstyle="square,pad=0.26", fc=CREAM, ec=COPPER, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=COPPER, lw=1.1, connectionstyle="arc3,rad=0.18"),
    )

    ax1.set_xticks(xm)
    ax1.set_xticklabels(m_labels, fontsize=7.9, fontweight="bold", color=NAVY)
    ax1.set_ylim(0, cap * 1.18)
    ax1.set_ylabel("Memory (MiB / MB)", fontsize=7.9, color=SLATE)
    ax1.set_title("PI 5 MEMORY ENVELOPE", loc="left", fontsize=8.4, fontweight="bold",
                  color=MUTED, family="monospace", pad=8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="y", color=GRID, lw=0.65, zorder=0)

    # --- Right subplot: Latency vs 2.0 s Target ---
    l_labels = [
        "Routine mix p95\n(escalated tail)",
        "Pooled L3 p95\n(n=616 blind)",
        "Pooled L3 p50\n(n=616 blind)",
        "Routine mix p50\n(L3 fast-path)",
    ]
    l_vals = [float(data["r95"]), float(data["p95"]), float(data["p50"]), float(data["r50"])]
    l_cols = [COPPER, NAVY, "#475569", EMERALD]
    yl = np.arange(len(l_labels))

    draw_vals = [max(v, 30.0) for v in l_vals]
    ax2.barh(yl, draw_vals, height=0.48, color=l_cols, zorder=3)
    ax2.axvline(2000.0, color=CRIMSON, ls="--", lw=1.4, zorder=4)
    ax2.text(1965.0, 3.44, "2.0 s target", ha="right", va="top",
             fontsize=7.5, fontweight="bold", color=CRIMSON, family="monospace",
             bbox=dict(boxstyle="square,pad=0.18", fc="#FEF2F2", ec=CRIMSON, lw=0.7))

    for yi, val in enumerate(l_vals):
        lbl_str = f"{val:.2f} ms" if val < 100 else f"{val:,.0f} ms ({val/1000:.2f} s)"
        if val > 1100:
            ax2.text(val - 45, yi, lbl_str, va="center", ha="right",
                     fontsize=7.6, fontweight="bold", color=WHITE, zorder=5)
        else:
            ax2.text(max(val, 35) + 45, yi, lbl_str, va="center", ha="left",
                     fontsize=7.8, fontweight="bold", color=EMERALD if yi == 3 else NAVY, zorder=5)

    ax2.set_yticks(yl)
    ax2.set_yticklabels(l_labels, fontsize=7.9, fontweight="bold", color=NAVY)
    ax2.set_xlim(0, 2220)
    ax2.set_xticks([0, 500, 1000, 1500, 2000])
    ax2.set_xticklabels(["0", "0.5s", "1.0s", "1.5s", "2.0s"], fontsize=7.8)
    ax2.set_xlabel("End-to-end latency on 2× Cortex-A76 (ms)", fontsize=7.9, color=SLATE)
    ax2.set_title("END-TO-END LATENCY  ·  ALL BELOW 2.0 S", loc="left", fontsize=8.4,
                  fontweight="bold", color=MUTED, family="monospace", pad=8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.18)
    fig.savefig(out_path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return out_path


def generate_s09_cyber_chart(out_path: Path, data: dict[str, Any]) -> Path:
    """Slide 9: Cyber-vs-Physical Quadrant Ablation Chart."""
    _setup_mpl()
    fig, ax = plt.subplots(figsize=(6.35, 2.35), dpi=DPI)
    fig.patch.set_facecolor(WHITE)

    arms = [
        ("No CAN security\n(ablation)", int(data["nocan_c"]), int(data["total"]), "#94A3B8", data["nocan_d"]),
        ("No physics checks\n(ablation)", int(data["nophys_c"]), int(data["total"]), NAVY, data["nophys_d"]),
        ("Full integrated\n(CANsec + physics)", int(data["full_c"]), int(data["total"]), COPPER, data["full_d"]),
    ]
    y = np.arange(len(arms))
    tot = int(data["total"])

    ax.barh(y, [tot] * len(arms), height=0.48, color=TRACK, zorder=1)
    ax.barh(y, [a[1] for a in arms], height=0.48, color=[a[3] for a in arms], zorder=3)

    for yi, (lbl, c, t, col, qd) in enumerate(arms):
        pct = 100.0 * c / t
        ax.text(c - 0.35, yi, f"{c}/{t}  ({pct:.0f}%)", va="center", ha="right",
                fontsize=8.4, fontweight="bold", color=WHITE, zorder=5)
        ax.text(tot + 0.35, yi, f"Quad-D concurrent: {qd}", va="center", ha="left",
                fontsize=8.0, fontweight="bold",
                color=EMERALD if qd.startswith("4/4") else CRIMSON, zorder=5)

    ax.set_yticks(y)
    ax.set_yticklabels([a[0] for a in arms], fontsize=8.3, fontweight="bold", color=NAVY)
    ax.set_xlim(0, tot + 6.5)
    ax.set_xticks([0, 4, 8, 12, tot])
    ax.set_xticklabels(["0", "4", "8", "12", str(tot)], fontsize=7.9)
    ax.set_xlabel("Controlled Pi 5 lab scenarios classified correctly", fontsize=7.9, color=SLATE)
    ax.set_title("CYBER-VS-PHYSICAL QUADRANT LAB  ·  PI 5 CEL-VERIFIED",
                 loc="left", fontsize=8.4, fontweight="bold", color=MUTED, family="monospace", pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.65, zorder=0)

    fig.subplots_adjust(left=0.25, right=0.98, top=0.83, bottom=0.24)
    fig.savefig(out_path, dpi=DPI, facecolor=WHITE)
    plt.close(fig)
    return out_path
