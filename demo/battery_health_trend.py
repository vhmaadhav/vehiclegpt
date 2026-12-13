"""Phase C5 (Analytics #7 / Feature F7): Label-free battery-health TREND (estimate only).

Computes a robust Theil-Sen median slope over logged energy-per-1%-SoC (or normalized range/SoC)
across partial-charge / drive sessions.

HONESTY RULES (strictly enforced):
  - Always labelled "estimate" (trend direction + slope with uncertainty band ONLY).
  - NEVER outputs a percent SoH (e.g. "92% SoH") or remaining useful life (RUL).
  - Validated on synthetic degradation curves only (not TUM capacity-labelled ground truth).
"""
from __future__ import annotations

import statistics
from typing import Any, Sequence


def estimate_battery_health_trend(
    sessions: Sequence[dict[str, float]],
) -> dict[str, Any]:
    """Compute label-free Theil-Sen trend on `wh_per_soc_pct` vs `day_idx`.

    Each session dict has `{"day_idx": float, "wh_per_soc_pct": float}`.
    """
    pts = [(float(s["day_idx"]), float(s["wh_per_soc_pct"])) for s in sessions]
    n = len(pts)
    if n < 5:
        return {
            "feature": "F7_battery_health_trend",
            "label": "estimate (insufficient logged sessions)",
            "provenance": "label_free_logged_sessions_only",
            "n_sessions": n,
            "trend_direction": "insufficient_data",
            "slope_wh_per_soc_per_30d": None,
            "disclaimer": "Label-free trend estimate only; no percent SoH or remaining life is computed.",
        }

    slopes: list[float] = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = pts[j][0] - pts[i][0]
            if abs(dx) > 1e-6:
                slopes.append((pts[j][1] - pts[i][1]) / dx)

    med_slope_per_day = statistics.median(slopes)
    slope_30d = round(med_slope_per_day * 30.0, 4)
    slopes_sorted = sorted(slopes)
    q10 = round(slopes_sorted[int(0.10 * (len(slopes_sorted) - 1))] * 30.0, 4)
    q90 = round(slopes_sorted[int(0.90 * (len(slopes_sorted) - 1))] * 30.0, 4)

    if slope_30d < -1.5 and q90 < 0.0:
        direction = "declining_trend_estimate"
    elif slope_30d > 1.5 and q10 > 0.0:
        direction = "improving_or_seasonal_recovery_estimate"
    else:
        direction = "stable_trend_estimate"

    return {
        "feature": "F7_battery_health_trend",
        "label": "estimate (label-free trend only; not a percent SoH or remaining-life rating)",
        "provenance": "synthetic_degradation_validated_only",
        "n_sessions": n,
        "trend_direction": direction,
        "slope_wh_per_soc_per_30d": slope_30d,
        "band_p10_p90_per_30d": [q10, q90],
        "disclaimer": "Label-free trend estimate only; no percent SoH or remaining life is computed.",
    }
