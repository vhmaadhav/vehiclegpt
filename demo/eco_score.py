"""Phase C6 (Feature F17): Eco-driving score with published transparent weights.

Published weights (sum = 1.0):
  - 0.40 : Smoothness (low RMS longitudinal jerk, m/s^3)
  - 0.35 : Speed efficiency band (share of moving time in 30..85 km/h)
  - 0.25 : Regenerative braking recovery share (regen_kwh / total_decel_kwh)
"""
from __future__ import annotations

from typing import Any

PUBLISHED_WEIGHTS = {
    "smoothness_jerk": 0.40,
    "speed_band": 0.35,
    "regen_share": 0.25,
}


def compute_eco_score(
    *,
    rms_jerk_ms3: float,
    pct_time_in_eco_speed_band: float,
    regen_share_fraction: float,
) -> dict[str, Any]:
    """Compute a 0..100 eco-driving score with explicit published weights."""
    # Smoothness: 0.0 m/s^3 -> 100, >= 3.0 m/s^3 -> 0
    s_jerk = max(0.0, min(100.0, (1.0 - float(rms_jerk_ms3) / 3.0) * 100.0))
    s_speed = max(0.0, min(100.0, float(pct_time_in_eco_speed_band) * 100.0))
    s_regen = max(0.0, min(100.0, float(regen_share_fraction) * 100.0))

    total = (
        PUBLISHED_WEIGHTS["smoothness_jerk"] * s_jerk
        + PUBLISHED_WEIGHTS["speed_band"] * s_speed
        + PUBLISHED_WEIGHTS["regen_share"] * s_regen
    )
    return {
        "feature": "F17_eco_driving_score",
        "score_0_100": round(total, 1),
        "published_weights": dict(PUBLISHED_WEIGHTS),
        "components": {
            "smoothness_jerk": round(s_jerk, 1),
            "speed_band": round(s_speed, 1),
            "regen_share": round(s_regen, 1),
        },
    }
