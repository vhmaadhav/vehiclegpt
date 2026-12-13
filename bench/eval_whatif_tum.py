#!/usr/bin/env python3
"""What-if planner holdout on real TUM BMW i3 trips (laptop, no LLM).

Reuses the TUM loader and the 70/30 split of bench/eval_tum_i3_attribution.py (every 3rd trip held
out). The speed model of demo/whatif.py is fitted on the training trips only. Each held-out trip is
predicted from its speed profile: the energy per km of a profile is the distance-weighted mean of
the modelled kWh/100 km at each sample speed (1 Hz, d = v * dt). The ambient-only baseline is the
temperature-only ridge of the attribution script (reproduced here, not copied).

Reports MAE for both, and a paired bootstrap 95% CI on MAE(model) - MAE(baseline) (seed 42,
1000 resamples). If the CI crosses zero the label is "directional, not significant".
Wording: the model estimates, it does not forecast; results are associated with the logged data.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import eval_tum_i3_attribution as ev  # noqa: E402
from bench import run_manifest  # noqa: E402
from demo import whatif  # noqa: E402

DEFAULT_DATA = "/data/vgpt-realdata/tum_i3"
DEFAULT_OUT = "results/whatif/tum_holdout.json"
N_BOOT = 1000
SEED = 42
LABEL_DIRECTIONAL = "directional, not significant"


def speed_profile(csv_path: Path) -> list[tuple[float, float]]:
    """(speed_kmh, distance_km) per 1 Hz sample, same gap rule as the attribution loader."""
    with csv_path.open("r", encoding="latin-1", newline="") as fh:
        reader = csv.reader(fh, delimiter=";")
        headers = next(reader, None)
        if not headers:
            return []
        i_t = ev._find_col(headers, "time [s]")
        i_v = ev._find_col(headers, "velocity [km/h]")
        if i_t is None or i_v is None:
            return []
        out: list[tuple[float, float]] = []
        prev_t = None
        for row in reader:
            t = ev._fval(row, i_t)
            v = ev._fval(row, i_v)
            if t is None or v is None:
                continue
            if prev_t is not None:
                dt_s = t - prev_t
                if 0.0 < dt_s <= 2.0 and v > 0.5:
                    out.append((v, (v / 3600.0) * dt_s))
            prev_t = t
        return out


def predict_profile(model: whatif.SpeedModel, profile: list[tuple[float, float]], amb_c: float | None) -> float | None:
    """Distance-weighted kWh/100 km over the profile, ambient moved from the model's to the trip's."""
    num = den = 0.0
    for v, d in profile:
        num += model.point(v, amb_c) * d
        den += d
    return num / den if den > 0 else None


def _ridge_temp_only(train: list[dict[str, Any]]) -> list[float]:
    return ev._fit_ridge([[1.0, t["ambient_temp_c"]] for t in train], [t["energy_kwh_100km"] for t in train], 0.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="What-if speed model holdout on real TUM BMW i3 trips.")
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"TUM data not found: {data_dir} (expected the BMW i3 CSVs; nothing downloaded)", file=sys.stderr)
        return 2
    csvs = sorted(data_dir.glob("Trip*.csv"))
    trips, profiles, shas = [], {}, {}
    for p in csvs:
        row = ev.summarize_trip(p)
        if row is None:
            continue
        trips.append(row)
        profiles[row["trip_id"]] = speed_profile(p)
        shas[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()

    # Same split as bench/eval_tum_i3_attribution.py: every 3rd trip (index % 3 == 2) is held out.
    train = [t for i, t in enumerate(trips) if i % 3 != 2]
    test = [t for i, t in enumerate(trips) if i % 3 == 2]

    w_base = _ridge_temp_only(train)
    base_err = [abs(t["energy_kwh_100km"] - (w_base[0] + w_base[1] * t["ambient_temp_c"])) for t in test]

    wrows = [{"mean_speed_kmh": t["speed_kmh"], "mean_energy_kwh_100km": t["energy_kwh_100km"],
              "ambient_temp_c": t["ambient_temp_c"]} for t in train]
    model = whatif.fit(wrows)

    preds, keep = [], []
    for t in test:
        pr = predict_profile(model, profiles[t["trip_id"]], t["ambient_temp_c"])
        if pr is None:
            continue
        preds.append(pr)
        keep.append(t)
    model_err = [abs(t["energy_kwh_100km"] - p) for t, p in zip(keep, preds)]
    base_err_k = [abs(t["energy_kwh_100km"] - (w_base[0] + w_base[1] * t["ambient_temp_c"])) for t in keep]

    n = len(keep)
    mae_model = sum(model_err) / max(1, n)
    mae_base = sum(base_err_k) / max(1, n)

    rng = random.Random(SEED)
    diffs = []
    for _ in range(N_BOOT):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(model_err[i] - base_err_k[i] for i in idx) / max(1, n))
    diffs.sort()
    ci_lo, ci_hi = diffs[int(0.025 * N_BOOT)], diffs[min(N_BOOT - 1, int(0.975 * N_BOOT))]
    if ci_lo > 0.0:
        label = "significant: model worse than ambient-only baseline"
    elif ci_hi < 0.0:
        label = "significant: model better than ambient-only baseline"
    else:
        label = LABEL_DIRECTIONAL

    # Mean-speed variant (the trip-level input the what-if tool takes), for transparency.
    ms_err = []
    for t in keep:
        p = model.point(t["speed_kmh"], t["ambient_temp_c"])
        ms_err.append(abs(t["energy_kwh_100km"] - p))
    mae_mean_speed = sum(ms_err) / max(1, n)
    rng2 = random.Random(SEED)
    ms_diffs = []
    for _ in range(N_BOOT):
        idx = [rng2.randrange(n) for _ in range(n)]
        ms_diffs.append(sum(ms_err[i] - base_err_k[i] for i in idx) / max(1, n))
    ms_diffs.sort()
    ms_lo, ms_hi = ms_diffs[int(0.025 * N_BOOT)], ms_diffs[min(N_BOOT - 1, int(0.975 * N_BOOT))]
    ms_label = ("significant: model worse than ambient-only baseline" if ms_lo > 0.0 else
                "significant: model better than ambient-only baseline" if ms_hi < 0.0 else LABEL_DIRECTIONAL)

    out = {
        "schema": "vehiclegpt.whatif_tum_holdout.v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": "TUM BMW i3 Battery and Heating Data in Real Driving Cycles (DOI 10.21227/6jr9-5235)",
        "licence": "CC BY 4.0",
        "split": "every 3rd trip held out (index % 3 == 2), as bench/eval_tum_i3_attribution.py",
        "valid_trips_used": len(trips),
        "train_trips": len(train),
        "heldout_trips": n,
        "model": {
            "name": "whatif speed model: 20 km/h binned medians blended with VEHICLE_SPEC road-load prior",
            "prior_strength_trips": whatif.PRIOR_STRENGTH,
            "ambient_c_model": round(model.ambient_c, 2),
            "ambient_term_kwh_100km_per_c": round(model.amb_b, 4),
            "ambient_term_intercept_kwh_100km": round(model.amb_a, 4),
            "ambient_source": model.ambient_source,
            "prediction": "distance-weighted mean over the 1 Hz speed profile (headline); the mean-speed variant is the trip-level input the what-if tool takes",
        },
        "heldout_mae_model_kwh_100km": round(mae_model, 3),
        "heldout_mae_model_mean_speed_variant_kwh_100km": round(mae_mean_speed, 3),
        "mean_speed_variant_paired_bootstrap_95ci_mae_delta": [round(ms_lo, 3), round(ms_hi, 3)],
        "mean_speed_variant_significance_label": ms_label,
        "heldout_mae_ambient_only_baseline_kwh_100km": round(mae_base, 3),
        "baseline_temp_only_ridge_coefficients": [round(w_base[0], 4), round(w_base[1], 4)],
        "mae_delta_model_minus_baseline_kwh_100km": round(mae_model - mae_base, 3),
        "paired_bootstrap_95ci_mae_delta": [round(ci_lo, 3), round(ci_hi, 3)],
        "bootstrap": {"n_resamples": N_BOOT, "seed": SEED},
        "significance_label": label,
        "reference_attribution_baseline_mae_kwh_100km": 1.912,
        "notes": [
            "Consumption is measured total (traction plus HVAC) per trip; both predictors target the same quantity.",
            "The model is fitted on training trips only. The ambient term is a linear OLS on the speed-part residual, so it is a fitted HVAC proxy, not a physics HVAC model (VEHICLE_SPEC has no HVAC coefficient).",
        ],
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    run_manifest.write_manifest(
        out_p.with_name(out_p.stem + ".run-manifest.json"),
        harness_path=Path(__file__),
        extra={"stage": "whatif_tum_holdout", "licence": "CC BY 4.0", "valid_trips": len(trips),
               "heldout_trips": n, "input_sha256": shas},
    )
    print(f"WHATIF TUM HOLDOUT | n_heldout={n} | model MAE={mae_model:.3f} | baseline MAE={mae_base:.3f} "
          f"| delta CI95=[{ci_lo:.3f}, {ci_hi:.3f}] | {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
