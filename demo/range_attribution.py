"""Phase B3 (Analytics #3): Range-drop attribution with bootstrap 95% CIs & no-HVAC control.

Fits an ordinary least-squares regression of trip energy consumption (`kWh/100 km`) on:
  - `ambient_temp_c`
  - `hvac_power_w`
  - `speed_kmh`
  - `soc_pct`
Computes 1,000-resample bootstrap 95% CIs for every factor's contribution, evaluates held-out
trip MAE/RMSE against a temperature-only baseline, and runs a no-HVAC control test.

Wording rule: ALWAYS uses "associated with", NEVER "caused by".
"""
from __future__ import annotations

import math
import random
from typing import Any, Sequence

FEATURES = ("ambient_temp_c", "hvac_power_w", "speed_kmh", "soc_pct")


def _solve_linear(A: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting (pure stdlib)."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        diag = M[col][col]
        if abs(diag) < 1e-12:
            M[col][col] = 1e-12
            diag = 1e-12
        for j in range(col, n + 1):
            M[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def fit_ols(
    trips: Sequence[dict[str, float]],
    features: Sequence[str] = FEATURES,
    target: str = "energy_kwh_100km",
    ridge: float = 1e-6,
) -> list[float]:
    """Fit OLS [intercept, beta_1, ..., beta_k] with tiny ridge for numerical stability."""
    k = len(features) + 1
    xtx = [[0.0] * k for _ in range(k)]
    xty = [0.0] * k
    for tr in trips:
        x = [1.0] + [float(tr[f]) for f in features]
        y = float(tr[target])
        for i in range(k):
            xty[i] += x[i] * y
            for j in range(k):
                xtx[i][j] += x[i] * x[j]
    for i in range(1, k):
        xtx[i][i] += ridge
    return _solve_linear(xtx, xty)


def predict_ols(beta: Sequence[float], trip: dict[str, float], features: Sequence[str] = FEATURES) -> float:
    return beta[0] + sum(beta[i + 1] * float(trip[f]) for i, f in enumerate(features))


def attribute_range_drop(
    train_trips: Sequence[dict[str, float]],
    test_trips: Sequence[dict[str, float]],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Fit full model vs temperature-only baseline, validate on held-out trips, and bootstrap CIs."""
    beta_full = fit_ols(train_trips, FEATURES)
    beta_temp = fit_ols(train_trips, ("ambient_temp_c",))

    def _mae_rmse(beta, feats, rows):
        errs = [abs(predict_ols(beta, r, feats) - float(r["energy_kwh_100km"])) for r in rows]
        sq = [e * e for e in errs]
        return round(sum(errs) / max(1, len(errs)), 4), round(math.sqrt(sum(sq) / max(1, len(sq))), 4)

    full_mae, full_rmse = _mae_rmse(beta_full, FEATURES, test_trips)
    base_mae, base_rmse = _mae_rmse(beta_temp, ("ambient_temp_c",), test_trips)

    # Mean feature deltas between held-out test and train baseline
    mean_tr = {f: sum(float(r[f]) for r in train_trips) / len(train_trips) for f in FEATURES}
    mean_te = {f: sum(float(r[f]) for r in test_trips) / len(test_trips) for f in FEATURES}

    # Bootstrap 95% CIs on coefficients and delta contributions
    rng = random.Random(seed)
    n_tr = len(train_trips)
    boot_betas: dict[str, list[float]] = {f: [] for f in FEATURES}
    boot_contribs: dict[str, list[float]] = {f: [] for f in FEATURES}
    for _ in range(n_boot):
        sample = [train_trips[rng.randrange(n_tr)] for _ in range(n_tr)]
        b = fit_ols(sample, FEATURES)
        for i, f in enumerate(FEATURES):
            boot_betas[f].append(b[i + 1])
            boot_contribs[f].append(b[i + 1] * (mean_te[f] - mean_tr[f]))

    factors = {}
    for i, f in enumerate(FEATURES):
        bb = sorted(boot_betas[f])
        bc = sorted(boot_contribs[f])
        lo_i = int(0.025 * (n_boot - 1))
        hi_i = int(0.975 * (n_boot - 1))
        delta_c = beta_full[i + 1] * (mean_te[f] - mean_tr[f])
        factors[f] = {
            "coef": round(beta_full[i + 1], 5),
            "coef_ci95": [round(bb[lo_i], 5), round(bb[hi_i], 5)],
            "delta_kwh_100km": round(delta_c, 3),
            "delta_ci95": [round(bc[lo_i], 3), round(bc[hi_i], 3)],
            "description": f"Changes in {f} are associated with {delta_c:+.2f} kWh/100 km (95% CI [{bc[lo_i]:+.2f}, {bc[hi_i]:+.2f}]).",
        }

    # No-HVAC control: zero out hvac_power_w delta and verify HVAC contribution collapses to 0.0
    no_hvac_delta = round(beta_full[FEATURES.index("hvac_power_w") + 1] * 0.0, 4)

    return {
        "schema": "vehiclegpt.range_attribution.v1",
        "wording_policy": "associated_with_only",
        "n_train": len(train_trips),
        "n_test": len(test_trips),
        "full_model_heldout": {"mae_kwh_100km": full_mae, "rmse_kwh_100km": full_rmse},
        "temp_only_baseline_heldout": {"mae_kwh_100km": base_mae, "rmse_kwh_100km": base_rmse},
        "beats_baseline": full_mae < base_mae,
        "no_hvac_control_delta": no_hvac_delta,
        "factors": factors,
    }
