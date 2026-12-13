"""What-if range planner (feat/r2-copilot-whatif).

Answers three estimated questions from the logged trips of one vehicle in the store:

  range_gain   "If I drive at 90 instead of 110, how much range do I gain?"
  feasibility  "Can I do 180 km with 40% left?"
  max_speed    "What speed gets me there with 15% reserve?"

Model: speed -> kWh/100 km. Logged trips give binned medians (speed bins of 20 km/h), each
blended with a physics prior by pseudo-count weight (PRIOR_STRENGTH trips per bin). The prior
is the VEHICLE_SPEC road-load curve (rolling + aero, air density and rolling resistance at the
ambient temperature) plus the auxiliary load. HVAC has no coefficient in VEHICLE_SPEC, so the
ambient-dependent HVAC load is not modelled; it only reaches the answer through the logged
trips. The interval is a residual bootstrap (fixed seed) on the in-sample residuals.

Every number in a spoken line or card comes from the envelope built here; the wording is
"estimated" / "at this model" and never a forecast or a certainty. Pure stdlib.
"""
from __future__ import annotations

import random
import re
import statistics
from typing import Any

from . import analytics as an
from . import catalogue as cat
from . import tools as T
from . import trip_advisor as ta
from .store import Reader

TOOL = cat.WHATIF_TOOL
BIN_KMH = 20.0
PRIOR_STRENGTH = 5.0          # pseudo-trips per bin given to the physics prior
N_BOOT = 1000
SEED = 42
SPEED_LO, SPEED_HI = 30, 130  # km/h search grid for max_speed and the plausible range of answers
DEFAULT_SOC = 100.0
DEFAULT_RESERVE = 15.0
DEFAULT_AMBIENT_C = 20.0
FALLBACK_REL_HALF_WIDTH = 0.20
MIN_RESID = 3
CONS_MIN, CONS_MAX = 3.0, 60.0  # kWh/100 km plausibility for logged trip means
FIT_SPEED_LO, FIT_SPEED_HI = 10.0, 150.0  # logged trips used for the fit (wider than the query grid)

# ---------- routing -----------------------------------------------------------------

TRIGGER_RE = re.compile(
    r"\b(?:if i|instead of|what speed|max(?:imum)? speed|top speed|how fast|can i|could i|"
    r"make it|reach|gets? me there|how much range|range gain|gain (?:more )?range|more range|"
    r"left at|with \d+(?:\.\d+)?\s*%)\b",
    re.I,
)
SPEED_UNIT_RE = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(?:km\s*/\s*h|kmh|kph|km per hour|kilomet(?:er|re)s? per hour)", re.I)
SPEED_AT_RE = re.compile(r"\b(?:at|speed of|to)\s+(\d{2,3}(?:\.\d+)?)\b(?!\s*(?:%|km\b|kwh))", re.I)
SPEED_INSTEAD_RE = re.compile(r"\binstead of\s+(\d{2,3}(?:\.\d+)?)\b(?!\s*(?:%|km\b))", re.I)
DIST_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:km|kilomet(?:er|re)s?)\b(?!\s*(?:/|per\s+h))", re.I)
PCT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.I)
FLOOR_AFTER_RE = re.compile(r"^\s*(?:reserve|buffer|margin|spare|floor|in hand)\b", re.I)
FLOOR_BEFORE_RE = re.compile(r"\b(?:arriv\w*|keep\w*|end\w*|finish\w*|leav\w*)\s+(?:with\s+|at\s+|about\s+)*$", re.I)
START_AFTER_RE = re.compile(r"^\s*(?:left|remain\w*|battery|charge|soc|state of charge)\b", re.I)
START_BEFORE_RE = re.compile(r"\b(?:from|starting|start|now|currently|have|has|with|at)\s+(?:about\s+|around\s+)?$", re.I)
RANGE_WORD_RE = re.compile(r"\b(?:range|gain|gained|more|extra|further|farther|save|saving|additional)\b", re.I)
MAX_SPEED_RE = re.compile(r"\b(?:what speed|max(?:imum)? speed|top speed|how fast|fastest)\b", re.I)


def _num(s: str) -> float:
    return float(s)


def parse_slots(question: str) -> dict[str, Any]:
    """Deterministic slot parser. Returns speeds (km/h, in question order), distance_km,
    soc_pct (start state of charge if stated), reserve_pct (arrival floor if stated)."""
    text = question or ""
    found: dict[int, float] = {}
    for rx in (SPEED_UNIT_RE, SPEED_AT_RE, SPEED_INSTEAD_RE):
        for m in rx.finditer(text):
            found.setdefault(m.start(1), _num(m.group(1)))
    speeds = [v for _, v in sorted(found.items())]
    speeds = [v for v in speeds if SPEED_LO <= v <= SPEED_HI]

    dist = None
    m = DIST_RE.search(text)
    if m:
        dist = _num(m.group(1))

    reserve = soc = None
    for m in PCT_RE.finditer(text):
        val = _num(m.group(1))
        if not 0.0 <= val <= 100.0:
            continue
        after = text[m.end():m.end() + 40]
        before = text[max(0, m.start() - 40):m.start()]
        if FLOOR_AFTER_RE.search(after) or FLOOR_BEFORE_RE.search(before):
            if reserve is None:
                reserve = val            # "X% reserve", "arrive with X%", "keep X%": arrival floor
        elif START_AFTER_RE.search(after) or START_BEFORE_RE.search(before):
            if soc is None:
                soc = val                # "with X% left", "from X%", "I have X%": state of charge now
        elif reserve is None:
            reserve = val               # a bare percent in a trip question is the arrival floor
    return {"speeds": speeds, "distance_km": dist, "soc_pct": soc, "reserve_pct": reserve}


def classify(question: str) -> tuple[str | None, str]:
    """Return (question_type, missing_slot_message). Type None when nothing fits.
    A missing arrival floor takes the default reserve (stated in the assumptions)."""
    s = parse_slots(question)
    if len(s["speeds"]) >= 2 and RANGE_WORD_RE.search(question) and not MAX_SPEED_RE.search(question):
        return "range_gain", ""
    if s["distance_km"] is not None and MAX_SPEED_RE.search(question):
        return "max_speed", ""
    if s["distance_km"] is not None and (s["reserve_pct"] is not None or s["soc_pct"] is not None or s["speeds"]):
        return "feasibility", ""
    if MAX_SPEED_RE.search(question):
        return None, "Give the trip distance in km, for example 180 km."
    return None, ""


def matches(question: str) -> bool:
    """True when the question is a what-if about range, speed or arrival charge."""
    q = question or ""
    if not TRIGGER_RE.search(q):
        return False
    s = parse_slots(q)
    return bool(s["speeds"] or s["distance_km"] is not None or s["reserve_pct"] is not None)


# ---------- physics prior and model ---------------------------------------------------

def prior_kwh_100km(v_kmh: float, ambient_c: float = DEFAULT_AMBIENT_C, spec: dict | None = None) -> float:
    """Road-load energy at constant speed, from VEHICLE_SPEC: rolling + aero (air density and
    rolling resistance at ambient) over drivetrain efficiency, plus the auxiliary base load."""
    spec = spec or an.VEHICLE_SPEC
    v = max(float(v_kmh), 1.0) / 3.6
    g = 9.81
    crr = spec["crr"] * (1.0 + 0.006 * max(0.0, 15.0 - ambient_c))
    rho = an._air_density(ambient_c)
    f_road = spec["mass_kg"] * g * crr + 0.5 * rho * spec["cd"] * spec["area_m2"] * v * v
    traction = f_road * 1e5 / 3.6e6 / spec["eta_drive"]          # N * 100 km -> kWh/100 km
    aux = spec["aux_base_kw"] * 100.0 / max(float(v_kmh), 1.0)     # kW * 100 km / (km/h)
    return traction + aux


class SpeedModel:
    """kWh/100 km as a function of speed, with a residual-bootstrap interval."""

    def __init__(self, centres, values, weights, resid, q_lo, q_hi, n_trips, ambient_c, ambient_source,
                 amb_a=0.0, amb_b=0.0):
        self.amb_a = amb_a  # ambient correction on the residual: a + b * (T - ambient_c), HVAC proxy
        self.amb_b = amb_b
        self.centres = centres
        self.values = values
        self.weights = weights  # per-bin share of the prior (0..1)
        self.resid = resid
        self.q_lo = q_lo
        self.q_hi = q_hi
        self.n_trips = n_trips
        self.ambient_c = ambient_c
        self.ambient_source = ambient_source

    def _speed_part(self, v: float) -> float:
        if not self.centres:
            return prior_kwh_100km(v, self.ambient_c)
        c, b = self.centres, self.values
        if v <= c[0]:
            return b[0] + prior_kwh_100km(v, self.ambient_c) - prior_kwh_100km(c[0], self.ambient_c)
        if v >= c[-1]:
            return b[-1] + prior_kwh_100km(v, self.ambient_c) - prior_kwh_100km(c[-1], self.ambient_c)
        for i in range(len(c) - 1):
            if c[i] <= v <= c[i + 1]:
                f = (v - c[i]) / (c[i + 1] - c[i]) if c[i + 1] > c[i] else 0.0
                return b[i] + f * (b[i + 1] - b[i])
        return b[-1]

    def point(self, v: float, amb_c: float | None = None) -> float:
        """kWh/100 km at speed v. amb_c (optional) moves the air-density prior and the fitted ambient term."""
        base = self._speed_part(v)
        if amb_c is None:
            return base + self.amb_a
        x = amb_c - self.ambient_c
        return (base + self.amb_a + self.amb_b * x
                + prior_kwh_100km(v, amb_c) - prior_kwh_100km(v, self.ambient_c))

    def prior_weight(self, v: float) -> float:
        """Share of the estimate at speed v that comes from the physics prior (nearest bin)."""
        if not self.centres:
            return 1.0
        i = min(range(len(self.centres)), key=lambda k: abs(self.centres[k] - v))
        return self.weights[i]

    def cons(self, v: float, amb_c: float | None = None) -> tuple[float, float, float]:
        """(point, lo, hi) kWh/100 km at speed v."""
        p = self.point(v, amb_c)
        if self.q_lo is None:
            lo_d, hi_d = -FALLBACK_REL_HALF_WIDTH * p, FALLBACK_REL_HALF_WIDTH * p
        else:
            lo_d, hi_d = self.q_lo, self.q_hi
        lo = max(1.0, min(p, p + lo_d))
        hi = max(p, p + hi_d)
        return p, lo, hi


def _fit_trips(trips: list[dict]) -> list[dict]:
    rows = []
    for t in trips:
        try:
            v, e = float(t["mean_speed_kmh"]), float(t["mean_energy_kwh_100km"])
        except (TypeError, ValueError, KeyError):
            continue
        if not (FIT_SPEED_LO <= v <= FIT_SPEED_HI and CONS_MIN <= e <= CONS_MAX):
            continue
        amb = t.get("ambient_temp_c")
        rows.append({"v": v, "e": e, "amb": float(amb) if amb is not None else None})
    return rows


def fit(trips: list[dict], ambient_c: float | None = None, ambient_source: str = "default") -> SpeedModel:
    """Fit the speed model on logged trip rows (mean_speed_kmh, mean_energy_kwh_100km, ambient_temp_c)."""
    rows = _fit_trips(trips)
    logged_ambs = [r["amb"] for r in rows if r["amb"] is not None]
    if ambient_c is None:
        if logged_ambs:
            ambient_c, ambient_source = statistics.median(logged_ambs), "median of logged trips"
        else:
            ambient_c, ambient_source = DEFAULT_AMBIENT_C, "default (no logged ambient)"
    # Speed bins on the logged energy; the ambient effect (HVAC) is a linear term on the residuals.
    for r in rows:
        r["e_adj"] = r["e"]

    bins: dict[int, list[float]] = {}
    for r in rows:
        bins.setdefault(int(r["v"] // BIN_KMH), []).append(r["e_adj"])
    centres, values, weights = [], [], []
    for k in sorted(bins):
        es = bins[k]
        c = (k + 0.5) * BIN_KMH
        n = len(es)
        med = statistics.median(es)
        prior_c = prior_kwh_100km(c, ambient_c)
        w_prior = PRIOR_STRENGTH / (n + PRIOR_STRENGTH)
        centres.append(c)
        values.append((n * med + PRIOR_STRENGTH * prior_c) / (n + PRIOR_STRENGTH))
        weights.append(w_prior)

    model = SpeedModel(centres, values, weights, [], None, None, len(rows), ambient_c, ambient_source)
    # Ambient term: OLS of the speed-part residual on (T - ambient_c); trips without ambient sit at the reference.
    raw = [r["e_adj"] - model._speed_part(r["v"]) for r in rows]
    xs = [((r["amb"] if r["amb"] is not None else ambient_c) - ambient_c) for r in rows]
    n_amb = len(xs)
    if n_amb >= MIN_RESID:
        mx, my = sum(xs) / n_amb, sum(raw) / n_amb
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, raw)) / sxx if sxx > 1e-9 else 0.0
        model.amb_b = slope
        model.amb_a = my - slope * mx
    resid = [y - (model.amb_a + model.amb_b * x) for x, y in zip(xs, raw)]
    q_lo = q_hi = None
    if len(resid) >= MIN_RESID:
        rng = random.Random(SEED)
        n = len(resid)
        lo_acc = hi_acc = 0.0
        for _ in range(N_BOOT):
            s = sorted(resid[rng.randrange(n)] for _ in range(n))
            lo_acc += s[int(round(0.05 * (n - 1)))]
            hi_acc += s[int(round(0.95 * (n - 1)))]
        q_lo, q_hi = lo_acc / N_BOOT, hi_acc / N_BOOT
    model.resid = resid
    model.q_lo, model.q_hi = q_lo, q_hi
    return model


# ---------- answers -----------------------------------------------------------------

def _usable_range(model: SpeedModel, v: float, soc: float, reserve: float, pack: float) -> tuple[float, float, float]:
    """Usable range (km) at speed v as (point, low, high), from the cons interval (high cons = low range)."""
    p, lo, hi = model.cons(v)
    r = lambda c: ta.compute_trip_feasibility(soc_pct=soc, consumption_kwh_per_100km=c, distance_km=0.0,
                                              pack_kwh=pack, reserve_pct=reserve)["usable_range_km"]
    return r(p), r(hi), r(lo)


def _arrival(model: SpeedModel, v: float, dist: float, soc: float, reserve: float, pack: float) -> dict:
    p, lo, hi = model.cons(v)
    out = {}
    for name, c in (("point", p), ("low", hi), ("high", lo)):
        f = ta.compute_trip_feasibility(soc_pct=soc, consumption_kwh_per_100km=c, distance_km=dist,
                                        pack_kwh=pack, reserve_pct=reserve)
        out[name] = {"cons": round(c, 2), "arrival_soc_pct": round(max(0.0, soc - f["needed_kwh"] / pack * 100.0), 1),
                     "feasible": f["feasible"], "margin_km": f["margin_km"],
                     "short_kwh": round(max(0.0, f["charge_needed_kwh"]), 1)}
    return out


def _max_speed(model: SpeedModel, dist: float, soc: float, reserve: float, pack: float) -> dict:
    """Largest whole km/h on the grid whose arrival charge meets the reserve (point, and interval ends)."""
    def best(which: str):
        ok = [v for v in range(SPEED_LO, SPEED_HI + 1)
              if _arrival(model, v, dist, soc, reserve, pack)[which]["feasible"]]
        return max(ok) if ok else None
    return {"point": best("point"), "pessimistic": best("low"), "optimistic": best("high")}


def _basis(model: SpeedModel) -> str:
    return "residual bootstrap (in-sample, seed 42)" if model.q_lo is not None else "fixed +/-20% (fewer than 3 trips)"


def _envelope(model: SpeedModel, vehicle: T.Vehicle, args: dict, status: str, value: dict | None,
              message: str, notes: list[str], sources_list: list) -> dict:
    return {
        "tool": TOOL,
        "status": status,
        "message": message,
        "args": dict(args),
        "vehicle_id": vehicle.meta["vehicle_id"],
        "vehicle_label": vehicle.label,
        "signal_id": None, "signal_label": None, "unit": "kWh/100 km",
        "event_id": None, "event_label": None,
        "aggregation": "speed binned median with physics prior, residual bootstrap interval",
        "sql_template": None,
        "requested": None, "covered": None, "coverage": 1.0, "covered_seconds": 0,
        "count": int(model.n_trips), "count_kind": "trips",
        "value": value, "sources": vehicle.public_sources(sources_list), "notes": notes,
    }


def _assumptions(model: SpeedModel, pack: float, soc: float, reserve: float, speed_note: str,
                 speeds: list[float], soc_src: str = "question", reserve_src: str = "question") -> list[str]:
    prior_dom = max([model.prior_weight(v) for v in speeds] or [1.0]) >= 0.5
    out = [
        f"ambient used: {model.ambient_c:.0f} C ({model.ambient_source})",
        f"battery: {pack:.0f} kWh usable pack (VEHICLE_SPEC)",
        f"model: {model.n_trips} logged trips, speed bins of {BIN_KMH:.0f} km/h",
        ("prior dominated: yes, the logged data is sparse, so the physics prior carries most of the estimate"
         if prior_dom else "prior dominated: no, the logged trips carry most of the estimate"),
        f"interval: {_basis(model)}",
        {"store": f"start state of charge: {soc:.0f}% (latest logged SOC for this vehicle)",
         "default": f"start state of charge: {soc:.0f}% (default: the store has no logged SOC)",
         "question": f"start state of charge: {soc:.0f}% (from the question)"}[soc_src],
        (f"arrival floor: {reserve:.0f}% (default reserve, as trip_advisor)" if reserve_src == "default"
         else f"arrival floor: {reserve:.0f}% (from the question)"),
        "HVAC is not in VEHICLE_SPEC: the ambient heating or cooling load is only in the logged trips",
    ]
    if speed_note:
        out.append(speed_note)
    return out


def _card(rows_kv: list[tuple[str, str]]) -> list[dict]:
    return [{"k": k, "v": v} for k, v in rows_kv]


def answer(db_path: str, vehicle_key: str, question: str) -> dict[str, Any]:
    """Answer one what-if question from the logged trips. Returns spoken, card, envelope, status."""
    import time

    t0 = time.perf_counter()
    qtype, missing = classify(question)
    slots = parse_slots(question)
    reader = Reader(db_path)
    try:
        vehicle = T.Vehicle(reader, vehicle_key)
        ids = vehicle.ids(vehicle.sources)
        ph = ",".join("?" * len(ids)) or "''"
        trips = [
            {"mean_speed_kmh": r[0], "mean_energy_kwh_100km": r[1], "ambient_temp_c": r[2], "duration_s": r[3]}
            for r in reader.fetchall(
                "SELECT mean_speed_kmh, mean_energy_kwh_100km, ambient_temp_c, duration_s FROM trips "
                f"WHERE source_id IN ({ph})", tuple(ids))
        ] if ids else []
        pack = float(an.VEHICLE_SPEC["capacity_kwh"])
        model = fit(trips)
        logged_soc = _latest_logged_soc(reader, ids)
    finally:
        reader.conn.close()

    if qtype is None:
        msg = missing or ("Ask a what-if with a speed, a distance or a percentage, for example: "
                          "If I drive at 90 instead of 110, how much range do I gain?")
        env = _envelope(model, vehicle, slots, "unsupported", None, msg, [], vehicle.sources)
        env["assumptions"] = []
        return _out(msg, [], env, t0)

    if slots["soc_pct"] is not None:
        soc, soc_src = slots["soc_pct"], "question"
    elif logged_soc is not None:
        soc, soc_src = logged_soc, "store"
    else:
        soc, soc_src = DEFAULT_SOC, "default"
    soc_text = f"your current {soc:.0f}%" if soc_src == "store" else f"{soc:.0f}%"
    if slots["reserve_pct"] is not None:
        reserve, reserve_src = slots["reserve_pct"], "question"
    else:
        reserve, reserve_src = DEFAULT_RESERVE, "default"
    speed_note = ""
    notes = [f"logged trips: {model.n_trips}"]

    if qtype == "range_gain":
        new_v, base_v = slots["speeds"][0], slots["speeds"][1]
        rn = _usable_range(model, new_v, soc, reserve, pack)
        rb = _usable_range(model, base_v, soc, reserve, pack)
        gain = rn[0] - rb[0]
        g_lo = min(gain, rn[1] - rb[2])
        g_hi = max(gain, rn[2] - rb[1])
        value = {"speeds_used_kmh": [new_v, base_v], "new_speed_kmh": new_v, "base_speed_kmh": base_v,
                 "new_usable_range_km": round(rn[0], 1), "base_usable_range_km": round(rb[0], 1),
                 "range_gain_km": round(gain, 1), "range_gain_low_km": round(g_lo, 1),
                 "range_gain_high_km": round(g_hi, 1), "soc_pct": soc, "reserve_pct": reserve,
                 "pack_kwh": round(pack, 1), "n_trips": model.n_trips,
                 "cons_new": [round(x, 2) for x in model.cons(new_v)],
                 "cons_base": [round(x, 2) for x in model.cons(base_v)]}
        spoken = (f"Estimated range gain at this model: {gain:+.0f} km (interval {g_lo:+.0f} to {g_hi:+.0f} km) "
                  f"driving at {new_v:.0f} km/h instead of {base_v:.0f} km/h. Usable range from {soc_text} to the "
                  f"{reserve:.0f}% reserve is about {rn[0]:.0f} km against {rb[0]:.0f} km, based on your logged driving.")
        card = _card([("Gain", f"{gain:+.0f} km (interval {g_lo:+.0f} to {g_hi:+.0f})"),
                      ("Usable range", f"{rn[0]:.0f} km at {new_v:.0f} km/h, {rb[0]:.0f} km at {base_v:.0f} km/h"),
                      ("Basis", f"{model.n_trips} logged trips; estimated, at this model")])
        status = "ok"
    elif qtype == "feasibility":
        dist = slots["distance_km"]
        if slots["speeds"]:
            speed = slots["speeds"][0]
        else:
            speed = _logged_median_speed(trips)
            speed_note = f"speed assumed: {speed:.0f} km/h (distance-weighted mean of logged trips)" if speed else ""
            speed = speed or 90.0
        arr = _arrival(model, speed, dist, soc, reserve, pack)
        ur = _usable_range(model, speed, soc, reserve, pack)  # (point, at high cons, at low cons)
        short_km = max(0.0, -arr["point"]["margin_km"])
        value = {"speeds_used_kmh": [speed], "distance_km": dist, "speed_kmh": speed, "soc_pct": soc,
                 "reserve_pct": reserve, "pack_kwh": round(pack, 1),
                 "arrival_soc_pct": arr["point"]["arrival_soc_pct"], "short_kwh": arr["point"]["short_kwh"],
                 "short_km": round(short_km, 1),
                 "max_distance_km": round(ur[0], 1), "max_distance_low_km": round(ur[1], 1),
                 "max_distance_high_km": round(ur[2], 1),
                 "arrival_low_pct": arr["low"]["arrival_soc_pct"], "arrival_high_pct": arr["high"]["arrival_soc_pct"],
                 "n_trips": model.n_trips, "cons": arr["point"]["cons"]}
        a_pt, a_lo, a_hi = value["arrival_soc_pct"], value["arrival_low_pct"], value["arrival_high_pct"]
        basis = f"for {dist:.0f} km at {speed:.0f} km/h from {soc_text} to the {reserve:.0f}% floor"
        if arr["point"]["feasible"] and arr["low"]["feasible"]:
            spoken = (f"Yes at this model: arrival about {a_pt:.0f}% (interval {a_lo:.0f}% to {a_hi:.0f}%), "
                      f"above your {reserve:.0f}% floor {basis}, based on your logged driving.")
        elif arr["point"]["feasible"]:
            spoken = (f"Borderline at this model: arrival about {a_pt:.0f}% (interval {a_lo:.0f}% to {a_hi:.0f}%); "
                      f"the low end is below your {reserve:.0f}% floor {basis}, based on your logged driving.")
        else:
            spoken = (f"No at this model: you would run short by about {short_km:.0f} km {basis}. "
                      f"The most this model supports at {speed:.0f} km/h is about {ur[0]:.0f} km "
                      f"(interval {ur[1]:.0f} to {ur[2]:.0f} km), based on your logged driving.")
        card = _card([("Verdict", "Yes" if arr["point"]["feasible"] else "No, short by about " + f"{short_km:.0f} km"),
                      ("Arrival", f"{a_pt:.0f}% (interval {a_lo:.0f}% to {a_hi:.0f}%)" if a_pt >= 0 else "pack empties before the end"),
                      ("Max distance", f"{ur[0]:.0f} km (interval {ur[1]:.0f} to {ur[2]:.0f} km)"),
                      ("Basis", f"{dist:.0f} km at {speed:.0f} km/h; {model.n_trips} logged trips; estimated")])
        status = "ok"
    else:  # max_speed
        dist = slots["distance_km"]
        ms = _max_speed(model, dist, soc, reserve, pack)
        value = {"speeds_used_kmh": [float(SPEED_LO), float(SPEED_HI)], "distance_km": dist, "soc_pct": soc,
                 "reserve_pct": reserve, "pack_kwh": round(pack, 1),
                 "max_speed_kmh": ms["point"], "max_speed_pessimistic_kmh": ms["pessimistic"],
                 "max_speed_optimistic_kmh": ms["optimistic"], "speed_grid_min_kmh": SPEED_LO,
                 "speed_grid_max_kmh": SPEED_HI, "n_trips": model.n_trips}
        if ms["point"] is None:
            spoken = (f"No speed from {SPEED_LO} to {SPEED_HI} km/h keeps {reserve:.0f}% at the end of "
                      f"{dist:.0f} km from {soc_text} at this model, based on your logged driving.")
            card = _card([("Max speed", "none on the grid"), ("Basis", f"{model.n_trips} logged trips; estimated")])
        elif ms["point"] == SPEED_HI:
            spoken = (f"At this model, at least {SPEED_HI:.0f} km/h (the highest speed checked) keeps "
                      f"{reserve:.0f}% at the end of {dist:.0f} km from {soc_text}, based on your logged driving.")
            card = _card([("Max speed", f"at least {SPEED_HI:.0f} km/h (the highest speed checked)"),
                          ("Basis", f"{dist:.0f} km, {reserve:.0f}% floor; {model.n_trips} logged trips; estimated")])
        else:
            spoken = (f"Estimated maximum speed at this model: about {ms['point']:.0f} km/h "
                      f"(interval {ms['pessimistic'] if ms['pessimistic'] is not None else 0:.0f} to "
                      f"{ms['optimistic'] if ms['optimistic'] is not None else 0:.0f} km/h) to arrive with "
                      f"{reserve:.0f}% left over {dist:.0f} km from {soc_text}, based on your logged driving.")
            card = _card([("Max speed", f"{ms['point']:.0f} km/h (interval {ms['pessimistic'] or 0:.0f} to {ms['optimistic'] or 0:.0f})"),
                          ("Basis", f"{dist:.0f} km, {reserve:.0f}% floor; {model.n_trips} logged trips; estimated")])
        status = "ok"

    if qtype == "max_speed" and value_grid_top(value):
        notes.append(f"search grid top {SPEED_HI} km/h reached")
    env = _envelope(model, vehicle, {"question_type": qtype, **{k: v for k, v in slots.items() if v is not None}},
                    status, value, "", notes + [], vehicle.sources)
    used = [float(x) for x in (value or {}).get("speeds_used_kmh", [])] or [float(v) for v in slots["speeds"]]
    env["assumptions"] = _assumptions(model, pack, soc, reserve, speed_note, used, soc_src, reserve_src)
    return _out(spoken, card, env, t0)


def value_grid_top(value: dict | None) -> bool:
    return bool(value) and value.get("max_speed_kmh") == SPEED_HI


def _latest_logged_soc(reader: Reader, ids) -> float | None:
    """Latest logged state of charge (%) for the vehicle's sources, or None when the store has none."""
    if not ids:
        return None
    ph = ",".join("?" * len(ids))
    row = reader.fetchall(
        "SELECT m.soc_pct FROM samples m JOIN sources s ON s.id = m.source_id "
        f"WHERE s.id IN ({ph}) AND m.soc_pct IS NOT NULL ORDER BY m.ts DESC LIMIT 1", tuple(ids))
    if not row or row[0][0] is None:
        return None
    return max(0.0, min(100.0, float(row[0][0])))


def _logged_median_speed(trips: list[dict]) -> float | None:
    """Distance-weighted mean speed of the logged trips (distance = speed x duration), so long
    trips are not represented only by the urban trips that dominate the trip count."""
    num = den = 0.0
    for t in trips:
        v, dur = t.get("mean_speed_kmh"), t.get("duration_s")
        if v is None or dur is None or not (FIT_SPEED_LO <= float(v) <= FIT_SPEED_HI):
            continue
        d = float(v) * float(dur)
        num += float(v) * d
        den += d
    return round(num / den, 1) if den > 0 else None


def _out(spoken: str, card: list[dict], env: dict, t0: float) -> dict[str, Any]:
    import time

    return {"spoken": spoken, "card": card, "status": env["status"], "envelope": env,
            "query_ms": round((time.perf_counter() - t0) * 1000, 2)}
