"""Capability registry: which metrics the store can answer, per vehicle, read from the store itself.

Built at load time from the store's schema, not from a hand-kept list:
  - telemetry columns: ``PRAGMA table_info(samples)``. A signal counts only when its id is a column.
  - signal metadata: the ``signals`` table (unit, label, VSS path).
  - availability per vehicle: ``signal_availability`` joined to ``sources``, mapped to the vehicle
    keys of ``catalogue.VEHICLES``. A metric is available for a vehicle when any of its sources
    records it.
  - aliases: the signal's label plus the curated phrases in ``catalogue.Signal.phrases``.
  - quantity and component words of each metric, read from its label with the generic lexicons below.

Decision (``Registry.resolve``): the lexicon only spots that a metric was asked for, as optional
component words plus a quantity word ("battery voltage" = component battery, quantity voltage).
A spotted metric is "supported" when a registry entry matches it (an alias, or a quantity whose
components include the named ones) and that entry is available for the vehicle. A matched entry the
vehicle does not record is "unavailable" (the tools answer signal_unavailable). A spotted metric no
entry matches is "unsupported": the answer abstains and lists the vehicle's available metrics.
Nothing is ever substituted: "cabin temperature" never resolves to battery temperature, and a bare
"power" never resolves to compressor power.
"""
from __future__ import annotations

import os
import re
import sqlite3
import threading
from dataclasses import dataclass, field

from . import catalogue as cat

# Quantity words (surface -> canonical quantity). Generic physical quantities, not signal names.
QUANTITY_WORDS = {
    "voltage": "voltage", "volts": "voltage", "volt": "voltage",
    "current": "current", "amperage": "current", "amps": "current",
    "pressure": "pressure",
    "temperature": "temperature", "temp": "temperature",
    "speed": "speed", "velocity": "speed",
    "torque": "torque",
    "power": "power",
    "energy": "energy", "kwh": "energy",
    "consumption": "consumption", "efficiency": "efficiency",
    "range": "range",
    "state of charge": "state of charge", "soc": "state of charge",
    "humidity": "humidity",
    "rpm": "rpm", "revolutions": "rpm",
    "odometer": "odometer", "distance": "distance",
    "flow": "flow",
}

# Component words (surface -> canonical component). Synonyms map to one component.
COMPONENT_WORDS = {
    "battery": "battery", "pack": "battery", "traction": "battery",
    "cell": "cell", "motor": "motor", "cabin": "cabin",
    "tyre": "tyre", "tire": "tyre", "brake": "brake", "coolant": "coolant",
    "compressor": "compressor", "ambient": "ambient", "engine": "engine", "12v": "12v",
}
# A quantity that by definition belongs to one component ("state of charge" is the battery's).
IMPLIED_COMPONENT = {"state of charge": "battery", "soc": "battery"}
# Qualifiers that name the vehicle, not a component: they never block a match.
QUALIFIER_WORDS = frozenset({"vehicle", "car"})

_QTY_ALT = "|".join(re.escape(q) for q in sorted(QUANTITY_WORDS, key=len, reverse=True))
_COMP_ALT = "|".join(re.escape(c) for c in sorted(set(COMPONENT_WORDS) | QUALIFIER_WORDS, key=len, reverse=True))
MENTION_RE = re.compile(rf"\b((?:(?:{_COMP_ALT})\s+){{0,2}})({_QTY_ALT})\b", re.IGNORECASE)


@dataclass(frozen=True)
class Metric:
    canonical: str                 # signal id, also the samples column name
    column: str
    unit: str
    label: str
    vss_path: str
    aliases: frozenset             # lower-case phrases that name this metric outright
    quantities: frozenset          # canonical quantities read from the label
    components: frozenset          # canonical components read from the label
    available_for: frozenset = field(default_factory=frozenset)  # vehicle keys


@dataclass(frozen=True)
class Mention:
    text: str                      # the phrase as the driver wrote it (lower case, single spaces)
    components: frozenset          # canonical components named (qualifiers removed)
    quantity: str | None           # canonical quantity, or None for an alias mention


@dataclass(frozen=True)
class Resolution:
    kind: str                      # "none" | "supported" | "unavailable" | "unsupported" | "ambiguous"
    phrase: str = ""               # the metric phrase that decided the outcome
    metric: Metric | None = None   # set when supported
    available: tuple = ()          # labels of the metrics this vehicle records
    candidates: tuple = ()         # labels, for an ambiguous question
    mentions: tuple = ()


def _words(text: str) -> str:
    return " ".join(text.lower().split())


def _label_structure(texts) -> tuple[frozenset, frozenset]:
    """Quantities and components named by a metric's label and aliases (generic lexicons only)."""
    quantities, components = set(), set()
    for text in texts:
        low = _words(text)
        for q in QUANTITY_WORDS:
            if re.search(rf"\b{re.escape(q)}\b", low):
                quantities.add(QUANTITY_WORDS[q])
        for w in COMPONENT_WORDS:
            if re.search(rf"\b{w}\b", low):
                components.add(COMPONENT_WORDS[w])
        for q, comp in IMPLIED_COMPONENT.items():
            if re.search(rf"\b{re.escape(q)}\b", low):
                components.add(comp)
    return frozenset(quantities), frozenset(components)


class Registry:
    def __init__(self, metrics: list[Metric]):
        self._metrics = {m.canonical: m for m in metrics}
        self._alias_index: dict[str, Metric] = {}
        for m in metrics:
            for a in m.aliases:
                self._alias_index.setdefault(a, m)
        self._alias_re = None
        if self._alias_index:
            alt = "|".join(re.escape(a) for a in sorted(self._alias_index, key=len, reverse=True))
            self._alias_re = re.compile(rf"\b({alt})\b", re.IGNORECASE)

    # --- introspection -------------------------------------------------------------------
    def metrics(self) -> list[Metric]:
        return list(self._metrics.values())

    def get(self, canonical: str) -> Metric | None:
        return self._metrics.get(canonical)

    def available(self, vehicle: str) -> list[Metric]:
        return [m for m in self._metrics.values() if vehicle in m.available_for]

    def available_labels(self, vehicle: str) -> list[str]:
        return [m.label for m in self.available(vehicle)]

    # --- question side -------------------------------------------------------------------
    def mentions(self, question: str) -> list[Mention]:
        """Every metric phrase the question spots. The lexicon finds them; it does not resolve them.

        Candidates are structural matches (component words + quantity word) and alias phrases. The
        longest candidate wins where they overlap, so "motor speed" is one mention with its component
        and "energy consumption" is one mention, not two.
        """
        text = _words(question or "")
        cands: list[tuple[int, int, Mention]] = []
        for m in MENTION_RE.finditer(text):
            quantity = QUANTITY_WORDS[m.group(2).lower()]
            comps = {COMPONENT_WORDS[w] for w in m.group(1).split() if w in COMPONENT_WORDS}
            if m.group(2).lower() in IMPLIED_COMPONENT:
                comps.add(IMPLIED_COMPONENT[m.group(2).lower()])
            cands.append((m.start(), m.end(), Mention(_words(m.group(0)), frozenset(comps), quantity)))
        if self._alias_re is not None:
            for m in self._alias_re.finditer(text):
                cands.append((m.start(), m.end(), Mention(m.group(1).lower(), frozenset(), None)))
        taken: list[tuple[int, int]] = []
        out: list[tuple[int, Mention]] = []
        for a, b, mention in sorted(cands, key=lambda c: (-(c[1] - c[0]), c[0])):
            if any(a < tb and ta < b for ta, tb in taken):
                continue
            taken.append((a, b))
            out.append((a, mention))
        return [mention for _, mention in sorted(out, key=lambda x: x[0])]

    def _match(self, mention: Mention, vehicle: str) -> tuple[Metric | None, list[Metric]]:
        if mention.quantity is None:
            m = self._alias_index.get(mention.text)
            return m, ([m] if m else [])
        if mention.components:
            hits = [m for m in self._metrics.values()
                    if mention.quantity in m.quantities and mention.components <= m.components]
        else:
            # A bare quantity names only metrics that carry no component ("speed", "range", "energy").
            hits = [m for m in self._metrics.values()
                    if mention.quantity in m.quantities and not m.components]
        if len(hits) == 1:
            return hits[0], hits
        if len(hits) > 1:
            exact = [m for m in hits if m.components == mention.components]
            if len(exact) == 1:
                return exact[0], hits
        return None, hits

    def resolve(self, question: str, vehicle: str) -> Resolution:
        mentions = self.mentions(question)
        if not mentions:
            return Resolution("none")
        avail = tuple(self.available_labels(vehicle))
        first_ok = None
        for mention in mentions:
            metric, hits = self._match(mention, vehicle)
            phrase = mention.text
            if metric is None:
                if len(hits) > 1:
                    return Resolution("ambiguous", phrase, None, avail,
                                      tuple(h.label for h in hits), tuple(mentions))
                return Resolution("unsupported", phrase, None, avail, (), tuple(mentions))
            if vehicle not in metric.available_for:
                return Resolution("unavailable", phrase, metric, avail, (), tuple(mentions))
            if first_ok is None:
                first_ok = Resolution("supported", phrase, metric, avail, (), tuple(mentions))
        return first_ok


# --- building the registry from the store -----------------------------------------------

def _vehicle_key_by_id() -> dict[str, str]:
    return {v["vehicle_id"]: k for k, v in cat.VEHICLES.items()}


def load_registry(db_path: str) -> Registry:
    """Introspect the store (read-only) and build the registry."""
    uri = f"file:{os.path.abspath(db_path)}?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    try:
        columns = {row[1] for row in con.execute("PRAGMA table_info(samples)")}
        signal_rows = con.execute("SELECT signal_id, vss_path, unit, label FROM signals").fetchall()
        avail_rows = con.execute(
            "SELECT a.signal_id, s.vehicle_id, a.available FROM signal_availability a "
            "JOIN sources s ON s.id = a.source_id").fetchall()
    finally:
        con.close()
    key_by_id = _vehicle_key_by_id()
    avail: dict[str, set] = {}
    for signal_id, vehicle_id, ok in avail_rows:
        if ok and vehicle_id in key_by_id:
            avail.setdefault(signal_id, set()).add(key_by_id[vehicle_id])
    metrics = []
    for signal_id, vss_path, unit, label in signal_rows:
        if signal_id not in columns:
            continue  # not a telemetry column: the store cannot answer it
        catalogue_sig = cat.SIGNAL_BY_ID.get(signal_id)
        phrases = set(catalogue_sig.phrases) if catalogue_sig else set()
        aliases = {_words(label)} | {_words(p) for p in phrases}
        quantities, components = _label_structure([label, *sorted(aliases)])
        metrics.append(Metric(
            canonical=signal_id, column=signal_id, unit=unit, label=label, vss_path=vss_path,
            aliases=frozenset(aliases), quantities=quantities, components=components,
            available_for=frozenset(avail.get(signal_id, set()))))
    return Registry(metrics)


_CACHE: dict[tuple, Registry] = {}
_LOCK = threading.Lock()


def get_registry(db_path: str) -> Registry:
    """Registry for a store, built once per store file (rebuilt when the file changes)."""
    path = os.path.abspath(db_path)
    key = (path, os.path.getmtime(path), os.path.getsize(path))
    with _LOCK:
        reg = _CACHE.get(key)
        if reg is None:
            _CACHE.clear()
            reg = load_registry(path)
            _CACHE[key] = reg
        return reg


# Service-record kinds (DTCs, SOME/IP availability, QNX log errors) per vehicle. The service tools
# answer signal_unavailable for a kind the vehicle does not record; this reads that from the store.
SERVICE_RECORD_KINDS = {
    "dtc": ("DTC_CONFIRMED", "DTC_REPORTED"),
    "someip": ("SOMEIP_SERVICE_DOWN", "SOMEIP_SERVICE_UP"),
    "qnx": ("QNX_ERROR", "QNX_WARNING"),
}


def service_record_kinds(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """{vehicle key: [kinds among dtc, someip, qnx that at least one of its sources records]}."""
    out: dict[str, list[str]] = {}
    for key, meta in cat.VEHICLES.items():
        sources = tuple(meta["sources"])
        kinds = []
        for kind, types in SERVICE_RECORD_KINDS.items():
            if not sources:
                break
            q = ("SELECT 1 FROM event_availability WHERE event_id IN (%s) AND source_id IN (%s) "
                 "AND available = 1 LIMIT 1") % (",".join("?" * len(types)), ",".join("?" * len(sources)))
            if conn.execute(q, (*types, *sources)).fetchone() is not None:
                kinds.append(kind)
        out[key] = kinds
    return out

