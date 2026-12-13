"""VehicleGPT demo: data -> SQLite -> question -> small model -> typed answer -> local UI.

The query families and the synthetic generator are reused from ``bench/`` so that the demo's
answers can be checked against the benchmark's gold results. Nothing in ``bench/`` is modified.
"""
import os
import sys

_BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bench")
if _BENCH not in sys.path:
    sys.path.insert(0, _BENCH)
