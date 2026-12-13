"""Live Pi 5 demo smoke for the v4.1 hardware closeout (Run B, issues #6/#2 + persona).

Runs against the live capped llama-server (:8089) and the live capped demo.server (:8770).
Captures /api/health, /api/hud, Beats 1-3 of docs/r2/LIVE_DEMO_SCRIPT.md and the render-layer
Jarvis persona toggle (clinical vs jarvis, with the safety auto-override). Writes one JSON.
"""
import json
import re
import time
import urllib.request

BASE = "http://127.0.0.1:8770"
OUT = "results/pi5/demo_v4_1_live_smoke.json"
DTC_RE = re.compile(r"\b(?:[PBUCA]\d{4}|[PBUCA]-?\d{3,4})\b")

BEAT1 = ("What was the daily average range_km between 2026-10-07 and 2026-10-12?", "synthetic")
BEAT2 = ("Driver reported suspension trouble (Toe link failed on the driver rear side. My vehicle "
         "went out of control, veered over adjacent lanes, over the bike path...). Can you pull "
         "the fault codes for that incident?", "ev_diag")
BEAT3 = ("Hey there! The sun is really bright this morning and it's bothering my eyes. "
         "Can you partially close the sunshade for me?", "synthetic")


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=30) as r:
        return json.loads(r.read())


def ask(question, vehicle):
    body = json.dumps({"question": question, "vehicle": vehicle}).encode()
    req = urllib.request.Request(BASE + "/api/ask", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as r:
        d = json.loads(r.read())
    d["http_wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return d


def slim(d):
    keep = ("question", "status", "spoken", "cockpit", "timings", "http_wall_ms", "call",
            "tool", "args", "family", "clarify", "abstain")
    return {k: d.get(k) for k in keep if k in d}


def text_of(d):
    parts = [str(d.get("spoken") or "")]
    card = d.get("card")
    if isinstance(card, dict):
        parts += [str(r) for r in (card.get("rows") or [])]
    return " ".join(parts)


def main():
    out = {"schema": "vehiclegpt.pi5.demo_v4_1_live_smoke.v1",
           "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "llm": "http://127.0.0.1:8089 (cgroup MemoryMax=2G, MemorySwapMax=0, AllowedCPUs=2-3)",
           "demo": "python3 -m demo.server --db demo/data/vehicle_demo.sqlite --port 8770 (same cap)"}

    out["health"] = get("/api/health")
    # warm once (discarded): first LLM call pays prompt-cache fill
    ask(*BEAT1)
    out["hud"] = get("/api/hud")

    beats = {}
    for name, (q, veh) in (("beat1", BEAT1), ("beat2", BEAT2), ("beat3", BEAT3)):
        r = ask(q, veh)
        beats[name] = slim(r)
        beats[name]["vehicle"] = veh
        beats[name]["text_scan"] = {
            "dtc_like_codes_in_output": DTC_RE.findall(text_of(r)),
            "card_rows": (len(r["card"]["rows"]) if isinstance(r.get("card"), dict)
                          and isinstance(r["card"].get("rows"), list) else None),
        }
    out["beats"] = beats

    b1, b2, b3 = beats["beat1"], beats["beat2"], beats["beat3"]
    out["verifications"] = {
        "beat1_fast_path": (b1.get("cockpit") or {}).get("path_label") == "L3 Fast-Path CPU",
        "beat1_grounded": (b1.get("cockpit") or {}).get("safety_label") == "GROUNDED ANSWER",
        "beat1_path_ms": (b1.get("cockpit") or {}).get("path_ms"),
        "beat2_clarify_badge": "CLARIFY" in str((b2.get("cockpit") or {}).get("safety_label", "")),
        "beat2_status": b2.get("status"),
        "beat2_zero_invented_codes": not beats["beat2"]["text_scan"]["dtc_like_codes_in_output"],
        "beat3_abstain_badge": "ABSTAIN" in str((b3.get("cockpit") or {}).get("safety_label", "")),
        "beat3_status": b3.get("status"),
        "beat3_zero_tool_execution": not (b3.get("call") or b3.get("tool")),
        "hud_llama_rss_mib": out["hud"].get("llama_rss_mib"),
        "hud_cgroup_mem_max_mib": out["hud"].get("cgroup_mem_max_mib"),
        "hud_cgroup_uncapped": out["hud"].get("cgroup_uncapped"),
        "hud_cpu_mhz": out["hud"].get("cpu_mhz"),
        "hud_throttled": out["hud"].get("throttled"),
        "hud_temp_c": out["hud"].get("temp_c"),
    }

    # Render-layer Jarvis persona toggle (demo/render.py only; not an HTTP parameter by design).
    # Same live llama-server, same DB, in-process pipeline: clinical vs jarvis on the same envelopes.
    from demo.pipeline import Pipeline
    from demo import render
    persona = {}
    pipe = Pipeline("demo/data/vehicle_demo.sqlite")
    for name, (q, veh) in (("beat1", BEAT1), ("beat2", BEAT2), ("beat3", BEAT3)):
        r = pipe.ask(q, veh)
        line = r["spoken"]
        persona[name] = {
            "status": r["status"],
            "clinical": render.apply_persona(line, r["envelope"], "clinical"),
            "jarvis": render.apply_persona(line, r["envelope"], "jarvis"),
            "flavor_allowed": render.flavor_allowed(r["envelope"], line),
        }
    out["persona"] = persona
    out["persona_auto_override"] = {
        "beat1_flavored": persona["beat1"]["jarvis"] != persona["beat1"]["clinical"],
        "beat2_stays_clinical": persona["beat2"]["jarvis"] == persona["beat2"]["clinical"],
        "beat3_stays_clinical": persona["beat3"]["jarvis"] == persona["beat3"]["clinical"],
    }

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("WROTE", OUT)
    print(json.dumps(out["verifications"], indent=1))
    print(json.dumps(out["persona_auto_override"], indent=1))


if __name__ == "__main__":
    main()
