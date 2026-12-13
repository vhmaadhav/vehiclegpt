#!/usr/bin/env python3
"""Local web UI for the 100-row blind review gate.

Serves one page on 127.0.0.1 that shows each row of the blind review CSV and
lets you set valid_intent / high_severity_false_label / reviewer_notes. Every
change is written straight back to the CSV. "Score gate" runs the same command
as:

    python3 -m train.v4_custodian_audit score-blind \
        --filled-csv results/v4_prod/blind_review_100.csv \
        --out results/v4_prod/blind_review_gate.json

Run from anywhere:
    python3 tools/blind_review_ui.py            # then open http://127.0.0.1:8765
Options: --csv PATH, --port N

Stdlib only. Binds to localhost. The CSV only carries the blind fields, so the
UI never shows the sealed key file.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "results" / "v4_prod" / "blind_review_100.csv"
EDITABLE = {"valid_intent", "high_severity_false_label", "reviewer_notes"}
BOOL_FIELDS = {"valid_intent", "high_severity_false_label"}
BOOL_VALUES = {"", "true", "false"}
LOCK = threading.Lock()


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.backup = path.with_name(path.name + ".orig")

    def read(self) -> tuple[list[str], list[dict[str, str]]]:
        with self.path.open(newline="", encoding="utf-8") as fh:
            rd = csv.DictReader(fh)
            return list(rd.fieldnames or []), list(rd)

    def write(self, fields: list[str], rows: list[dict[str, str]]) -> None:
        if not self.backup.exists():
            shutil.copy2(self.path, self.backup)  # one-time safety copy of the untouched sheet
        tmp = self.path.with_name(self.path.name + ".tmp")
        with tmp.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        os.replace(tmp, self.path)


class Handler(BaseHTTPRequestHandler):
    store: Store
    csv_path: Path

    def log_message(self, fmt, *args):  # keep the terminal quiet
        pass

    def _send(self, code: int, body: bytes | str, ctype: str) -> None:
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj, ensure_ascii=False), "application/json; charset=utf-8")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/api/rows":
            with LOCK:
                fields, rows = self.store.read()
            self._json(200, {"fields": fields, "rows": rows})
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            self._json(400, {"error": "bad json"})
            return
        if self.path == "/api/save":
            self._save(body)
        elif self.path == "/api/score":
            self._score()
        else:
            self._send(404, "not found", "text/plain; charset=utf-8")

    def _save(self, body: dict) -> None:
        rid = body.get("review_id")
        updates = body.get("updates") or {}
        if not isinstance(updates, dict) or any(k not in EDITABLE for k in updates):
            self._json(400, {"error": "field not editable"})
            return
        for k, v in updates.items():
            if k in BOOL_FIELDS and str(v if v is not None else "") not in BOOL_VALUES:
                self._json(400, {"error": f"{k} must be true, false or blank"})
                return
        with LOCK:
            fields, rows = self.store.read()
            hits = [r for r in rows if r.get("review_id") == rid]
            if len(hits) != 1:
                self._json(404, {"error": f"review_id {rid!r} not found exactly once"})
                return
            for k, v in updates.items():
                hits[0][k] = "" if v is None else str(v)
            self.store.write(fields, rows)
        self._json(200, {"ok": True})

    def _score(self) -> None:
        out = self.csv_path.parent / "blind_review_gate.json"
        out.unlink(missing_ok=True)
        cmd = [
            sys.executable, "-m", "train.v4_custodian_audit", "score-blind",
            "--filled-csv", str(self.csv_path), "--out", str(out),
        ]
        with LOCK:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
        result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else None
        self._json(200, {"exit": p.returncode, "result": result, "stderr": p.stderr[-2000:]})


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blind review: 100 rows</title>
<style>
:root{--bg:#0f1115;--panel:#181b22;--line:#2a2f3a;--text:#e8eaf0;--muted:#8b93a7;--ok:#2fbf71;--bad:#e5534b;--warn:#e0a526;--acc:#6ea8fe}
*{box-sizing:border-box}
body{margin:0;font:15px/1.5 system-ui,-apple-system,sans-serif;background:var(--bg);color:var(--text)}
header{position:sticky;top:0;z-index:1;background:var(--panel);border-bottom:1px solid var(--line);padding:12px 20px;display:flex;gap:18px;align-items:center;flex-wrap:wrap}
h1{font-size:16px;margin:0 8px 0 0}
.stat{color:var(--muted);font-size:14px}.stat b{color:var(--text)}
.bar{flex:1;min-width:140px;height:8px;background:var(--line);border-radius:4px;overflow:hidden}
.bar>div{height:100%;width:0;background:var(--acc);transition:width .2s}
select,button,textarea{font:inherit}
button{background:#232836;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px 14px;cursor:pointer}
button:hover:not(:disabled){border-color:var(--acc)}
button:disabled{opacity:.4;cursor:default}
button.on-ok{background:var(--ok);border-color:var(--ok);color:#06210f;font-weight:600}
button.on-bad{background:var(--bad);border-color:var(--bad);color:#2a0606;font-weight:600}
button.on-hs{background:var(--warn);border-color:var(--warn);color:#2a1d00;font-weight:600}
select{background:#232836;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 10px}
main{max-width:980px;margin:0 auto;padding:24px 20px 80px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:22px}
.meta{display:flex;justify-content:space-between;color:var(--muted);font-size:13px}
.q{font-size:19px;margin:12px 0 20px;white-space:pre-wrap;line-height:1.45}
dl{display:grid;grid-template-columns:210px 1fr;gap:6px 14px;margin:0 0 4px;font-size:14px}
dt{color:var(--muted)}
dd{margin:0;font-family:ui-monospace,Menlo,monospace;word-break:break-word;white-space:pre-wrap}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:20px 0 12px}
#saved{color:var(--muted);font-size:13px;margin-left:auto}
textarea{width:100%;min-height:64px;background:#0f1115;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px 10px;resize:vertical}
.nav{display:flex;justify-content:space-between;align-items:center;margin-top:16px;gap:12px}
.hint{color:var(--muted);font-size:13px;text-align:center}
#result{display:none;margin-top:22px;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px}
#result .verdict{font-size:18px;font-weight:600;margin-bottom:10px}
#result pre{margin:0;white-space:pre-wrap;font:13px/1.45 ui-monospace,Menlo,monospace;color:var(--muted)}
.pass{color:var(--ok)}.fail{color:var(--bad)}
</style></head>
<body>
<header>
  <h1>Blind review · 100 rows</h1>
  <span class="stat">Labelled <b id="s-lab">0</b>/<b id="s-tot">0</b></span>
  <span class="stat">Valid <b id="s-valid">0</b></span>
  <span class="stat">Invalid <b id="s-inv">0</b></span>
  <span class="stat">High-sev <b id="s-hs">0</b></span>
  <div class="bar"><div id="s-bar"></div></div>
  <select id="filter">
    <option value="all">All rows</option>
    <option value="todo">Unlabelled only</option>
    <option value="invalid">Invalid only</option>
    <option value="highsev">High-severity only</option>
  </select>
  <button id="score">Score gate</button>
</header>
<main>
  <div class="card" id="card"></div>
  <div class="nav">
    <button id="prev">&larr; Prev</button>
    <span class="hint">Keys: V valid · I invalid · H high-severity · &larr;/&rarr; move · N next unlabelled · S score</span>
    <button id="next">Next &rarr;</button>
  </div>
  <div id="result"></div>
</main>
<script>
const LABEL_FIELDS = ["expected_action","gold_tool","gold_args","expected_abstain_reason","expected_clarify_slot"];
let ROWS = [], pos = 0, filt = "all";
const $ = id => document.getElementById(id);

function vis() {
  return ROWS.filter(r => {
    if (filt === "todo") return r.valid_intent === "";
    if (filt === "invalid") return r.valid_intent === "false";
    if (filt === "highsev") return r.high_severity_false_label === "true";
    return true;
  });
}
function el(tag, props, text) {
  const e = document.createElement(tag);
  if (props) Object.assign(e, props);
  if (text !== undefined) e.textContent = text;
  return e;
}

function renderStats() {
  const n = ROWS.length, lab = ROWS.filter(r => r.valid_intent !== "").length;
  $("s-lab").textContent = lab;
  $("s-tot").textContent = n;
  $("s-valid").textContent = ROWS.filter(r => r.valid_intent === "true").length;
  $("s-inv").textContent = ROWS.filter(r => r.valid_intent === "false").length;
  $("s-hs").textContent = ROWS.filter(r => r.high_severity_false_label === "true").length;
  $("s-bar").style.width = (n ? 100 * lab / n : 0) + "%";
}

function render() {
  renderStats();
  const list = vis(), card = $("card");
  card.replaceChildren();
  if (!list.length) {
    card.append(el("p", null, "No rows match this filter."));
    $("prev").disabled = $("next").disabled = true;
    return;
  }
  pos = Math.max(0, Math.min(pos, list.length - 1));
  $("prev").disabled = pos <= 0;
  $("next").disabled = pos >= list.length - 1;
  const r = list[pos];

  const meta = el("div", {className: "meta"});
  meta.append(el("span", null, `${r.review_id} · ${pos + 1} of ${list.length} shown`));
  meta.append(el("span", null, r.valid_intent === "" ? "unlabelled" : "labelled"));
  card.append(meta, el("div", {className: "q"}, r.question));

  const dl = el("dl");
  for (const k of LABEL_FIELDS) dl.append(el("dt", null, k), el("dd", null, r[k] || "—"));
  card.append(dl);

  const row = el("div", {className: "row"});
  const bv = el("button", {className: r.valid_intent === "true" ? "on-ok" : ""}, "Valid (V)");
  bv.onclick = () => setField(r, "valid_intent", "true", true);
  const bi = el("button", {className: r.valid_intent === "false" ? "on-bad" : ""}, "Invalid (I)");
  bi.onclick = () => setField(r, "valid_intent", "false", true);
  const hs = r.high_severity_false_label === "true";
  const bh = el("button", {className: hs ? "on-hs" : ""}, hs ? "High-severity false label: YES (H)" : "High-severity false label: no (H)");
  bh.onclick = () => setField(r, "high_severity_false_label", hs ? "false" : "true", false);
  row.append(bv, bi, bh, el("span", {id: "saved"}, ""));
  card.append(row);

  const ta = el("textarea", {placeholder: "Reviewer notes (optional)"});
  ta.value = r.reviewer_notes || "";
  ta.onblur = () => { if (ta.value !== (r.reviewer_notes || "")) setField(r, "reviewer_notes", ta.value, false); };
  card.append(ta);
}

async function setField(r, field, value, advance) {
  r[field] = value;
  const status = () => $("saved");
  if (advance && filt === "all") pos++;
  render();
  if (status()) status().textContent = "saving…";
  try {
    const res = await fetch("/api/save", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({review_id: r.review_id, updates: {[field]: value}})
    });
    const j = await res.json();
    if (!res.ok) throw new Error(j.error || res.status);
    if (status()) status().textContent = "saved ✓";
  } catch (e) {
    if (status()) status().textContent = "NOT SAVED: " + e.message;
  }
  renderStats();
}

async function score() {
  const box = $("result");
  box.style.display = "block";
  box.replaceChildren(el("div", {className: "verdict"}, "Scoring…"));
  try {
    const res = await fetch("/api/score", {method: "POST"});
    const j = await res.json();
    if (!j.result) {
      box.replaceChildren(el("div", {className: "verdict fail"}, "Scoring failed (exit " + j.exit + ")"), el("pre", null, j.stderr || ""));
      return;
    }
    const g = j.result;
    box.replaceChildren(
      el("div", {className: "verdict " + (g.gate_passed ? "pass" : "fail")},
        g.gate_passed ? "GATE PASSED" : "GATE FAILED"),
      el("pre", null, JSON.stringify(g, null, 2))
    );
  } catch (e) {
    box.replaceChildren(el("div", {className: "verdict fail"}, "Scoring error: " + e.message));
  }
}

$("prev").onclick = () => { pos--; render(); };
$("next").onclick = () => { pos++; render(); };
$("score").onclick = score;
$("filter").onchange = e => { filt = e.target.value; pos = 0; render(); };

document.addEventListener("keydown", e => {
  const t = e.target.tagName;
  if (t === "TEXTAREA" || t === "SELECT" || e.metaKey || e.ctrlKey || e.altKey) return;
  const list = vis(), r = list[pos], k = e.key.toLowerCase();
  if (k === "arrowright" || k === "j") { pos++; render(); }
  else if (k === "arrowleft" || k === "k") { pos--; render(); }
  else if (k === "v" && r) setField(r, "valid_intent", "true", true);
  else if (k === "i" && r) setField(r, "valid_intent", "false", true);
  else if (k === "h" && r) setField(r, "high_severity_false_label", r.high_severity_false_label === "true" ? "false" : "true", false);
  else if (k === "n") {
    const idx = list.findIndex((x, i) => i > pos && x.valid_intent === "");
    const wrap = list.findIndex(x => x.valid_intent === "");
    const target = idx !== -1 ? idx : wrap;
    if (target !== -1) { pos = target; render(); }
  }
  else if (k === "s") score();
  else return;
  e.preventDefault();
});

(async function init() {
  const res = await fetch("/api/rows");
  ROWS = (await res.json()).rows;
  render();
})();
</script>
</body></html>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="blind review CSV to edit")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    csv_path = args.csv.resolve()
    if not csv_path.exists():
        print(f"CSV not found: {csv_path}", file=sys.stderr)
        return 2
    Handler.store = Store(csv_path)
    Handler.csv_path = csv_path
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Blind review UI: http://127.0.0.1:{args.port}  (editing {csv_path})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
