"""Build the Teliport S4 Round 1 one-slide submission (Case 5) from the official template.

Usage: python build_slide.py <template.pptx> <out.pptx>
Every number on the slide carries a source tag; see submission_notes.md.
"""
import copy
import sys

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

TEMPLATE, OUT = sys.argv[1], sys.argv[2]

NAVY = RGBColor(0x12, 0x2B, 0x4A)
BLUE = RGBColor(0x00, 0x7A, 0xC2)
INK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0x4A, 0x4A, 0x4A)
PANEL = RGBColor(0xF1, 0xF6, 0xFB)
EDGE = RGBColor(0xB9, 0xD3, 0xEA)
AMBER = RGBColor(0xFF, 0xF3, 0xD6)
AMBER_EDGE = RGBColor(0xE0, 0xA8, 0x2E)
GREEN = RGBColor(0xE8, 0xF5, 0xEA)
GREEN_EDGE = RGBColor(0x6A, 0xA8, 0x72)
RED_EDGE = RGBColor(0xC0, 0x50, 0x4D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Calibri"
BODY = 9  # never below 9 pt

prs = Presentation(TEMPLATE)

# Keep the content slide (Teliport + Tata Elxsi logos); drop the full-bleed cover.
sld_ids = prs.slides._sldIdLst
cover = sld_ids[0]
prs.part.drop_rel(cover.get(qn("r:id")))
sld_ids.remove(cover)
slide = prs.slides[0]

title_ph = body_ph = None
for sh in list(slide.shapes):
    if sh.is_placeholder and sh.placeholder_format.idx == 0:
        title_ph = sh
    elif sh.is_placeholder:
        body_ph = sh
body_ph._element.getparent().remove(body_ph._element)


def run(p, text, size=BODY, bold=False, color=INK, italic=False):
    r = p.add_run()
    r.text = text
    f = r.font
    f.name, f.size, f.bold, f.italic = FONT, Pt(size), bold, italic
    f.color.rgb = color
    return r


def frame(tf, margin=0.04):
    tf.word_wrap = True
    tf.auto_size = None
    for side in ("left", "right"):
        setattr(tf, f"margin_{side}", Inches(margin + 0.02))
    tf.margin_top = tf.margin_bottom = Inches(margin)


def textbox(x, y, w, h, name):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    frame(tb.text_frame)
    return tb


def para(tf, first=False, space_before=1.5, align=None):
    p = tf.paragraphs[0] if first else tf.add_paragraph()
    p.space_before = Pt(0 if first else space_before)
    p.line_spacing = 0.98
    if align is not None:
        p.alignment = align
    return p


def bullet(p, char="•"):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(0.12)))
    pPr.set("indent", str(-Inches(0.12)))
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", char)


def rich(p, parts, size=BODY):
    """parts: list of str or (str, dict) where dict holds run options."""
    for part in parts:
        if isinstance(part, str):
            run(p, part, size)
        else:
            text, opts = part
            run(p, text, opts.pop("size", size), **opts)


def section(x, y, w, h, name, heading):
    """Plain section: heading, thin rule, then body text. No filled card."""
    tb = textbox(x, y, w, 0.24, name + " heading")
    frame(tb.text_frame, 0.0)
    p = para(tb.text_frame, first=True)
    run(p, heading, 11, bold=True, color=NAVY)
    ln = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x), Inches(y + 0.25), Inches(x + w), Inches(y + 0.25))
    ln.line.color.rgb = EDGE
    ln.line.width = Pt(1)
    ln.name = name + " rule"
    body = textbox(x, y + 0.28, w, h - 0.28, name)
    frame(body.text_frame, 0.0)
    body.text_frame.vertical_anchor = MSO_ANCHOR.TOP
    return body.text_frame


def _next_para(tf, gap):
    first = len(tf.paragraphs) == 1 and not tf.paragraphs[0].runs
    return para(tf, first=first, space_before=gap)


def bullets(tf, items, size=BODY, gap=2):
    for item in items:
        p = _next_para(tf, gap)
        bullet(p)
        rich(p, item if isinstance(item, list) else [item], size)


def line(tf, parts, gap=2, size=BODY, align=None):
    p = _next_para(tf, gap)
    if align is not None:
        p.alignment = align
    rich(p, parts, size)
    return p


def cond(text):
    """Grey caption that states how a number was measured."""
    return (text, {"color": GREY, "italic": True})


B = {"bold": True}

MONO = "Courier New"

# ---------------------------------------------------------------- header
title_ph.left, title_ph.top, title_ph.width, title_ph.height = Inches(2.62), Inches(0.08), Inches(9.62), Inches(0.44)
ttf = title_ph.text_frame
frame(ttf, 0.0)
ttf.vertical_anchor = MSO_ANCHOR.TOP
p = ttf.paragraphs[0]
p.alignment = PP_ALIGN.LEFT
run(p, "VehicleGPT: offline answers from the vehicle’s own data", 20, bold=True, color=NAVY)

team = textbox(2.62, 0.52, 9.62, 0.3, "Team details")
frame(team.text_frame, 0.0)
line(team.text_frame, ["Case Study 5 · ", ("Team Highest in the Room", B),
                       " · KPR Institute of Engineering and Technology (KPRIET) · Maadhav V H (leader), Sachin A S, Nakul T"], size=11)

rule = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.3), Inches(0.88), Inches(13.08), Inches(0.88))
rule.line.color.rgb = BLUE
rule.line.width = Pt(1.5)
rule.name = "Header rule"

AX, AW = 0.3, 3.95
BX, BW = 4.5, 4.45
CX, CW = 9.2, 3.88
Y1 = 1.0

# ---------------------------------------------------------------- problem
tf = section(AX, Y1, AW, 1.1, "Problem", "The problem")
line(tf, ["Drivers and service engineers want to ask the car ", ("“Why has my range dropped?”", {"italic": True}),
          ", “Show yesterday’s ADAS disengagements” or “What happened before the overheat warning?”"], gap=0)
line(tf, ["The brief allows ", ("no cloud, ~2 GB RAM, ~2 ARM cores, under 2 s", B),
          " for common queries, weeks of history, and AI kept apart from safety functions."], gap=3)

# ---------------------------------------------------------------- worked example (a real benchmark record)
EY = Y1 + 1.17
tf = section(AX, EY, AW, 0.3, "Worked example", "One benchmark question, end to end")
steps = [
    ("Asked", [("“What was the average estimated range in the 10 minutes before the first overheating alert on 2026-10-13?”", {"italic": True})], False),
    ("Model wrote (grammar-constrained JSON)", [('{"tool": "signal_before_event", "event_type": "BATTERY_OVERHEAT_WARN", '
                                                '"day": "2026-10-13", "minutes_before": 10, "signal": "range_km"}', {})], True),
    ("Code ran (SQL on the local store)", ["first warning at 18:25; mean range 347.46 km"], False),
    ("Reply", ["“The first overheat warning on 13 Oct came at 18:25. Range averaged 347.5 km in the 10 minutes before it.”"], False),
]
sy = EY + 0.31
heights = [0.45, 0.66, 0.3, 0.45]
for (label, body, mono), h in zip(steps, heights):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(AX), Inches(sy), Inches(0.05), Inches(h - 0.04))
    bar.fill.solid()
    bar.fill.fore_color.rgb = AMBER_EDGE if mono else BLUE
    bar.line.fill.background()
    bar.shadow.inherit = False
    bar.name = label + " marker"
    tb = textbox(AX + 0.1, sy - 0.02, AW - 0.1, h, "Example: " + label)
    frame(tb.text_frame, 0.0)
    line(tb.text_frame, [(label, {"bold": True, "color": NAVY})], gap=0)
    p = line(tb.text_frame, body, gap=0)
    if mono:
        for r in p.runs:
            r.font.name = MONO
    sy += h
tb = textbox(AX + 0.1, sy, AW - 0.1, 0.18, "Example caption")
frame(tb.text_frame, 0.0)
line(tb.text_frame, [cond("Synthetic store · 1.86 s on 2 CPU cores, 2 GiB cap · templated reply")], gap=0)

# ---------------------------------------------------------------- architecture diagram (native shapes, grouped)
tf = section(BX, Y1, BW, 0.3, "Architecture heading", "Architecture: everything on the vehicle")
diagram = slide.shapes.add_group_shape()
diagram.name = "Architecture diagram"


def dbox(x, y, w, h, lines, fill=WHITE, edge=BLUE, dash=False, name="box"):
    s = diagram.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    s.line.color.rgb = edge
    s.line.width = Pt(1)
    s.shadow.inherit = False
    if dash:
        s.line.dash_style = 4
    tf = s.text_frame
    frame(tf, 0.02)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, ln in enumerate(lines):
        p = para(tf, first=(i == 0), space_before=0, align=PP_ALIGN.CENTER)
        rich(p, ln if isinstance(ln, list) else [ln])
    return s


def arrow(x1, y1, x2, y2, name="arrow", color=NAVY):
    c = diagram.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.name = name
    c.line.color.rgb = color
    c.line.width = Pt(1.25)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, qn("a:tailEnd"))
    tail.set("type", "triangle")
    return c


SIDE_X, SIDE_W = BX, 1.18
PIPE_X = SIDE_X + SIDE_W + 0.2
PIPE_W = BX + BW - PIPE_X
ROW_H, GAP = 0.44, 0.1
y0 = Y1 + 0.34
rows = [
    ("Vehicle data, named in COVESA VSS", "CAN / CAN-FD · SOME/IP · VHAL · QNX logs · ADAS · diagnostics · camera events", WHITE, BLUE),
    ("Ingest and store (SQLite or DuckDB)", "raw 1–3 days · 1-min rollups for weeks · pre-event buffer", WHITE, BLUE),
    ("Analytics in code", "events · trips (city / highway) · cause attribution", GREEN, GREEN_EDGE),
    ("Router + small model (llama.cpp)", "fills one tool’s JSON schema, grammar-constrained", AMBER, AMBER_EDGE),
    ("Validator + SQL", "reply built from query rows; numbers checked", GREEN, GREEN_EDGE),
    ("Local UI + offline speech", "text first, then spoken · service report · shows query", WHITE, BLUE),
]
ys = []
for i, (head, sub, fill, edge) in enumerate(rows):
    y = y0 + i * (ROW_H + GAP)
    ys.append(y)
    dbox(PIPE_X, y, PIPE_W, ROW_H, [[(head, {"bold": True, "color": NAVY})], sub], fill, edge, name=head)
    if i:
        arrow(PIPE_X + PIPE_W / 2, y - GAP, PIPE_X + PIPE_W / 2, y, name=f"arrow into {head}")

dbox(SIDE_X, ys[0], SIDE_W, ROW_H * 2 + GAP,
     [[("Safety domain", {"bold": True, "color": RED_EDGE})], "QNX / safety ECUs; AI in its own VM",
      "read-only tap, no write path"], WHITE, RED_EDGE, dash=True, name="Safety domain (isolated)")
arrow(SIDE_X + SIDE_W, ys[0] + ROW_H / 2, PIPE_X, ys[0] + ROW_H / 2, name="read-only tap", color=RED_EDGE)
dbox(SIDE_X, ys[2], SIDE_W, ROW_H * 2 + GAP,
     [[("Simulation", {"bold": True, "color": NAVY})], "CARLA → DBC → vcan replay with injected faults"],
     WHITE, BLUE, dash=True, name="Simulation and test data")
arrow(SIDE_X + SIDE_W, ys[2] + 0.12, PIPE_X, ys[1] + ROW_H / 2 + 0.1, name="replay into ingest")
dbox(SIDE_X, ys[4], SIDE_W, ROW_H * 2 + GAP,
     [[("Privacy", {"bold": True, "color": NAVY})], "no network at run time · VIN, location, driver ID pseudonymised · encrypted"],
     WHITE, BLUE, dash=True, name="Privacy controls")

nv = diagram._element.find(qn("p:nvGrpSpPr")).find(qn("p:cNvPr"))
nv.set("descr", "Architecture diagram. Vehicle data (CAN, CAN-FD, SOME/IP, VHAL, QNX logs, ADAS, diagnostics, camera events) "
       "enters through a read-only tap from the isolated safety domain into ingest and storage (raw data 1-3 days, "
       "1-minute rollups for weeks, pre-event buffer). Analytics in code find events, label city and highway trips and "
       "attribute causes. A router and a small model fill one tool's JSON schema under grammar-constrained decoding. "
       "A validator runs SQL, builds the reply from query rows and checks numbers. A local UI shows the reply with its "
       "query and data coverage. A CARLA simulation replays CAN data with injected faults. Privacy: no network at run "
       "time, pseudonymised identifiers, encrypted storage.")

# ---------------------------------------------------------------- results
tf = section(CX, Y1, CW, 0.62, "Results", "Day-1 benchmark results")
line(tf, ["First run, built 22–23 Oct 2026 on a synthetic 21-day vehicle log: 200 questions whose answers are computed by code, "
          "12 model variants."], gap=0)

from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION

cats = ["Bonsai 4B (ternary)", "MiniCPM5 2B (Q4)", "Bonsai 2B (ternary)", "MiniCPM5 1B (Q8)", "Bonsai 1.7B (1-bit)", "Rules only, no model"]
vals = [95.5, 94.5, 87.5, 83.5, 72.0, 29.5]
cd = CategoryChartData()
cd.categories = list(reversed(cats))
cd.add_series("% correct", list(reversed(vals)))
CH_Y = Y1 + 0.66
gf = slide.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(CX - 0.05), Inches(CH_Y), Inches(CW + 0.05), Inches(1.62), cd)
gf.name = "Chart: percent correct by method"
chart = gf.chart
chart.has_legend = False
chart.has_title = False
chart.font.size = Pt(BODY)
chart.font.name = FONT
plot = chart.plots[0]
plot.gap_width = 45
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = '0.0"%"'
dl.number_format_is_linked = False
dl.position = XL_LABEL_POSITION.OUTSIDE_END
dl.font.size = Pt(BODY)
dl.font.bold = True
ser = plot.series[0]
ser.format.fill.solid()
ser.format.fill.fore_color.rgb = BLUE
pt = ser.points[0]
pt.format.fill.solid()
pt.format.fill.fore_color.rgb = RGBColor(0xA6, 0xA6, 0xA6)
va = chart.value_axis
va.maximum_scale, va.minimum_scale = 112, 0
va.visible = False
va.has_major_gridlines = False
ca = chart.category_axis
ca.tick_labels.font.size = Pt(BODY)
ca.format.line.color.rgb = EDGE
gf._element.find(qn("p:nvGraphicFramePr")).find(qn("p:cNvPr")).set(
    "descr", "Bar chart of percent correct answers, GPU, 200 questions: rules only 29.5; hybrid with Bonsai 1.7B 72.0, "
             "MiniCPM5 1B Q8 83.5, Bonsai 2B 87.5, MiniCPM5 2B Q4 94.5, Bonsai 4B 95.5.")

tb = textbox(CX, CH_Y + 1.6, CW, 0.3, "Chart caption")
frame(tb.text_frame, 0.0)
line(tb.text_frame, [cond("Correct answers, GPU, 200 questions. Blue bars: router + small model + schema; "
                          "every output was valid JSON.")], gap=0)

TB_Y = CH_Y + 1.98
tb = textbox(CX, TB_Y, CW, 0.2, "CPU table heading")
frame(tb.text_frame, 0.0)
line(tb.text_frame, [("Same pipeline on 2 CPU cores with a hard 2 GiB cap", B), cond(" (x86, 50 questions)")], gap=0)
tbl = slide.shapes.add_table(4, 4, Inches(CX), Inches(TB_Y + 0.21), Inches(CW), Inches(0.8))
tbl.name = "CPU results table"
t = tbl.table
style = tbl._element.graphic.graphicData.tbl.tblPr.find(qn("a:tableStyleId"))
style.text = "{5940675A-B579-460E-94D1-54222C63F5DA}"
for i, wdt in enumerate([1.55, 0.7, 0.6, 1.03]):
    t.columns[i].width = Inches(wdt)
data = [["Model", "Correct", "Median", "Peak RAM"],
        ["MiniCPM5 1B (Q8)", "82%", "1.74 s", "1,437 MiB"],
        ["Qwen3 0.6B (Q8)", "82%", "1.99 s", "1,201 MiB"],
        ["MiniCPM5 2B (Q4)", "92%", "3.18 s", "2,048 MiB"]]
for r, rowv in enumerate(data):
    t.rows[r].height = Inches(0.2)
    for c, v in enumerate(rowv):
        cell = t.cell(r, c)
        cell.margin_left = cell.margin_right = Inches(0.04)
        cell.margin_top = cell.margin_bottom = Inches(0.0)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = NAVY if r == 0 else (WHITE if r % 2 else PANEL)
        run(cell.text_frame.paragraphs[0], v, BODY, bold=(r == 0), color=WHITE if r == 0 else INK)

tb = textbox(CX, TB_Y + 1.04, CW, 0.62, "CPU takeaway")
frame(tb.text_frame, 0.0)
line(tb.text_frame, ["Two models meet ≥80% under 2 s; the 92% model needs 3.18 s."], gap=0)
line(tb.text_frame, [("Where 1.74 s goes: ", B), "0.37 s on the 44-token prompt, 1.34 s on 47 output tokens."], gap=2)

# ---------------------------------------------------------------- design + data (row 2, columns A and B)
Y2 = 4.66
tf = section(AX, Y2, AW, 1.25, "Design choices", "Why this design")
bullets(tf, [
    ["The model only picks a tool and fills its arguments. ", ("SQL produces every number", B), ", so a 1B model is enough and cannot invent values."],
    "Large LLMs still struggle with time reasoning on raw CAN data (CAN-QA, 2026), so ours never reads raw data.",
    "A grammar guarantees valid JSON, not the right signal, so a validator checks every call against the signal catalogue.",
], gap=1.5)

tf = section(BX, Y2, BW, 1.0, "Data", "Data, storage and safety")
bullets(tf, [
    "CAN / CAN-FD decoded with DBC files, SOME/IP from service definitions, VHAL properties, QNX slog2, diagnostic logs (no requests sent).",
    "Raw 10 Hz data ≈ 0.78 GB/day, kept 1–3 days; 1-minute rollups ≈ 14 MB/day, so 6 weeks ≈ 0.6 GB (300 signals, our estimate).",
    "SQLite in WAL mode survives power cuts; event buffers are saved on trigger.",
], gap=1.5)

# ---------------------------------------------------------------- row 3
Y3 = 6.02
H3 = 7.44 - Y3
Y3A = 5.9
tf = section(AX, Y3A, AW, 7.44 - Y3A, "Architecture choices", "Architecture choices")
bullets(tf, [
    [("Standard signal names: ", B), "COVESA VSS, read through the Eclipse KUKSA databroker with a read-only token, so tools port across vehicles."],
    [("Silent CAN tap: ", B), "SocketCAN listen-only mode sends no ACK, and the kernel drops any transmit."],
    [("Own VM: ", B), "the AI runs as a guest on a safety-certified hypervisor (e.g. QNX Hypervisor for Safety) on pinned cores."],
    [("Arm kernels: ", B), "llama.cpp’s KleidiAI kernels (dotprod, i8mm)."],
], gap=1)

Y3B = 5.76
tf = section(BX, Y3B, BW, 7.44 - Y3B, "Round 2 plan", "Round 2: under 2 s on ARM")
bullets(tf, [
    "Fewer tokens to write: the grammar fills the fixed JSON parts (jump-forward decoding, as in SGLang and XGrammar); the model writes only its choices.",
    "Cache the fixed prompt; exact-match questions skip the model.",
    "Spoken replies: Matcha-TTS on Sherpa-ONNX (MIT, Apache; 0.56× real time on a Pi 4, 2 threads) reads only the verified text.",
    "Measure the top models and speech on the ARM board with the data layer running.",
    "Build cause attribution and the pre-event buffer; train a router to replace the rules.",
    [("Goal: ≥90% correct, median under 2 s, on ARM.", B)],
], gap=1)

tf = section(CX, 5.16, CW, 7.44 - 5.16, "Our team and fit", "Our team and fit")
line(tf, [("Wins: ", B), "1st runner-up, Applied Materials track, SEMICON India Hackathon 2026 (Drift-Sense, ₹75,000); "
          "1st prize, Track 1, Freshworks Great Agent Hackathon."], gap=0)
line(tf, [("Finalists: ", B), "Snapdragon Multiverse; iQOO Hackathon, Chennai; Caterpillar Tech Challenge (top 80 of 7,500+)."], gap=2)
line(tf, [("Built on-device before: ", B), "NPU vision with a local llama.cpp LLM on Windows on Arm; offline lip-to-speech on a phone NPU; "
          "int8 quantisation and NPU benchmarks of small models."], gap=2)
line(tf, [("Where it fits: ", B), "cockpit and service tools for SDV programmes such as Tata Elxsi’s, from a Pi 5 to a vehicle HPC. "
          "Offline in-car models exist (Cerence, Intel + ModelBest); none we found answers questions about the car’s own history."], gap=2)

# ---------------------------------------------------------------- reading order: title, team first
spTree = slide.shapes._spTree
for i, el in enumerate((title_ph._element, team._element)):
    spTree.remove(el)
    spTree.insert(2 + i, el)

# ---------------------------------------------------------------- notes + metadata
NOTES = open(sys.argv[3], encoding="utf-8").read() if len(sys.argv) > 3 else ""
slide.notes_slide.notes_text_frame.text = NOTES

cp = prs.core_properties
cp.title = "VehicleGPT: offline answers from the vehicle's own data (Teliport S4 Case 5, Round 1)"
cp.subject = ("On-device vehicle assistant: deterministic analytics and SQL plus a small language model that writes "
              "grammar-constrained JSON tool calls; day-1 benchmark on synthetic vehicle data under a 2 GiB, 2-core CPU cap")
cp.keywords = ("Teliport Season 4; Case Study 5; VehicleGPT; on-device SLM; edge AI; software-defined vehicle; CAN; "
               "SOME/IP; VHAL; QNX; llama.cpp; constrained decoding; MiniCPM5; Qwen3; offline; privacy")
cp.author = "Maadhav V H, Sachin A S, Nakul T (Highest in the Room, KPRIET)"
cp.comments = "Round 1 one-slide idea submission. Full explanation and sources in the speaker notes."
cp.last_modified_by = "Maadhav V H"
cp.category = "Hackathon submission"

prs.save(OUT)
print("saved", OUT)
