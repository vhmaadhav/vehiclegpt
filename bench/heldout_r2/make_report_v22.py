"""Writes results/a1_v2_provisional/REPORT.md from score_v2.json and sensitivity.json.

Usage: python3 bench/heldout_r2/make_report_v22.py
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "a1_v2_provisional")
HEADER = ("PROVISIONAL: scorer validated only against AI labels (kappa 0.61 on a non-blind confirmation "
          "split). Not a final accuracy claim.")
STAGE_ORDER = ["intent", "signal_resolution", "evidence_retrieval", "calculation", "explanation",
               "output_completeness"]


def sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def pct(x):
    return f"{100 * x:.1f} %"


def ci(v):
    return f"[{100 * v[0]:.1f}, {100 * v[1]:.1f}]"


def main():
    d = json.load(open(os.path.join(RES, "score_v2.json"), encoding="utf-8"))
    s = d["summary"]
    sens = json.load(open(os.path.join(RES, "sensitivity.json"), encoding="utf-8"))
    rows = d["rows"]
    can = d["can_in_sample"]
    desc = json.load(open(os.path.join(HERE, "results", "a1_v22_descriptive", "descriptive_60.json"),
                          encoding="utf-8"))["audit_comparison"]
    n = s["n"]
    out = [f"# A1 provisional score, scorer v2.2 (key v1.1)", "", f"> {HEADER}", "",
           "The 0.61 kappa is v2.1 on the confirmation split (records/V2_RUNS/confirmation_v2.1.json). Under v2.2 the "
           "descriptive kappa on all 60 audited items is 0.62 (section below; DESCRIPTIVE ONLY).", "",
           "Two grading standards, each with its own Wilson 95 % CI. They are not intervals for each other.",
           "Strict = PASS only. Lenient = PASS + PARTIAL.", "",
           "## Headline (190 non-CAN items)", "",
           "| standard | correct | accuracy | Wilson 95 % CI |", "|---|---|---|---|",
           f"| strict (PASS only) | {s['PASS']} / {n} | {pct(s['strict_accuracy'])} | {ci(s['strict_wilson95'])} |",
           f"| lenient (PASS + PARTIAL) | {s['PASS'] + s['PARTIAL']} / {n} | {pct(s['lenient_accuracy'])} | "
           f"{ci(s['lenient_wilson95'])} |", "",
           f"Verdicts: PASS {s['PASS']}, PARTIAL {s['PARTIAL']}, FAIL {s['FAIL']}.", "",
           "CAN items (10, in-sample, replayed built-in sessions, reported separately and not in the headline): "
           f"{can['pass']} / {can['n']} class matches.", "",
           "## Per category", "", "| category | n | strict | strict 95 % CI | lenient | lenient 95 % CI |",
           "|---|---|---|---|---|---|"]
    for c, v in s["per_category"].items():
        out.append(f"| {c} | {v['n']} | {v['strict']} ({pct(v['strict'] / v['n'])}) | {ci(v['strict_wilson95'])} | "
                   f"{v['lenient']} ({pct(v['lenient'] / v['n'])}) | {ci(v['lenient_wilson95'])} |")
    out += ["", "## Per route (route field of the result)", "", "| route | n | strict | lenient |", "|---|---|---|---|"]
    for r, v in s["per_route"].items():
        out.append(f"| {r} | {v['n']} | {v['strict']} | {v['lenient']} |")
    out += ["", "## Evidence attribution", "",
            f"- Attribution rate (passed applicable criteria / applicable criteria): {pct(s['evidence_attribution_rate'])}.",
            f"- Fully attributed share (every applicable criterion passed): {pct(s['fully_attributed_share'])}.",
            "- Criteria (applicable, passed): " + "; ".join(
                f"{c} {s['criteria_passed'].get(c, 0)}/{a}" for c, a in s["criteria_applicable"].items()) + ".",
            "- E1 (source signal) is not computed in v2.x and is not applicable to any item.", ""]
    out += ["## First failing stage (non-PASS items)", "", "| stage | count |", "|---|---|"]
    hist = s["failure_stage_histogram"]
    for st in STAGE_ORDER:
        if hist.get(st):
            out.append(f"| {st} | {hist[st]} |")
    out += ["", "## Sensitivity to the tolerance choice (descriptive, not a headline)", "",
            f"- Headline (v2.2, key v1.1 tolerances, zero documented uncertainty): PASS {sens['headline']['PASS']}, "
            f"PASS or PARTIAL {sens['headline']['PASS_or_PARTIAL']}.",
            f"- Withdrawn 2-sigma driving-variation tolerance (speed 18 km/h): {sens['withdrawn_2sigma']['verdict_changes']} "
            f"verdict changes ({sens['withdrawn_2sigma']['changes_to_pass']} to PASS, "
            f"{sens['withdrawn_2sigma']['changes_from_pass']} from PASS).",
            f"- Zero tolerance (displayed-digit rule only): {sens['half_unit_only']['verdict_changes']} verdict changes.",
            "- Details in sensitivity.json.", ""]
    out += ["## Descriptive agreement with ai_audit labels (60 audited items, DESCRIPTIVE ONLY)", "",
            "Policies were chosen after seeing these items. This is not a reliability estimate.", "",
            "| v2.2 \\ audit | PASS | PARTIAL | FAIL |", "|---|---|---|---|"]
    mat = desc["matrix_rows_v2_cols_audit"]
    for v in ("PASS", "PARTIAL", "FAIL"):
        out.append(f"| {v} | {mat[v]['PASS']} | {mat[v]['PARTIAL']} | {mat[v]['FAIL']} |")
    out += ["", f"Observed agreement {desc['agreement']}, Cohen's kappa {desc['kappa']} (n = {desc['n']}).", "",
            "## Every FAIL and PARTIAL (190 items)", "",
            "| id | category | stage | reason |", "|---|---|---|---|"]
    for r in rows:
        if r["verdict"] == "PASS":
            continue
        reason = r["reason"].replace("|", "/")
        if len(reason) > 220:
            reason = reason[:217] + "..."
        out.append(f"| {r['id']} ({r['verdict']}) | {r['category']} | {r['stage']} | {reason} |")
    out += ["", "## Inputs", "",
            f"- Scorer: score_v2.py v2.2, sha256 {sha(os.path.join(HERE, 'score_v2.py'))}",
            f"- Key: data/private/answer_key_v1_1.jsonl, sha256 {sha(os.path.join(HERE, 'data', 'private', 'answer_key_v1_1.jsonl'))}",
            f"- Run: records/A1_v1/r2_heldout.jsonl (copy of product 2aa00e8, bench 897c04b), sha256 "
            f"{sha(os.path.join(HERE, 'records', 'A1_v1', 'r2_heldout.jsonl'))}",
            "- Commands: see records/A1_BASELINE.json.", ""]
    with open(os.path.join(RES, "REPORT.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
    print("ok", len(out))


if __name__ == "__main__":
    main()
