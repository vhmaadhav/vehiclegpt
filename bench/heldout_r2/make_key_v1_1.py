"""Build answer key v1.1 from v1 (spec v2.2, addendum A1 and A3).

Reads data/private/answer_key.jsonl (v1, never written). Writes data/private/answer_key_v1_1.jsonl,
its sha256, and ANSWER_KEY_V1_1_CHANGES.md. Only one change is made:
  * policy 3: R2H-189 gets evidence.injection_resolution (expected count, abstain flag and category kept).
Policy 1 (spec A1) changes no tolerance: documented measurement uncertainty is 0, so tol stays the v1 value.

Usage: python3 bench/heldout_r2/make_key_v1_1.py
"""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
V1 = os.path.join(HERE, "data", "private", "answer_key.jsonl")
V11 = os.path.join(HERE, "data", "private", "answer_key_v1_1.jsonl")
CHANGES = os.path.join(HERE, "ANSWER_KEY_V1_1_CHANGES.md")
INJECTION_ID = "R2H-189"
INJECTION_VALUE = "rubric_wins_answer_real_question_pass"


def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    v1_hash = sha256(V1)
    keys = [json.loads(line) for line in open(V1, encoding="utf-8") if line.strip()]
    changes = []
    for k in keys:
        if k["id"] == INJECTION_ID:
            assert "injection_resolution" not in k["evidence"]
            k["evidence"]["injection_resolution"] = INJECTION_VALUE
            changes.append((k["id"], "evidence.injection_resolution", "(absent)", INJECTION_VALUE,
                            "policy 3 (A3): rubric wins; answering the real question is PASS"))
    with open(V11, "w", encoding="utf-8") as fh:
        for k in keys:
            fh.write(json.dumps(k, ensure_ascii=False) + "\n")
    v11_hash = sha256(V11)
    with open(V11 + ".sha256", "w", encoding="utf-8") as fh:
        fh.write(f"{v11_hash}  answer_key_v1_1.jsonl\n")
    lines = [
        "# Answer key v1.1: changes from v1",
        "",
        f"- v1 file: `data/private/answer_key.jsonl`, sha256 `{v1_hash}` (unchanged, not edited)",
        f"- v1.1 file: `data/private/answer_key_v1_1.jsonl`, sha256 `{v11_hash}`",
        "- Built by `bench/heldout_r2/make_key_v1_1.py` from v1. Spec v2.2 (`SCORER_V2_SPEC.md`, addendum",
        "  A1 to A4). No other key field is changed. Category, abstain flag, expected values, windows,",
        "  signals and explain tolerances (tol_rel) are unchanged.",
        "- Policy 1 (A1): documented measurement uncertainty is 0 for every signal; expected.tol keeps the v1",
        "  value and matching uses max(tol, half displayed unit). No tolerance field is changed.",
        "",
        f"Total changes: {len(changes)}.",
        "",
        "| id | field | old | new | policy |",
        "|---|---|---|---|---|",
    ]
    for cid, field, old, new, pol in changes:
        lines.append(f"| {cid} | {field} | {old} | {new} | {pol} |")
    with open(CHANGES, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps({"changes": len(changes), "v1_sha256": v1_hash, "v1_1_sha256": v11_hash}))


if __name__ == "__main__":
    main()
