"""Compare /apply-template output with and without the arm-C template kwargs (thinking disabled).

Prints the last 80 characters of each prompt and whether they are identical.
Usage: python3 bench/check_template.py --model M.gguf --binary llama-server --label NAME
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import router  # noqa: E402
import run_eval  # noqa: E402


def post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())["prompt"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--queries", default="data/queries.jsonl")
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--port", type=int, default=8092)
    args = ap.parse_args()
    q = json.loads(open(args.queries, encoding="utf-8").readline())
    family = router.route(q["question"])
    msgs = [{"role": "system", "content": run_eval.SYSTEM_PROMPT + f"\nThe question is about: {family}."},
            {"role": "user", "content": q["question"]}]
    proc, base = run_eval.start_server(args.binary, args.model, args.port, 0, 2, args.ctx,
                                       args.model + ".check.log")
    try:
        plain = post(base, "/apply-template", {"messages": msgs})
        kw = post(base, "/apply-template", {"messages": msgs, "reasoning_effort": "none",
                                            "chat_template_kwargs": {"enable_thinking": False}})
    finally:
        run_eval.stop_server(proc)
    print("plain last80:", repr(plain[-80:]))
    print("kwargs last80:", repr(kw[-80:]))
    print("identical:", plain == kw, "| kwargs prompt has <think>:", "<think>" in kw,
          "| plain has <think>:", "<think>" in plain)
    print("head:", repr(kw[:12]), "| len plain/kw:", len(plain), len(kw))


if __name__ == "__main__":
    main()
