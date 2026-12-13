#!/usr/bin/env python3
"""Compare the jinja render of the model template with llama-server's /apply-template.

Usage: render_parity.py <llama-server base url> [n=5]
Prints PASS/FAIL per example; exits non-zero on any mismatch.
"""
import json
import sys
import urllib.request

sys.path.insert(0, __import__("os").path.dirname(__file__))
import chatfmt  # noqa: E402

SYS = "You are the in-car assistant. Use the tools to answer."
EXAMPLES = [
    [{"role": "system", "content": SYS}, {"role": "user", "content": "<q>What was the average speed on 2026-10-12?</q>"}],
    [{"role": "system", "content": SYS}, {"role": "user", "content": "<q>Compare soc_pct city vs highway.</q>"},
     {"role": "assistant", "content": 'CALL {"tool":"compare_modes","args":{"signal":"soc_pct"}}'},
     {"role": "tool", "content": "FACTS\nF0 now=2026-10-21T12:00\nF1 tool=compare_modes status=ok"}],
    [{"role": "user", "content": "<q>ping</q>"}],
    [{"role": "system", "content": SYS}, {"role": "user", "content": "<q>x</q>"},
     {"role": "assistant", "content": 'CALL {"tool":"list_dtcs","args":{"start_day":"2026-10-01","end_day":"2026-10-02"}}'},
     {"role": "tool", "content": "FACTS\nF0 now=2026-10-21T12:00\nF1 dtc_count=3"},
     {"role": "user", "content": "<prev q=\"a\" tool=\"t\" args=\"{}\"/>\n<q>what about range?</q>"}],
    [{"role": "system", "content": SYS}, {"role": "user", "content": "<q>a &amp; b &lt; c</q>"}],
]


def server_render(base: str, msgs: list[dict]) -> str:
    req = urllib.request.Request(base.rstrip("/") + "/apply-template", data=json.dumps({"messages": msgs, "reasoning_effort": "none",
                                                     "chat_template_kwargs": {"enable_thinking": False}}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())["prompt"]


def main():
    base = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    tpl = chatfmt.load_template()
    fails = 0
    for i, msgs in enumerate(EXAMPLES[:n]):
        ours = chatfmt.render(tpl, msgs, add_generation_prompt=True)
        theirs = server_render(base, msgs)
        # The template writes BOS as the text "<s>"; llama-server adds BOS as a token when it tokenizes the
        # prompt, so the text from /apply-template starts without it. Both give one BOS token (id 0).
        if ours.startswith(chatfmt.BOS) and not theirs.startswith(chatfmt.BOS):
            ours = ours[len(chatfmt.BOS):]
        ok = ours == theirs
        fails += (not ok)
        print(f"example {i}: {'PASS' if ok else 'FAIL'} (len ours={len(ours)} server={len(theirs)})")
        if not ok:
            k = next((j for j, (a, b) in enumerate(zip(ours, theirs)) if a != b), min(len(ours), len(theirs)))
            print("  first diff at", k, repr(ours[max(0, k - 40):k + 40]), "vs", repr(theirs[max(0, k - 40):k + 40]))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
