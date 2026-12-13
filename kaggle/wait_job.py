"""One blocking wait for one Kaggle job's completion notice (no polling, no retries).

Matches the kernel's notice "dtg custom <sha7> exit=N runtime=Ns job=<JOB>" on the notify topic
(the first line of ~/.config/dtg/notify_url, or VGPT_NOTIFY_FILE). The job name is part of the match,
so two kernels built from the same SHA cannot satisfy each other's wait. The topic URL is never printed.
Usage: wait_job.py JOB SHA7 SINCE_UNIX RECORD_JSON
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.parse
import urllib.request
from pathlib import Path

NOTICE = re.compile(r"^dtg custom ([0-9a-f]{7}) exit=(-?\d+) runtime=([0-9.]+)s job=(\S+)$")


def topic_endpoint(since: str) -> str:
    f = Path(os.environ.get("VGPT_NOTIFY_FILE", str(Path.home() / ".config/dtg/notify_url")))
    base = f.read_text().splitlines()[0].strip()
    parts = urllib.parse.urlsplit(base)
    if parts.scheme not in ("http", "https") or not parts.netloc or parts.query or parts.fragment:
        raise SystemExit("wait_job: notify URL must be an HTTP(S) topic URL")
    query = urllib.parse.urlencode({"since": since})
    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path.rstrip("/") + "/json", query, ""))


def main(argv: list[str]) -> int:
    job, sha7, since, record = argv[1], argv[2], argv[3], Path(argv[4])
    url = topic_endpoint(since)
    with urllib.request.urlopen(url, timeout=None) as resp:
        for raw in resp:
            try:
                event = json.loads(raw)
            except ValueError:
                continue
            if event.get("event") != "message":
                continue
            m = NOTICE.fullmatch(str(event.get("message", "")))
            if not m or m.group(1) != sha7 or m.group(4) != job:
                continue
            rec = {"complete": True, "expected_job": job, "expected_sha": sha7,
                   "events": [{"id": event.get("id"), "time": event.get("time"), "message": event["message"]}]}
            record.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(rec, indent=2))
            return 0
    print("wait_job: stream ended without a matching notice", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
