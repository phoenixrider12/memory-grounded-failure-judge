"""Collect and audit the judgements of a judge workflow run (scripts/06_vlm_judge.workflow.js).

Every judge transcript (agent-*.jsonl in the workflow's transcript folder) is audited: each tool call must be a Read
of a file under the cases folder, or the structured answer. A judge with any other call loses all its answers. The
first answer per case is final.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path


def _messages(path: Path):
    for line in path.read_text().splitlines():
        try:
            m = json.loads(line)
        except json.JSONDecodeError:
            continue
        msg = m.get("message", {})
        if isinstance(msg.get("content"), list):
            yield msg


def _json_reports(text: str):
    try:
        yield json.loads(text[text.index("{"): text.rindex("}") + 1])
    except ValueError:
        return


def audit(transcript: Path, prefix: str):
    """(number of reads, disallowed tool calls, answer reports) of one judge transcript."""
    calls, reports = {}, []
    for msg in _messages(transcript):
        for c in msg["content"]:
            if c.get("type") == "tool_use":
                calls[c["id"]] = (c.get("name"), c.get("input") or {})
            elif c.get("type") == "text" and msg.get("role") == "assistant" and '"answers"' in c.get("text", ""):
                reports += list(_json_reports(c["text"]))
    for name, inp in calls.values():
        if name == "SubagentHandback":
            reports += list(_json_reports(inp.get("message", "")))
        elif name == "StructuredOutput":  # workflow judges answer through the schema
            reports.append(inp)
    bad = [(n, i) for n, i in calls.values() if n not in ("SubagentHandback", "StructuredOutput")
           and (n != "Read" or not str(i.get("file_path", "")).startswith(prefix))]
    reads = sum(n == "Read" for n, _ in calls.values())
    return reads, bad, reports


def collect(transcripts: Path, cases: Path) -> tuple[dict, list, int, int]:
    """({condition: {case: answer}}, dropped judges, transcripts, reads)."""
    root = str(Path(cases).resolve()) + "/"
    answers, n_reads, dropped = defaultdict(dict), 0, []
    files = sorted(Path(transcripts).rglob("agent-*.jsonl"))
    for t in files:
        reads, bad, reports = audit(t, root)
        n_reads += reads
        got = [x for r in reports for x in r.get("answers", [])]
        if bad:
            dropped.append((t.name, len(got), bad[:2]))
            continue
        m = re.search(r'BASE = ([^\s"\\]+)', t.read_text())  # the condition is the BASE folder named in the prompt
        cond = Path(m.group(1).rstrip("/")).name if m else "unknown"
        for x in got:
            answers[cond].setdefault(x["case"], x)
    return answers, dropped, len(files), n_reads
