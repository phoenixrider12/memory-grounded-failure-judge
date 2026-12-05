import json

import numpy as np

from memjudge.vlm.audit import audit
from memjudge.vlm.score import detected_at_fpr


def test_audit_flags_reads_outside_the_case_folder(tmp_path):
    lines = [
        {"message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "1", "name": "Read", "input": {"file_path": f"{tmp_path}/rag/case_0000/case.json"}},
            {"type": "tool_use", "id": "2", "name": "Read", "input": {"file_path": "/etc/passwd"}},
            {"type": "tool_use", "id": "3", "name": "StructuredOutput",
             "input": {"answers": [{"case": "case_0000", "p_fail": 0.9, "cause": "drop"}]}}]}}]
    t = tmp_path / "t.jsonl"
    t.write_text("\n".join(json.dumps(x) for x in lines))
    reads, bad, reports = audit(t, f"{tmp_path}/rag/")
    assert reads == 2 and len(bad) == 1 and reports[0]["answers"][0]["case"] == "case_0000"


def test_detection_at_fpr_equals_random_tie_breaking_on_average():
    rng = np.random.default_rng(0)
    neg = rng.choice([0.1, 0.3, 0.5, 0.7], 60)  # judge-like scores: many ties
    pos = rng.choice([0.3, 0.5, 0.7, 0.9], 40)
    kk, draws = 6, []
    for _ in range(20000):
        nj, pj = neg + rng.uniform(0, 1e-3, len(neg)), pos + rng.uniform(0, 1e-3, len(pos))
        draws.append(np.mean(pj > np.sort(nj)[::-1][kk]))
    assert abs(detected_at_fpr(pos, neg, 0.1) - np.mean(draws)) < 2e-3
    assert detected_at_fpr([8.5, 0.0], np.arange(10.0), 0.1) == 0.5  # no ties: above the 2nd-highest nominal
