"""Step 6b: audit the judge transcripts of a workflow run and collect the answers (memjudge/vlm/audit.py).

  python scripts/06_vlm_collect.py --transcripts <the workflow's transcript folder> --cases bench/cases --out bench

Any tool call other than a Read under the cases folder drops that judge's answers (reported). Writes
<out>/answers_<condition>.json: [{"case", "p_fail", "cause"}, ...], the format of the stored judgements in results/vlm.
"""

import argparse
import json
from pathlib import Path

from memjudge.vlm.audit import collect


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--transcripts", type=Path, required=True)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    answers, dropped, n_files, n_reads = collect(a.transcripts, a.cases)
    a.out.mkdir(parents=True, exist_ok=True)
    for cond, d in answers.items():
        (a.out / f"answers_{cond}.json").write_text(json.dumps(sorted(d.values(), key=lambda x: x["case"]), indent=1))
    print(f"{n_files} judge transcripts, {n_reads} reads, {len(dropped)} dropped for violations; answers: "
          + ", ".join(f"{c} {len(d)}" for c, d in sorted(answers.items(), key=lambda kv: str(kv[0]))))
    for name, n, bad in dropped:
        print("  DROPPED", name, n, "answers;", json.dumps(bad)[:200])


if __name__ == "__main__":
    main()
