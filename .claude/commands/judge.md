---
description: Judge benchmark - build cases, judge them with read-only failure-judge subagents in a workflow, audit, score
argument-hint: <bench dir, e.g. bench> [datasets...]
---

Run the memory-grounded VLM judge benchmark (README, steps 5-7) in `$ARGUMENTS` (first word: the bench folder; the
rest: datasets, default all four). Work from the repository root.

1. Cases need the feature bank and the raw videos:
   `python scripts/05_vlm_cases.py --datasets <datasets> --out <bench>` (120 moments per dataset, seed 1). The answer
   key goes to `<bench>/key.csv`: never copy it under `<bench>/cases`, and if the judges run on another machine copy
   only `cases/` there.
2. Run the workflow `scripts/06_vlm_judge.workflow.js` with the Workflow tool (scriptPath), args
   `{root: <absolute path of <bench>/cases>, datasets: [...], n: 120}`. It starts one read-only `failure-judge`
   subagent (`.claude/agents/failure-judge.md`, tool: Read only) per batch of cases.
3. When it completes: `python scripts/06_vlm_collect.py --transcripts <the workflow's transcript folder> --cases
   <bench>/cases --out <bench>`. This audits every judge transcript; report any dropped judge to the user.
4. Score: `python scripts/07_vlm_score.py --bench <bench>` and report Tables 2 and 3.
