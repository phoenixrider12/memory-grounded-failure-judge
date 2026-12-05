# Reference results

These are the numbers behind the report, in the format the pipeline writes to `$OUTPUT_ROOT/tables`. Compare your
outputs with these files. The values are copied from the original runs (the final, "v2" protocol). Only the method
names were changed to those of `memjudge/methods.py`, and columns the report does not use were dropped.

| File | Report | Original file |
|---|---|---|
| `detection_rows.csv` | per task, every method of Table 4 and Sec. 4.4 | `_v2_main_rows.csv` |
| `detection.csv` | Table 4, Sec. 4.4 | `v2_main.csv`, `v2_score_grid.csv`, `v2_proprio.csv` (point estimates; recomputed from `detection_rows.csv` with `memjudge.summary`, max difference 5e-5 from 4-decimal rounding) |
| `memory_storeback.csv`, `memory_storeback_types.csv` | Fig. 3a, Sec. 4.5 | `v2_memory_storeback.csv`, `v2_memory_storeback_types.csv` |
| `memory_budget.csv`, `memory_fail_budget.csv` | Fig. 3b | `v2_memory_budget.csv`, `v2_memory_fail_budget.csv` |
| `memory_fail_select.csv`, `memory_fail_select_coverage.csv` | Fig. 3c, "covers the types of 83-91% of failures" | `v2_memory_fail_select.csv`, `memory_fail_select.csv` |
| `memory_episodes.csv`, `memory_episodes_share_log.csv` | Fig. 3d | `v2_memory_episodes.csv`, `memory_episodes_share.csv` |
| `memory_seen_unseen.csv` | Sec. 4.5, seen versus unseen types | `v2_memory_seen_unseen.csv` |
| `moments_auroc.csv` | Table 2 (AUROC), prediction AUROC | `moments_all_methods_v2.csv` |
| `moments_detection.csv` | Table 2 (detected, flags nominal) | `moments_detection_v2.csv` |
| `moments_failure_types.csv` | Table 3 | `moments_failure_types_v2.csv` |
| `vlm/` | stored judge answers (see below) | `vlm/key.csv`, `vlm/answers_*.json` |

The memory tables hold CMR only. The original runs also evaluated an older ensemble that the report does not use.

Two rescoring differences are expected:

- `moments_detection.csv` (`detected@10%fpr`): the original averaged 100 random tie-breaks, and step 7 computes the
  exact expectation of the random tie-break. Score rows match exactly. Judge rows differ by at most 0.006 and CMR-VLM
  rows by at most 0.013 (over all subsets and datasets). Every number of Table 2 is unchanged after rounding.
- `moments_failure_types.csv` is reproduced to its stored precision from the full 480-moment benchmark.

## Stored judge answers (`vlm/`)

`key.csv` holds one row per benchmark moment: its case, dataset, task, episode, window and time, fold, stratum
(`now`, `early`, `random`, `phase`), label and annotated cause. `answers_<condition>.json` holds the judge's
`p_fail` and cause per case, for the conditions `zeroshot` (no memory), `rag` (+ neighbors) and `ragstats`
(+ statistics). The full benchmark has 480 moments judged in each of the three conditions (1,440 judgments).

**The 120 RoboVAD moments are left out** (360 of the 480 moments are included). RoboVAD is licensed CC BY-NC-ND 4.0,
which forbids sharing material derived from it, and the key's per-moment labels and the judgments of RoboVAD clips
are derived from it. With this subset, `scripts/07_vlm_score.py` averages Table 2 over three datasets, and Table 3
changes. The full tables above were computed with all four datasets.
