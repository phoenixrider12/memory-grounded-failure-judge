"""Step 7 (CPU, under a minute): score the judge benchmark from the answer key, the judgements and the saved runs of
step 2 (report Tables 2 and 3). No VLM is called: by default the stored judgements in results/vlm are re-scored.

  python scripts/07_vlm_score.py                         # results/vlm + $OUTPUT_ROOT/runs/main
  python scripts/07_vlm_score.py --bench bench           # your own judgements (steps 5-6)

Writes to $OUTPUT_ROOT/tables:
  moments_auroc.csv          AUROC per subset (now / early / all), dataset and method       (Table 2, AUROC columns)
  moments_detection.csv      failing moments detected at 10% FPR on the nominal moments; for the VLM also its own
                             rule p_fail >= 0.5 (flags_nominal@p>=0.5 = "Flags nominal")    (Table 2)
  moments_failure_types.csv  AUROC per failure category with the bootstrap CI of judge - CMR (Table 3)
"""

from memjudge.paths import limit_threads

limit_threads(8)

import argparse  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from memjudge import paths  # noqa: E402
from memjudge.data import load_episodes  # noqa: E402
from memjudge.vlm import score  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


@lru_cache(None)
def episodes_of(dataset):
    return {e.index: e for e in load_episodes(dataset)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", type=Path, default=RESULTS / "vlm", help="key.csv + answers_<condition>.json")
    p.add_argument("--runs", type=Path, default=None, help="default: $OUTPUT_ROOT/runs/main")
    p.add_argument("--out", type=Path, default=None, help="default: $OUTPUT_ROOT/tables")
    p.add_argument("--skip-types", action="store_true", help="only Table 2 (the failure types need the feature bank)")
    a = p.parse_args()
    runs, out = a.runs or paths.runs_root() / "main", a.out or paths.tables_root()
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    key, kinds = score.moment_scores(a.bench, runs)
    auc, det = score.auroc_table(key, kinds), score.detection_table(key, kinds)
    auc.to_csv(out / "moments_auroc.csv", index=False, float_format="%.4f")
    det.to_csv(out / "moments_detection.csv", index=False, float_format="%.4f")
    now = lambda d, col: d[(d.subset == "now")].pivot_table(index="method", columns="dataset", values=col, sort=False)
    table2 = pd.DataFrame({"detected (%)": 100 * now(det, "detected@10%fpr")["mean"], "AUROC": now(auc, "auroc")["mean"],
                           "flags nominal (%)": 100 * now(det, "flags_nominal@p>=0.5")["mean"]})
    table2 = table2.join(now(auc, "auroc").drop(columns="mean"))
    print("Table 2 (failing now vs nominal moments)\n" + table2.round(2).to_string())

    if not a.skip_types:
        types = score.failure_type_table(a.bench, runs, episodes_of)
        types.to_csv(out / "moments_failure_types.csv", index=False, float_format="%.4f")
        cols = ["category", "failing", "CMR AUROC", "VLM, no memory AUROC", "VLM + neighbors + statistics AUROC",
                "judge - CMR AUROC", "judge - CMR 95% CI low", "judge - CMR 95% CI high"]
        print("Table 3 (failing now)\n" + types[types.moments == "failing now"][cols].round(3).to_string(index=False))
    print(f"wrote {out}/moments_*.csv")


if __name__ == "__main__":
    main()
