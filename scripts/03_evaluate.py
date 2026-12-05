"""Step 3 (CPU): failure-detection metrics of every saved run of step 2 (report Table 4 and Sec. 4.4).

  python scripts/03_evaluate.py              # all runs under $OUTPUT_ROOT/runs/main (under an hour on 24 cores)

Writes to $OUTPUT_ROOT/tables:
  detection_rows.csv   one row per (task set, method, task): every metric of memjudge.eval.task_metrics
  detection.csv        per method: the mean over the tasks of each dataset (ViFailback and AgiBot task sets pooled)
                       and the mean of the four datasets (dataset = "mean"); RND is also averaged over its seeds
and prints the report's view: failures detected at 1 false alarm / min (%) per dataset and the mean window AUROC.
"""

from memjudge.paths import limit_threads

limit_threads()

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from memjudge import methods, paths, summary  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=None, help="default: $OUTPUT_ROOT/runs/main")
    p.add_argument("--out", type=Path, default=None, help="default: $OUTPUT_ROOT/tables")
    p.add_argument("--jobs", type=int, default=24)
    a = p.parse_args()
    runs, out = a.runs or paths.runs_root() / "main", a.out or paths.tables_root()
    out.mkdir(parents=True, exist_ok=True)
    rows = summary.task_rows(runs, a.jobs)
    rows.insert(0, "task_set", rows.parts.str[0])
    rows.insert(1, "method", rows.parts.str[1])
    rows = rows.drop(columns=["parts", "stem"])
    rows.to_csv(out / "detection_rows.csv", index=False, float_format="%.4f")

    rnd = rows[rows.method.str.startswith("rnd_seed")]
    if rnd.method.nunique() == 3:
        rnd_mean = rnd.groupby(["task_set", "task"], as_index=False)[summary.METRICS].mean()
        rows = pd.concat([rows, rnd_mean.assign(method=methods.RND_MEAN)], ignore_index=True)
    table = summary.aggregate(rows, ["method"])
    table.insert(1, "name", table.method.map(methods.name_of))
    table.to_csv(out / "detection.csv", index=False, float_format="%.4f")

    view = table.pivot_table(index="name", columns="dataset", values="curve/detected@1.0", sort=False) * 100
    if "mean" in view:  # all four datasets were run
        view["AUROC"] = table[table.dataset == "mean"].set_index("name")["curve/window_auroc"]
    pd.set_option("display.width", 200)
    print("failures detected at 1 FA/min (%) and, with all four datasets, the mean window AUROC\n"
          + view.round(2).to_string())
    print(f"wrote {out / 'detection_rows.csv'} and {out / 'detection.csv'}")


if __name__ == "__main__":
    main()
