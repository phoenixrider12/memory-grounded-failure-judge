"""Step 4 (CPU): editing the memory (report Sec. 4.3 and Fig. 3), with CMR.

  run        build the edited memories and save CMR's per-window outputs under $OUTPUT_ROOT/runs/memory/ (resumes:
             saved runs are skipped). All experiments on all task sets take many hours on 48 cores; storeback is
             the longest.
               python scripts/04_memory_experiments.py run --exp budget fail_budget fail_select episodes
               python scripts/04_memory_experiments.py run --exp storeback --task-sets botfails --tasks domotic_pouringCoffee
  summarize  per-task metrics of every saved run, averaged into the figure's tables ($OUTPUT_ROOT/tables/memory_*.csv)
               python scripts/04_memory_experiments.py summarize

Experiments: storeback (Fig. 3a), budget and fail_budget (3b), fail_select (3c), episodes and episodes_share (3d),
seen_unseen (text); see memjudge/experiments/memory_editing.py. --tasks restricts the evaluated tasks of the
per-task-set experiments and skips the store-back pairs of other tasks (seen_unseen always runs in full); memories
still come from the full protocol.
"""

from memjudge.paths import limit_threads

limit_threads()

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import pandas as pd  # noqa: E402

from memjudge import paths, summary  # noqa: E402
from memjudge.data import DATASETS, TASK_SETS, Fold, available_task_sets, folds_for, load_episodes  # noqa: E402
from memjudge.experiments import memory_editing as me  # noqa: E402


def run(a):
    me.SAVE = paths.runs_root() / "memory"
    extra = available_task_sets(["robovad", "botfails"]) if "seen_unseen" in a.exp else []
    task_sets = extra if a.exp == ["seen_unseen"] else available_task_sets(a.task_sets)
    for ts in set(task_sets) | set(extra):
        me.EPISODES[ts] = load_episodes(ts)
        folds = folds_for(ts, me.EPISODES[ts])
        if a.tasks:
            folds = [Fold(f.memory, [e for e in f.eval if e.task in a.tasks]) for f in folds]
        me.FOLDS[ts] = folds
    out = paths.tables_root()
    out.mkdir(parents=True, exist_ok=True)
    for exp in a.exp:
        items_of, job = me.JOBS[exp]
        items = items_of(task_sets)
        if a.tasks and exp == "storeback":
            items = [it for it in items if it[1] in a.tasks]
        print(f"[{exp}] {len(items)} runs", flush=True)
        logs = []
        with ProcessPoolExecutor(max(1, min(a.jobs, len(items))), mp_context=mp.get_context("fork")) as ex:
            for i, r in enumerate(ex.map(job, items, chunksize=1)):
                logs.append(r)
                if i % 20 == 0 or i == len(items) - 1:
                    print(f"[{exp}] {i + 1}/{len(items)}", flush=True)
        pd.DataFrame(logs).to_csv(out / f"memory_{exp}_log.csv", index=False, float_format="%.4f")


def summarize(a):
    root, out = paths.runs_root() / "memory", paths.tables_root()
    rows = summary.task_rows(root, a.jobs)
    rows = rows[rows.parts.str[0] != "episodes_share"]
    for exp, r in rows.groupby(rows.parts.str[0]):
        r = summary.with_conditions(r, me.CONDITIONS[exp])
        if exp == "storeback":
            # per (task, type) pair: mean over the random draws; then the mean over the pairs of each dataset
            pairs = summary.seed_mean(r, ["cause", "added"]).assign(dataset=lambda x: x.task_set.map(me.dataset_of))
            metrics = [m for m in summary.METRICS if m in pairs]
            table = pairs.groupby(["dataset", "added"])[metrics].mean().reset_index()
            table["pairs"] = pairs.groupby(["dataset", "added"]).size().to_numpy()
            # per pair, detection against the number of examples stored back, and the pair's evaluated failures
            fails = r[r.added == "0"].groupby(["task_set", "task", "cause"]).failures.mean().rename("failures")
            types = (pairs.pivot_table(index=["dataset", "task_set", "task", "cause"], columns="added",
                                       values="curve/detected@1.0").reset_index()
                     .merge(fails.reset_index(), on=["task_set", "task", "cause"]).drop(columns="task_set"))
            types.to_csv(out / "memory_storeback_types.csv", index=False, float_format="%.4f")
        else:
            keys = [c for c in me.CONDITIONS[exp] if c != "seed"]
            table = summary.aggregate(summary.seed_mean(r, keys), keys)
        table.to_csv(out / f"memory_{exp}.csv", index=False, float_format="%.4f")
        log = out / "memory_fail_select_log.csv"
        if exp == "fail_select" and log.exists():  # share of evaluated failures whose type kept an example
            cov = pd.read_csv(log).assign(share=lambda x: x.failures_type_covered / x.failures)
            cov = cov[cov.task_set.isin(DATASETS)].groupby(["fraction", "select"]).share.mean().reset_index()
            cov.to_csv(out / "memory_fail_select_coverage.csv", index=False, float_format="%.4f")
            print("[fail_select] share of failures whose type is in memory (development task sets)\n"
                  + cov.round(3).to_string(index=False))
        show = table[table.dataset == "mean"] if (table.dataset == "mean").any() else table
        cols = [c for c in show.columns if c in me.CONDITIONS[exp] + ["dataset"] and c not in ("seed", "task")]
        print(f"[{exp}] failures detected at 1 FA/min\n" + show[cols + ["curve/detected@1.0"]].round(3)
              .to_string(index=False), flush=True)
    print(f"wrote {out}/memory_*.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "summarize"])
    p.add_argument("--exp", nargs="+", default=[e for e in me.EXPERIMENTS], choices=list(me.EXPERIMENTS))
    p.add_argument("--task-sets", nargs="+", default=list(TASK_SETS), choices=list(TASK_SETS))
    p.add_argument("--tasks", nargs="+", help="evaluate only these tasks")
    p.add_argument("--jobs", type=int, default=40)
    a = p.parse_args()
    run(a) if a.cmd == "run" else summarize(a)


if __name__ == "__main__":
    main()
