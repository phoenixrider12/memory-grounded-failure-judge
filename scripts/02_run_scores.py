"""Step 2 (CPU): run every score on every task set under its cross-validation protocol and save the per-window
outputs to $OUTPUT_ROOT/runs/main/<task set>/<method>.{windows,episodes}.parquet.

  python scripts/02_run_scores.py                                    # everything (under an hour on a 48-core machine)
  python scripts/02_run_scores.py --task-sets botfails --methods cmr classifier --tasks domotic_dishTidyUp
                                                                     # one task, two methods (about a minute)

Task sets: vifailback (4 development tasks), vifailback_heldout (17), agibot (5 policy tasks), agibot_industry (5),
botfails (10), robovad (5). Methods: memjudge/methods.py (RND runs on a GPU when there is one). Existing outputs are
kept unless --overwrite.
"""

from memjudge.paths import limit_threads

limit_threads()

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

from memjudge import eval as ev  # noqa: E402
from memjudge import methods, paths  # noqa: E402
from memjudge.data import TASK_SETS, Fold, available_task_sets, folds_for, load_episodes  # noqa: E402

FOLDS: dict = {}


def job(item):
    ts, method, out = item
    t0 = time.perf_counter()
    df = methods.run(methods.METHODS[method][1], FOLDS[ts])
    ev.save_run(df, {e.index: e for f in FOLDS[ts] for e in f.eval}, Path(out) / ts / method)
    return ts, method, time.perf_counter() - t0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task-sets", nargs="+", default=list(TASK_SETS), choices=list(TASK_SETS))
    p.add_argument("--methods", nargs="+", default=list(methods.METHODS), choices=list(methods.METHODS))
    p.add_argument("--tasks", nargs="+", help="evaluate only these tasks (memories still come from the full protocol)")
    p.add_argument("--out", type=Path, default=None, help="default: $OUTPUT_ROOT/runs/main")
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    out = a.out or paths.runs_root() / "main"
    a.task_sets = available_task_sets(a.task_sets)
    for ts in a.task_sets:
        folds = folds_for(ts, load_episodes(ts))
        if a.tasks:
            folds = [Fold(f.memory, [e for e in f.eval if e.task in a.tasks]) for f in folds]
        FOLDS[ts] = folds
        print(f"[{ts}] {sum(len(f.eval) for f in folds)} evaluated episodes, {len(folds)} folds", flush=True)
    items = [(ts, m, str(out)) for ts in a.task_sets for m in a.methods
             if a.overwrite or not Path(f"{out / ts / m}.episodes.parquet").exists()]
    with ProcessPoolExecutor(max(1, min(a.jobs, len(items))), mp_context=mp.get_context("fork")) as ex:
        for ts, m, sec in ex.map(job, items):
            print(f"[done] {ts:20s} {m:20s} {sec:7.0f}s", flush=True)
    print(f"outputs in {out}")


if __name__ == "__main__":
    main()
