"""Step 1 (optional, GPU): V-JEPA 2 features from the raw videos, then the feature bank every later step reads.
Skip this step when you have the published feature bank (scripts/00_download.sh features).

  extract  encode every window of every camera (hours per dataset on one GPU; --shard i/n splits the episodes over
           GPUs or machines); features go to $FEATURE_CACHE
             python scripts/01_extract_features.py extract --dataset botfails --device cuda:0
  export   write the bank of a dataset to $FEATURE_ROOT/<dataset> (CPU; needs every episode extracted)
             python scripts/01_extract_features.py export --dataset botfails
"""

from __future__ import annotations

import argparse
import time

from memjudge import paths
from memjudge.data import SOURCES, load_raw_episodes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["extract", "export"])
    p.add_argument("--dataset", choices=list(SOURCES), required=True)
    p.add_argument("--tasks", nargs="+", help="extract only these tasks (ViFailback: dev | heldout | eval | names)")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch", type=int, default=32, help="windows per forward pass")
    p.add_argument("--workers", type=int, default=12, help="video decoding processes")
    p.add_argument("--shard", default="0/1", help="i/n: extract episodes whose index %% n == i")
    a = p.parse_args()
    t0 = time.perf_counter()
    if a.cmd == "extract":
        from memjudge.features import video

        i, n = map(int, a.shard.split("/"))
        tasks = a.tasks or (["all"] if a.dataset == "vifailback" else None)
        episodes = [e for e in load_raw_episodes(a.dataset, tasks) if e.index % n == i]
        print(f"[data] {len(episodes)} episodes in {time.perf_counter() - t0:.0f}s", flush=True)
        video.extract(video.VJEPA2(a.device), episodes, paths.feature_cache(), batch=a.batch, workers=a.workers,
                      log=lambda m: print(m, flush=True))
    else:
        from memjudge.data.bank import export_bank
        from memjudge.data.vifailback import ViFailback, select_tasks

        episodes = load_raw_episodes(a.dataset, ["all"] if a.dataset == "vifailback" else None)
        sets = None
        if a.dataset == "vifailback":  # named task sets, so the bank can select them without the raw dataset
            ds = ViFailback(paths.data_root() / "vifailback")
            sets = {k: list(select_tasks([k], ds)) for k in ("dev", "heldout", "eval")}
        export_bank(episodes, paths.feature_root() / a.dataset, a.dataset, paths.feature_cache(),
                    source=SOURCES[a.dataset], task_sets=sets, log=lambda m: print(m, flush=True))
    print(f"[done] {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
