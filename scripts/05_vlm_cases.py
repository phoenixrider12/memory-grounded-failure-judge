"""Step 5: build the judge benchmark's case folders (report Sec. 4.1, "Judge benchmark"). Needs the feature bank (for
retrieval) and the raw videos of each dataset (for the images); CPU only, about 30 min per dataset (BotFails).

  python scripts/05_vlm_cases.py --out bench/                     # the paper's 480 moments: 120 per dataset, seed 1

Writes bench/cases/<condition>/<dataset>_case_<i>/ (zeroshot, rag, ragstats) with the judge instructions in
bench/cases/INSTRUCTIONS.md, and the answer key to bench/key.csv. Keep the key OUTSIDE cases/: the judges may only
see cases/ (if they run on another machine, copy only cases/ there).

Note: the stored judgements (results/vlm) were made on cases built before the causal-velocity fix. BotFails and
RoboVAD arm speed then came from a central difference, so for these two datasets the robot-state tables, and in a few
cases the retrieved references, differ slightly from the stored cases (README, "Notes on reproducibility").
"""

from memjudge.paths import limit_threads

limit_threads(8)

import argparse  # noqa: E402
import shutil  # noqa: E402
from pathlib import Path  # noqa: E402

import pandas as pd  # noqa: E402

from memjudge import paths  # noqa: E402
from memjudge.data import DATASETS, folds_for, load_episodes, load_raw_task_set  # noqa: E402
from memjudge.vlm import cases  # noqa: E402

PROMPT = Path(__file__).resolve().parents[1] / "memjudge" / "vlm" / "prompt.md"


def with_videos(episodes, task_set):
    """Bank episodes (features for retrieval) with the video paths of the raw dataset."""
    if task_set.startswith("vifailback"):
        from memjudge.data.vifailback import CAMERAS, ViFailback

        ds = ViFailback(paths.data_root() / "vifailback")
        videos = {e.index: {c: ds.video_path(e.index, c) for c in CAMERAS} for e in episodes}
    else:
        videos = {e.index: e.videos for e in load_raw_task_set(task_set)}
    for e in episodes:
        e.videos = videos[e.index]
    return episodes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=list(DATASETS), help="task sets (the paper: the four main ones)")
    p.add_argument("--n", type=int, nargs=4, default=[40, 20, 30, 30], metavar=("NOW", "EARLY", "RANDOM", "PHASE"))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    keys = []
    for ts in a.datasets:
        eps = with_videos(load_episodes(ts), ts)
        folds = folds_for(ts, eps)
        moments = cases.sample_moments(folds, dict(zip(("now", "early", "random", "phase"), a.n)), seed=a.seed)
        vif = None
        if ts.startswith("vifailback"):
            from memjudge.data.vifailback import ViFailback
            vif = ViFailback(paths.data_root() / "vifailback")
        kind = ts.split("_")[0]
        key = cases.build(moments, folds, eps, kind, a.out / "cases", cases.instructions(eps, kind, vif),
                          seed=a.seed, prefix=f"{ts}_").assign(dataset=ts)
        print(f"[{ts}] {len(key)} cases: {key.stratum.value_counts().to_dict()}", flush=True)
        keys.append(key)
    pd.concat(keys).to_csv(a.out / "key.csv", index=False)
    shutil.copy(PROMPT, a.out / "cases" / "INSTRUCTIONS.md")
    print(f"cases in {a.out / 'cases'}, key in {a.out / 'key.csv'}")


if __name__ == "__main__":
    main()
