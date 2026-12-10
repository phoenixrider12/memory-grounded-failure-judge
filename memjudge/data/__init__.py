"""The four datasets, their task sets and evaluation protocols.

A task set is the unit every experiment runs on. ViFailback and AgiBot World have a development set (settings were
chosen on these tasks) and a held-out set that was run once with the frozen settings; at analysis time the two are
pooled into one dataset. Episodes come from the feature bank (FEATURE_ROOT) for every score, and from the raw data
(DATA_ROOT) only for feature extraction, bank export and the VLM case images.
"""

from __future__ import annotations

from pathlib import Path

from memjudge import paths
from memjudge.data.episodes import TaskEpisode
from memjudge.data.splits import Fold, block_folds, type_folds

TASK_SETS = {  # task set -> (dataset, tasks; None = every task)
    "vifailback": ("vifailback", "dev"),
    "vifailback_heldout": ("vifailback", "heldout"),
    "agibot": ("agibot", ("12192", "12228", "6687", "6688", "7093")),
    "agibot_industry": ("agibot", ("6671", "6673", "6674", "6809", "6767")),
    "botfails": ("botfails", None),
    "robovad": ("robovad", None),
}
DATASETS = ("vifailback", "agibot", "botfails", "robovad")
DATASET_OF = {ts: ds for ts, (ds, _) in TASK_SETS.items()}


def available_task_sets(task_sets=None) -> list[str]:
    """The given task sets (default: all) whose dataset has a feature bank under FEATURE_ROOT. The shared bank leaves
    out RoboVAD, whose license (CC BY-NC-ND 4.0) forbids redistributing derived data: until its features are computed
    with step 1, its task sets are skipped with a note."""
    keep, missing = [], set()
    for ts in (task_sets or TASK_SETS):
        if (paths.feature_root() / DATASET_OF[ts]).is_dir():
            keep.append(ts)
        else:
            missing.add(DATASET_OF[ts])
    for ds in sorted(missing):
        print(f"skipping {ds}: no features in {paths.feature_root() / ds} (README, \"Data\": RoboVAD features are "
              f"not shared and must be computed with step 1)", flush=True)
    return keep
RAW_DIRS = {"vifailback": "vifailback", "agibot": "agibot", "botfails": "botfails/BotFails",
            "robovad": "robovad/RoboVAD"}
SOURCES = {
    "vifailback": {"name": "ViFailback", "url": "https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot"},
    "agibot": {"name": "AgiBot World 2026 (Theme 3)", "url": "https://huggingface.co/datasets/agibot-world/AgiBotWorld2026",
               "license": "CC BY-NC-SA 4.0"},
    "botfails": {"name": "BotFails", "url": "https://huggingface.co/datasets/kantine/BotFails", "license": "Apache-2.0"},
    "robovad": {"name": "RoboVAD", "url": "https://zenodo.org/records/22754659", "license": "CC BY-NC-ND 4.0"},
}


def _bank_tasks(path: Path, dataset: str, tasks):
    import json

    if tasks is None:
        return None
    if dataset == "vifailback":  # named selections (dev / heldout / eval) are stored in the bank
        named = json.loads((path / "meta.json").read_text())["task_sets"]
        spec = [tasks] if isinstance(tasks, str) else list(tasks)
        return [n for t in spec for n in named.get(t, [t])]
    return list(tasks)


def load_episodes(task_set: str, bank_root: Path | None = None) -> list[TaskEpisode]:
    """Episodes of a task set from the feature bank, features preloaded."""
    from memjudge.data.bank import load_bank

    dataset, tasks = TASK_SETS[task_set]
    path = Path(bank_root or paths.feature_root()) / dataset
    if not (path / "meta.json").exists():
        raise FileNotFoundError(f"no feature bank at {path}: set FEATURE_ROOT (README, 'Data')")
    return load_bank(path, tasks=_bank_tasks(path, dataset, tasks)).task_episodes()


def load_raw_episodes(dataset: str, tasks=None, root: Path | None = None) -> list[TaskEpisode]:
    """Episodes from the raw dataset (videos and signals) under DATA_ROOT. tasks: ViFailback selection (dev | heldout
    | eval | all | names), AgiBot task ids, BotFails / RoboVAD task names; None = the dataset's default (ViFailback:
    dev, the others: every task)."""
    root = Path(root or paths.data_root()) / RAW_DIRS[dataset]
    if dataset == "vifailback":
        from memjudge.data.vifailback import load_vifailback_episodes
        return load_vifailback_episodes(root, tasks or ("dev",))
    tasks = None if tasks in (None, "all", ["all"]) else list(tasks)
    if dataset == "agibot":
        from memjudge.data.agibot import load_agibot_episodes
        return load_agibot_episodes(root, tasks)
    if dataset == "botfails":
        from memjudge.data.botfails import load_botfails_episodes
        return load_botfails_episodes(root, tasks)
    from memjudge.data.robovad import load_robovad_episodes
    return load_robovad_episodes(root, tasks)


def load_raw_task_set(task_set: str) -> list[TaskEpisode]:
    dataset, tasks = TASK_SETS[task_set]
    return load_raw_episodes(dataset, tasks)


def folds_for(task_set: str, episodes) -> list[Fold]:
    """The evaluation protocol of a task set: BotFails "seen" type folds, the RoboVAD experience folds, recording-block
    folds elsewhere."""
    dataset = DATASET_OF[task_set]
    if dataset == "botfails":
        return type_folds(episodes, "seen")
    if dataset == "robovad":
        from memjudge.data.robovad import experience_folds
        return experience_folds(episodes)
    return block_folds(episodes)
