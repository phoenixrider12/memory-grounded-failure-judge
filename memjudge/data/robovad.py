"""RoboVAD (Zenodo record 22754659, CC BY-NC-ND 4.0: non-commercial use, no redistribution of derived data) episodes.

SO-ARM101 (6 joints incl. gripper), two 1080p cameras (left, right) at 30 fps, ~10 s episodes, 5 tasks
(h_pickandplace, h_pickandplace_multi, h_stackcubes, h_pour_rice, h_rings_on_peg). annotations.json lists each
anomalous episode's intervals [start, end) with a type (object_drop, failed_grasp, collision, placement_failure,
object_not_dropped), severity and visibility; normal episodes are absent. splits/ holds the official train /
validation / test lists (train and validation are mostly normal; pour_rice and rings_on_peg appear only in test).

Per episode: fail_spans = anomaly intervals, events = errors (start, end, reason = type, severity, visibility) and
the official split; order = the episode number (recording order within the task).
"""

from __future__ import annotations

import dataclasses
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from memjudge.data.episodes import TaskEpisode, WindowGrid
from memjudge.data.splits import Fold, block_folds
from memjudge.features.proprio import backward_velocity

CAMERAS = ("left", "right")
FPS = 30.0
GRID = WindowGrid(length_s=1.0, stride_s=0.25, first_s=0.5)  # anomalies last ~0.6 s (median)
TYPES = ("object_drop", "failed_grasp", "collision", "placement_failure")  # object_not_dropped: 46 spans, skipped


def task_of(name: str) -> str:
    return re.sub(r"_ep\d+$", "", name)


def load_robovad_episodes(root: Path, tasks=None, grid: WindowGrid = GRID) -> list[TaskEpisode]:
    root = Path(root)
    ann = json.loads((root / "annotations.json").read_text())
    split = {n: s for s in ("train", "validation", "test")
             for n in pd.read_csv(root / "splits" / f"{s}.csv").episode_name}
    out = []
    for i, name in enumerate(sorted(split, key=lambda n: (task_of(n), int(n.rsplit("ep", 1)[1])))):
        task = task_of(name)
        if tasks and task not in tasks:
            continue
        df = pd.read_parquet(root / "proprioception" / f"{name}.parquet", columns=["observation.state", "action"])
        S, A = (np.stack(df[c].to_numpy()).astype(np.float32) for c in ("observation.state", "action"))
        n = len(S)
        errors = sorted(({"start": g["start_frame"], "end": g["end_frame"], "reason": g["type"],
                          "severity": g["categories"]["severity"], "visibility": g["categories"]["visibility"]}
                         for g in ann.get(name, [])), key=lambda e: e["start"])
        causes = Counter(e["reason"] for e in errors)
        ep = TaskEpisode(
            index=i, task=task, success=not errors, fps=FPS, num_frames=n, avoid_frame=None, correct_frame=None,
            failure_type=causes.most_common(1)[0][0] if causes else None,
            videos={c: root / "videos" / f"{name}_{c}.mp4" for c in CAMERAS},
            signals={"state": S, "action": A, "velocity": backward_velocity(S, FPS),
                     "effort": np.zeros((n, 0), np.float32)},
            grid=grid, dataset="robovad", cameras=CAMERAS, order=int(name.rsplit("ep", 1)[1]),
            fail_spans=tuple((e["start"], e["end"]) for e in errors),
            events={"name": name, "split": split[name], "errors": errors})
        if len(ep.end_frames):
            out.append(ep)
    return out


def experience_folds(eps) -> list[Fold]:
    """The RoboVAD protocol: the official train + validation episodes are always in memory, and the test episodes are
    cut into recording-block folds (4 folds) whose memory adds the test episodes of the other folds. The two tasks
    without train / validation data (pour_rice, rings_on_peg) retrieve from the other tasks' official episodes."""
    test = [e for e in eps if e.events["split"] == "test"]
    dev = [e for e in eps if e.events["split"] != "test"]
    unseen = sorted({e.task for e in test} - {e.task for e in dev})
    transfer = [dataclasses.replace(e, task=t) for t in unseen for e in dev]  # cross-task memory for unseen tasks
    return [Fold(dev + transfer + f.memory, f.eval) for f in block_folds(test, k=4)]


def type_folds(eps, held: str, seen: bool, guard_s: float = 2.0, post_s: float = 1.0) -> list[Fold]:
    """Does experience of a failure type matter? Evaluated: test episodes with at least one `held` anomaly, scored on
    those spans only (the episode's other anomalies, widened by the evaluation's guard margins, become ignored
    intervals). Memory as in experience_folds; with seen=False every memory episode containing a `held` anomaly is
    removed, so that failure type has never been experienced."""
    has = lambda e: any(x["reason"] == held for x in e.events["errors"])
    pre, post = round(guard_s * FPS), round(post_s * FPS)
    folds = []
    for f in experience_folds(eps):
        ev = [e for e in f.eval if has(e)]
        if not ev:
            continue
        mem = [e for e in f.memory if seen or not has(e)]
        ev = [dataclasses.replace(e, fail_spans=tuple((x["start"], x["end"]) for x in e.events["errors"]
                                                       if x["reason"] == held),
                                  events={**e.events, "ignore": [(x["start"] - pre, x["end"] + post)
                                                                 for x in e.events["errors"] if x["reason"] != held]})
              for e in ev]
        folds.append(Fold(mem, ev))
    return folds
