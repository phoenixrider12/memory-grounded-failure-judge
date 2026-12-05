"""BotFails (kantine/BotFails on Hugging Face, Apache-2.0) episodes.

SO-100 arm (6 joints incl. gripper), teleoperated, 10 tasks, 2 RGB cameras at 30 fps, LeRobot v2.0 format:
  normal_train/<task>_expert   nominal demonstrations (10-20 per task)
  test/<task>_anomaly          10-20 episodes per task: some nominal, the rest with one anomaly each
  labels/<task>_anomaly        one CSV per test episode, one 0/1 row per frame (1 from the anomaly onset to the end)

Each test task's description lists its episode ranges per anomaly type (e.g. "0:4 expert test samples, 5:9 storing
the dishes the wrong way, 10:14 dropping dishes"); ANOMALY_TYPES transcribes them. Where the description does not
give ranges (screws, hatch & probe) the types are assumed to follow in the listed order, 5 episodes each; Robothon
buttons mixes two types without ranges. An episode is a failure iff its label CSV has a 1; its type comes from the
range it falls in ("unknown" if that range is nominal). Test episodes without a label file are skipped.

Failure episodes: avoid_frame = onset; correct_frame = onset + CORRECT_S (the episode-level "still correctable" limit).
Recording order (TaskEpisode.order): training demos first, then test episodes in index order. `events` holds the
split ("train" / "test"), the type group and the task instruction.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from memjudge.data.episodes import TaskEpisode, WindowGrid
from memjudge.features.proprio import backward_velocity

CAMERAS = ("logitech_1", "logitech_2")
CORRECT_S = 2.5  # no correct keyframe: an alarm counts as on time up to 2.5 s after onset (ViFailback's median)
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")

ANOMALY_TYPES = {  # task -> [(first, last, type)] over test episode indices; None = nominal
    "domotic_dishTidyUp": [(0, 4, None), (5, 9, "wrong storing"), (10, 14, "drop")],
    "domotic_groceriesSorting": [(0, 4, None), (5, 9, "wrong box")],
    "domotic_makingCoffee": [(0, 4, None), (5, 9, "pour on table"), (10, 14, "missing container")],
    "domotic_pouringCoffee": [(0, 4, "pour on the side"), (5, 9, "pour next to cup"), (10, 14, "spill"),
                              (15, 19, None)],
    "domotic_setTheTable": [(0, 4, None), (5, 9, "wrong placement"), (10, 14, "drop")],
    "domotic_vegetablesAndFruitsSorting": [(0, 4, None), (5, 19, "wrong box")],
    "industrial_robothon_buttons": [(0, 9, "slider or button order")],
    "industrial_robothon_hatchAndProbe": [(0, 4, "hatch left open"), (5, 9, "wrong hole"), (10, 14, "wrong plug")],
    "industrial_screws_sorting": [(0, 4, "wrong plate"), (5, 9, "drop")],
    "industrial_soldering": [(0, 4, None), (5, 9, "iron off its base"), (10, 14, "hand in the way")],
}


def _type_group(task, idx):
    for g, (a, b, name) in enumerate(ANOMALY_TYPES[task]):
        if a <= idx <= b:
            return g, name
    return -1, None


def _episodes(folder: Path, task: str, split: str, labels: Path | None, grid: WindowGrid):
    info = json.loads((folder / "meta/info.json").read_text())
    instr = json.loads((folder / "meta/tasks.jsonl").read_text().splitlines()[0])["task"]
    fps = float(info["fps"])
    for line in (folder / "meta/episodes.jsonl").read_text().splitlines():
        meta = json.loads(line)
        i = meta["episode_index"]
        chunk = i // info["chunks_size"]
        df = pd.read_parquet(folder / info["data_path"].format(episode_chunk=chunk, episode_index=i),
                             columns=["observation.state", "action"])
        S, A = (np.stack(df[c].to_numpy()).astype(np.float32) for c in ("observation.state", "action"))
        n = len(S)
        onset, group, ftype = None, -1, None
        if labels is not None:
            lab = labels / f"episode_{i:06d}_labels.csv"
            if not lab.exists():  # setTheTable test episode 7 has no label file
                continue
            y = pd.read_csv(lab, header=None)[0].to_numpy()[:n]
            group, ftype = _type_group(task, i)
            if y.any():
                onset = int(np.argmax(y > 0))
                ftype = ftype or "unknown"
            else:
                ftype = None
        vel = backward_velocity(S, fps)  # causal: no frame after t
        yield dict(local=i, n=n, fps=fps, onset=onset, ftype=ftype, group=group, instr=instr, split=split,
                   signals={"state": S, "action": A, "velocity": vel, "effort": np.zeros((n, 0), np.float32)},
                   videos={c: folder / info["video_path"].format(episode_chunk=chunk, episode_index=i,
                                                                 video_key=f"observation.images.{c}")
                           for c in CAMERAS})


def load_botfails_episodes(root: Path, tasks=None, grid: WindowGrid = WindowGrid()):
    root = Path(root)
    out, index = [], 0
    for task in sorted(ANOMALY_TYPES):
        if tasks and task not in tasks:
            continue
        parts = [(root / "normal_train" / f"{task}_expert", "train", None),
                 (root / "test" / f"{task}_anomaly", "test", root / "labels" / f"{task}_anomaly")]
        order = 0
        for folder, split, labels in parts:
            for d in _episodes(folder, task, split, labels, grid):
                ep = TaskEpisode(
                    index=index, task=task, success=d["onset"] is None, fps=d["fps"], num_frames=d["n"],
                    avoid_frame=d["onset"], correct_frame=None if d["onset"] is None else
                    min(d["n"] - 1, d["onset"] + round(CORRECT_S * d["fps"])),
                    failure_type=d["ftype"], videos=d["videos"], signals=d["signals"], grid=grid,
                    dataset="botfails", cameras=CAMERAS, order=order,
                    events={"split": split, "local_index": d["local"], "type_group": d["group"],
                            "instruction": d["instr"]})
                index, order = index + 1, order + 1
                if len(ep.end_frames):
                    out.append(ep)
    return out
