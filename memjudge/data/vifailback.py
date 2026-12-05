"""ViFailback (https://huggingface.co/datasets/sii-rhos-ai/vifailback-dataset-lerobot), LeRobot v2.1 layout.

Real-world ALOHA dual-arm rollouts, 3 cameras. A failed episode has an avoid keyframe (the failure onset) and a
correct keyframe (the last moment the failure is still correctable); its failure span runs from the onset to the end
of the episode. Read with pandas (no `lerobot` dependency).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from memjudge.data.episodes import TaskEpisode, WindowGrid

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")
DEV_TASKS = (  # the 4 development tasks every setting was chosen on
    "stack_three_color_cubes_ep1",
    "drag_basket_place_cube_ep1",
    "pick_marker_transfer_place_plate_ep1",
    "open_lid_put_spoon_ep2",
)
MIN_FAILURES = 100  # held-out tasks: every other task with at least this many failures with an avoid keyframe
SIGNALS = {"observation.state": "state", "observation.velocity": "velocity", "observation.effort": "effort",
           "action": "action"}


class ViFailback:
    """Annotations, video paths and per-frame signals of the raw dataset."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps = float(self.info["fps"])
        lines = (self.root / "meta/vifailback_annotations.jsonl").read_text().splitlines()
        self.annotations = {a["episode_index"]: a for a in map(json.loads, filter(str.strip, lines))}

    def _path(self, template: str, index: int, **kw) -> Path:
        chunk = index // self.info["chunks_size"]
        return self.root / self.info[template].format(episode_chunk=chunk, episode_index=index, **kw)

    def video_path(self, index: int, camera: str) -> Path:
        return self._path("video_path", index, video_key=f"observation.images.{camera}")

    def signals(self, index: int) -> dict[str, np.ndarray]:
        df = pd.read_parquet(self._path("data_path", index), columns=list(SIGNALS))
        return {short: np.stack(df[col].to_numpy()).astype(np.float32) for col, short in SIGNALS.items()}

    def instruction(self, index: int) -> str:
        return self.annotations[index]["annotation"]["task"]


def select_tasks(spec, ds: ViFailback) -> tuple:
    """dev = the 4 development tasks; heldout = every other task with >= MIN_FAILURES failures; eval = dev + heldout;
    all = every task; anything else is a list of task names."""
    spec = [spec] if isinstance(spec, str) else list(spec)
    if spec == ["dev"]:
        return DEV_TASKS
    if spec in (["heldout"], ["eval"], ["all"]):
        n = {}
        for a in ds.annotations.values():
            n.setdefault(a["source_task"], 0)
            n[a["source_task"]] += a["episode_success"] != "success" and bool(a["avoid_keyframe_indices"])
        if spec == ["all"]:
            return tuple(sorted(n))
        held = tuple(sorted(t for t, c in n.items() if c >= MIN_FAILURES and t not in DEV_TASKS))
        return held if spec == ["heldout"] else DEV_TASKS + held
    return tuple(spec)


def load_vifailback_episodes(root: Path, tasks=("dev",), grid: WindowGrid = WindowGrid()) -> list[TaskEpisode]:
    """Every episode of `tasks` that has all cameras and at least one window; failures need an avoid keyframe."""
    ds = ViFailback(root)
    keep = select_tasks(tasks, ds)
    out = []
    for idx, a in sorted(ds.annotations.items()):
        if a["source_task"] not in keep:
            continue
        videos = {c: ds.video_path(idx, c) for c in CAMERAS}
        if not all(p.exists() for p in videos.values()):
            continue
        if not len(grid.ends(int(a["num_frames"]), ds.fps)):  # shorter than the first window
            continue
        success = a["episode_success"] == "success"
        if not success and not a["avoid_keyframe_indices"]:
            continue
        out.append(TaskEpisode(
            index=idx, task=a["source_task"], success=success, fps=ds.fps, num_frames=int(a["num_frames"]),
            avoid_frame=None if success else int(a["avoid_keyframe_indices"][0]),
            correct_frame=None if success else int(a["correct_keyframe_indices"][0]),
            failure_type=None if success else a["annotation"].get("failure_type"), videos=videos,
            signals=ds.signals(idx), grid=grid, dataset="vifailback", cameras=CAMERAS,
        ))
    return out
