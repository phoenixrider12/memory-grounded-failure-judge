"""AgiBot World 2026 (Theme 3, CC BY-NC-SA 4.0) episodes.

Reads chunks extracted by `scripts/00_download.sh agibot` (<DATA_ROOT>/agibot/task_<id>__<source>__<range>/). Per
episode:
  index        global episode id (from meta/info.json h5_path); order = its rank within the task (recording order)
  fail_spans   annotated "Error Frame" segments [start, end)
  events       errors: dicts with start, end, cause (raw annotation), reason (normalized cause, e.g. "empty grip"),
               restorable, comment, subtask (skill + instruction active at the error onset); disturbances
               ("Intervention Frame" = human interference), takeovers, subtasks [(start, end, "skill: instruction")],
               and `ignore` = intervals where an alarm is neither right nor wrong and that are left out of memory:
               disturbances plus human takeovers (some Rollout chunks mark one takeover over the whole episode; those
               are not used)
  signals      state = joint position (14) + gripper position (2), action in the same layout, velocity and effort of
               the 14 joints, wrench = end-effector force/torque (24)
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from memjudge.data.episodes import TaskEpisode, WindowGrid

CAMERAS = ("top_head", "hand_left", "hand_right")
_SYNONYMS = {"empty clip": "empty grip"}


def normalize_cause(cause) -> str:
    """'Operation process issue/Empty grip', 'Operation Issue/Empty Clip', 'Operation process issue - meaningless
    operation' -> 'empty grip' / 'meaningless operation' (the subcategory, lowercased, synonyms merged)."""
    if not cause:
        return "unknown"
    reason = re.split(r"/| - |-", str(cause), maxsplit=1)[-1].strip().lower()
    return _SYNONYMS.get(reason, reason)


def _subtask(segments, frame):
    for seg in segments:
        if seg["start_frame_index"] <= frame < seg["end_frame_index"]:
            return f"{seg['skill']}: {seg['instruction']}"
    return None


def _fields(info, col, prefix):
    return {k[len(prefix) + 1:]: v["indices"] for k, v in info["features"][col]["field_descriptions"].items()}


def _chunk_episodes(root: Path, grid: WindowGrid):
    task, source, _ = root.name.split("__")
    task = task.removeprefix("task_")
    info = json.loads((root / "meta/info.json").read_text())
    st, ac = _fields(info, "observation.state", "state"), _fields(info, "action", "action")
    fps = float(info["fps"])
    for line in (root / "meta/episodes.jsonl").read_text().splitlines():
        meta = json.loads(line)
        ep, n = meta["episode_index"], int(meta["length"])
        key = str(ep)
        gid = int(re.search(r"/(\d+)/proprio_stats\.h5$", info["h5_path"][key]).group(1))
        kf = info["key_frame"].get(key, {})
        marks = kf.get("dual", []) + kf.get("single", [])
        segs = info.get("instruction_segments", {}).get(key, [])
        errors = sorted(({"start": k["start"], "end": k["end"], "cause": k["frame_detail"].get("error_cause"),
                          "reason": normalize_cause(k["frame_detail"].get("error_cause")),
                          "restorable": k["frame_detail"].get("restorable"),
                          "comment": (k["frame_detail"].get("comment") or "").strip() or None,
                          "subtask": _subtask(segs, k["start"])}
                         for k in marks if k["frame_type_name"] == "Error Frame"), key=lambda e: e["start"])
        disturb = sorted((k["start"], k["end"]) for k in marks if k["frame_type_name"] == "Intervention Frame")
        takeover = [(t["start"], t["end"]) for t in info.get("take_over", {}).get(key, [])]
        chunk = ep // info["chunks_size"]
        df = pd.read_parquet(root / info["data_path"].format(episode_chunk=chunk, episode_index=ep),
                             columns=["observation.state", "action"])
        S, A = np.stack(df["observation.state"].to_numpy()), np.stack(df["action"].to_numpy())
        grip = lambda X, f, p: X[:, [f[f"{s}_effector/position"][0] for s in ("left", "right")]]
        signals = {
            "state": np.hstack([S[:, st["joint/position"]], grip(S, st, "state")]),
            "action": np.hstack([A[:, ac["joint/position"]], grip(A, ac, "action")]),
            "velocity": S[:, st["joint/velocity"]], "effort": S[:, st["joint/effort"]], "wrench": S[:, st["end/wrench"]],
        }
        videos = {c: root / info["video_path"].format(episode_chunk=chunk, episode_index=ep,
                                                      video_key=f"observation.images.{c}") for c in CAMERAS}
        causes = Counter(e["reason"] for e in errors)
        real_takeover = sum(b - a for a, b in takeover) < 0.8 * n  # some Rollout chunks mark the whole episode
        ignore = disturb + (takeover if real_takeover else [])
        yield TaskEpisode(
            index=gid, task=task, success=not errors, fps=fps, num_frames=n, avoid_frame=None, correct_frame=None,
            failure_type=causes.most_common(1)[0][0] if causes else None, videos=videos,
            signals={k: v.astype(np.float32) for k, v in signals.items()}, grid=grid, dataset="agibot",
            cameras=CAMERAS, fail_spans=tuple((e["start"], e["end"]) for e in errors),
            events={"source": source, "chunk": root.name, "local_index": ep, "errors": errors,
                    "instruction": (meta.get("tasks") or [None])[0],
                    "subtasks": [(g["start_frame_index"], g["end_frame_index"], f"{g['skill']}: {g['instruction']}")
                                 for g in segs],
                    "disturbances": disturb, "takeovers": takeover if real_takeover else [], "ignore": sorted(ignore)},
        )


def load_agibot_episodes(root: Path, tasks=None, sources=None, grid: WindowGrid = WindowGrid()):
    """All episodes of the extracted chunks (optionally only some task ids / sources), with recording order set."""
    out = []
    for info in sorted(Path(root).glob("task_*/meta/info.json")):
        chunk = info.parents[1]
        task, source, _ = chunk.name.split("__")
        if (tasks and task.removeprefix("task_") not in tasks) or (sources and source not in sources):
            continue
        out += [e for e in _chunk_episodes(chunk, grid) if len(e.end_frames)]
    for task in {e.task for e in out}:
        for rank, e in enumerate(sorted((e for e in out if e.task == task), key=lambda e: e.index)):
            e.order = rank
    return sorted(out, key=lambda e: (e.task, e.index))
