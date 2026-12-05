"""Feature bank: every episode's per-window V-JEPA 2 features, labels, annotations and per-frame proprioception as a
folder of parquet files, so every score can be computed without videos or GPUs. One folder per dataset; the format is
documented in BANK.md (copied into every bank folder).

    from memjudge.data.bank import load_bank
    bank = load_bank("features/botfails")
    bank.features["vjepa2"]            # (n_windows, n_cameras, 1024) float16, rows = bank.windows
    episodes = bank.task_episodes()    # TaskEpisode objects, identical to the raw loaders'
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from memjudge.data.episodes import TaskEpisode, WindowGrid
from memjudge.data.splits import block_folds
from memjudge.features import proprio, video

VERSION = 2
FORMAT_DOC = Path(__file__).with_name("BANK.md")
# bank name -> (feature-cache name, model, frames per window, values per camera)
ENCODERS = {"vjepa2": (video.VJEPA2.name, video.VJEPA2.model_id, video.VJEPA2.frames, "1024 (mean of patch tokens)")}
FOLDS = dict(k=4, block=10, buffer=3, seed=0)
# BotFails and RoboVAD record no joint velocities; the published banks derived them with a central difference (one
# frame after t), so they are recomputed causally on load (a no-op for banks exported by this code).
DERIVED_VELOCITY = ("botfails", "robovad")


# ----------------------------------------------------------------------------------------------------- export

def _fixed_list(x: np.ndarray, dtype):
    x = np.ascontiguousarray(x.reshape(len(x), -1))
    return pa.FixedSizeListArray.from_arrays(pa.array(x.ravel(), type=dtype), x.shape[1])


def _plain(x):
    """JSON-safe copy of episode annotations (tuples -> lists, numpy scalars -> python)."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def export_bank(episodes, out, dataset: str, feat_cache: Path, source: dict | None = None,
                task_sets: dict | None = None, log=print):
    """Write one dataset's bank from the extracted features in `feat_cache`. `source`: name / url / license of the
    original data (goes to meta.json); `task_sets`: named task lists (ViFailback dev / heldout / eval)."""
    out = Path(out)
    (out / "features").mkdir(parents=True, exist_ok=True)
    episodes = sorted(episodes, key=lambda e: e.index)
    fold_of = {e.index: f for f, fold in enumerate(block_folds(episodes, **FOLDS)) for e in fold.eval}
    cameras, grid = tuple(episodes[0].cameras), episodes[0].grid
    assert all(tuple(e.cameras) == cameras and e.grid == grid for e in episodes), "one camera set / grid per bank"

    rows, start = [], 0
    for e in episodes:
        rows.append({
            "episode": e.index, "task": e.task, "success": e.success, "fps": e.fps, "num_frames": e.num_frames,
            "duration_s": e.num_frames / e.fps, "order": e.rec, "failure_type": e.failure_type,
            "avoid_frame": e.avoid_frame, "correct_frame": e.correct_frame,
            "fail_start": [int(a) for a, _ in e.spans], "fail_end": [int(b) for _, b in e.spans],
            "explicit_spans": e.fail_spans is not None, "events": json.dumps(_plain(e.events)),
            "fold": fold_of[e.index], "window_start": start, "n_windows": len(e.t),
        })
        start += len(e.t)
    pd.DataFrame(rows).astype({"avoid_frame": "Int64", "correct_frame": "Int64"}).to_parquet(
        out / "episodes.parquet", index=False)

    win = pd.DataFrame({
        "window_id": np.arange(start, dtype=np.int32),
        "episode": np.concatenate([np.full(len(e.t), e.index, np.int32) for e in episodes]),
        "pos": np.concatenate([np.arange(len(e.t), dtype=np.int16) for e in episodes]),
        "t_s": np.concatenate([e.t for e in episodes]).astype(np.float32),
        "start_frame": np.concatenate([[e.grid.start(f, e.fps) for f in e.end_frames] for e in episodes]).astype(np.int32),
        "end_frame": np.concatenate([e.end_frames for e in episodes]).astype(np.int32),
        "y": np.concatenate([e.y for e in episodes]).astype(np.int8),
        "ttf_s": np.concatenate([np.where(np.isinf(e.ttf), np.nan, e.ttf) for e in episodes]).astype(np.float32),
    })
    win.to_parquet(out / "windows.parquet", index=False)
    log(f"[bank:{dataset}] {len(episodes)} episodes, {len(win)} windows")

    for name, (src, *_) in ENCODERS.items():
        cols = {"window_id": win.window_id.to_numpy()}
        for cam in cameras:
            x = np.concatenate([np.load(video.cache_path(feat_cache, src, e, cam)) for e in episodes])
            assert len(x) == len(win), (name, cam, x.shape)
            cols[cam] = _fixed_list(x.astype(np.float16), pa.float16())
        pq.write_table(pa.table(cols), out / "features" / f"{name}.parquet", row_group_size=8192)

    names = proprio.feature_names(dataset=dataset)
    P = np.concatenate([proprio.window_features(e) for e in episodes]).astype(np.float32)
    pd.concat([win[["window_id"]], pd.DataFrame(P, columns=names)], axis=1).to_parquet(
        out / "proprio_windows.parquet", index=False)

    signals = {s: int(np.asarray(v).shape[1]) for s, v in episodes[0].signals.items()}
    n = [len(e.signals["state"]) for e in episodes]
    frames = {"episode": np.repeat([e.index for e in episodes], n).astype(np.int32),
              "frame": np.concatenate([np.arange(k, dtype=np.int32) for k in n])}
    for s, d in signals.items():
        if d:  # zero-width signals (e.g. SO-100 effort) are recreated on load
            frames[s] = _fixed_list(np.concatenate([e.signals[s] for e in episodes]).astype(np.float32), pa.float32())
    pq.write_table(pa.table(frames), out / "frames.parquet", row_group_size=65536)

    meta = {
        "version": VERSION, "dataset": dataset, "source": source or {}, "cameras": list(cameras),
        "window": {"length_s": grid.length_s, "stride_s": grid.stride_s, "first_end_s": grid.first_s},
        "encoders": {k: {"model": v[1], "frames_per_window": v[2], "values_per_camera": v[3]}
                     for k, v in ENCODERS.items()},
        "signals": signals, "proprio_windows": names, "folds": FOLDS, "task_sets": task_sets or {},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    shutil.copy(FORMAT_DOC, out / "README.md")
    log(f"[bank:{dataset}] written to {out}")


# ------------------------------------------------------------------------------------------------------- load

def _read_fixed(table, column, width):
    arr = table.column(column).combine_chunks()
    return arr.flatten().to_numpy(zero_copy_only=False).reshape(len(arr), width)


@dataclass
class Bank:
    meta: dict
    episodes: pd.DataFrame  # one row per episode, index = episode
    windows: pd.DataFrame  # one row per window; row i of every feature array is windows.iloc[i]
    features: dict = field(repr=False)  # encoder -> (n_windows, n_cameras, D)
    frames: pd.DataFrame = field(repr=False)  # per-frame signals, one row per (episode, frame)

    def task_episodes(self) -> list[TaskEpisode]:
        """TaskEpisode objects carrying their bank features, usable by every score as is."""
        w, m = self.meta["window"], self.meta
        grid = WindowGrid(w["length_s"], w["stride_s"], w["first_end_s"])
        by_ep = dict(tuple(self.frames.groupby("episode", sort=False)))
        row_of = pd.Series(np.arange(len(self.windows)), index=self.windows.window_id.to_numpy())
        out = []
        for e, r in self.episodes.iterrows():
            start = int(row_of[r.window_start])
            rows, fr = slice(start, start + r.n_windows), by_ep[e]
            sig = {s: (np.stack(fr[s].to_numpy()) if d else np.zeros((len(fr), 0), np.float32))
                   for s, d in m["signals"].items()}
            if m["dataset"] in DERIVED_VELOCITY:
                sig["velocity"] = proprio.backward_velocity(sig["state"], float(r.fps))
            ep = TaskEpisode(
                index=int(e), task=r.task, success=bool(r.success), fps=float(r.fps), num_frames=int(r.num_frames),
                avoid_frame=None if pd.isna(r.avoid_frame) else int(r.avoid_frame),
                correct_frame=None if pd.isna(r.correct_frame) else int(r.correct_frame),
                failure_type=r.failure_type, videos={}, signals=sig, grid=grid, dataset=m["dataset"],
                cameras=tuple(m["cameras"]), order=int(r.order),
                fail_spans=tuple(zip(map(int, r.fail_start), map(int, r.fail_end))) if r.explicit_spans else None,
                events=json.loads(r.events),
                features={(ENCODERS[k][0], c): x[rows, i] for k, x in self.features.items()
                          for i, c in enumerate(m["cameras"])},
            )
            assert len(ep.t) == r.n_windows, f"window grid mismatch for episode {e}"
            out.append(ep)
        return out


def load_bank(path, tasks=None) -> Bank:
    """Load one dataset's bank folder; `tasks` keeps only those tasks."""
    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    assert meta.get("version") == VERSION, f"{path}: bank format version {meta.get('version')}, code expects {VERSION}"
    eps = pd.read_parquet(path / "episodes.parquet").set_index("episode")
    win = pd.read_parquet(path / "windows.parquet")
    keep = np.ones(len(win), bool)
    if tasks is not None:
        eps = eps[eps.task.isin(tasks)]
        keep = win.episode.isin(eps.index).to_numpy()
    feats = {}
    for name in ENCODERS:
        t = pq.read_table(path / "features" / f"{name}.parquet")
        width = t.schema.field(meta["cameras"][0]).type.list_size
        feats[name] = np.stack([_read_fixed(t, c, width)[keep] for c in meta["cameras"]], 1)
    win = win[keep].reset_index(drop=True)
    flt = [("episode", "in", eps.index.tolist())] if tasks is not None else None
    return Bank(meta, eps, win, feats, pd.read_parquet(path / "frames.parquet", filters=flt))
