"""Hand-built proprioceptive window features (no learning). All are causal: they use frames inside the window only.

  pose      positions at the window end (joints, grippers)
  vel       mean joint velocity over the window
  effort    effort at the end and mean over the window (ViFailback: grippers only, the other joints read 0)
  delta     position change across the window
  track     |commanded - measured| position at the end and mean over the window (rises when blocked / slipping)
  wrench    end-effector force/torque at the end and mean over the window (AgiBot only)

BotFails and RoboVAD record no velocities: they are derived from the state with a backward (causal) difference.

Per-frame inputs (TaskEpisode.signals): state and action (same layout), velocity, effort, and wrench when available.
The layout of each dataset is a ProprioSpec.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memjudge.data.episodes import TaskEpisode

JOINTS = tuple(f"{arm}_{j}" for arm in ("left", "right") for j in
               ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper"))
GROUPS = ("pose", "vel", "effort", "delta", "track")


@dataclass(frozen=True)
class ProprioSpec:
    state: tuple  # names of state (and action) dims
    velocity: tuple
    effort: tuple  # names of the effort dims used
    effort_idx: tuple  # their indices in signals["effort"]
    wrench: tuple = ()
    groups: tuple = GROUPS  # default groups


_SO100 = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
_AGI_JOINTS = tuple(f"{arm}_joint{j}" for arm in ("left", "right") for j in range(1, 8))
SPECS = {
    "vifailback": ProprioSpec(JOINTS, JOINTS, ("left_gripper", "right_gripper"), (6, 13)),
    "agibot": ProprioSpec(_AGI_JOINTS + ("left_gripper", "right_gripper"), _AGI_JOINTS, _AGI_JOINTS, tuple(range(14)),
                          wrench=tuple(f"{arm}_{q}{i}" for arm in ("left", "right") for q in ("f", "t", "fr", "tr")
                                       for i in "xyz"),
                          groups=GROUPS + ("wrench",)),
    "botfails": ProprioSpec(_SO100, _SO100, (), (), groups=("pose", "vel", "delta", "track")),
    "robovad": ProprioSpec(_SO100, _SO100, (), (), groups=("pose", "vel", "delta", "track")),
}


def feature_names(groups=None, dataset="vifailback") -> list[str]:
    """Column names matching window_features(), e.g. pose.left_elbow, effort.right_gripper.mean, track.left_waist.end"""
    sp = SPECS[dataset]
    names = {
        "pose": [f"pose.{j}" for j in sp.state],
        "vel": [f"vel.{j}" for j in sp.velocity],
        "effort": [f"effort.{j}.{w}" for w in ("end", "mean") for j in sp.effort],
        "delta": [f"delta.{j}" for j in sp.state],
        "track": [f"track.{j}.{w}" for w in ("end", "mean") for j in sp.state],
        "wrench": [f"wrench.{j}.{w}" for w in ("end", "mean") for j in sp.wrench],
    }
    return [n for g in (groups or sp.groups) for n in names[g]]


def backward_velocity(state: np.ndarray, fps: float) -> np.ndarray:
    """Causal per-frame velocity of datasets without recorded velocities (BotFails, RoboVAD):
    v[t] = (s[t] - s[t-1]) * fps, v[0] = 0 (a central difference would use frame t + 1)."""
    v = np.zeros_like(state, dtype=np.float32)
    v[1:] = (state[1:] - state[:-1]) * fps
    return v


def window_features(ep: TaskEpisode, groups=None) -> np.ndarray:
    sp = SPECS[ep.dataset]
    groups = groups or sp.groups
    s, v, eff, a = (ep.signals[k] for k in ("state", "velocity", "effort", "action"))
    wr = ep.signals.get("wrench")
    idx = list(sp.effort_idx)
    n = len(s)
    ends = np.minimum(ep.end_frames, n - 1)
    starts = np.array([ep.grid.start(e, ep.fps) for e in ends])
    err = np.abs(np.vstack([a[:1], a[:-1]]) - s)  # command issued at t-1 vs position measured at t
    rows = []
    for st, en in zip(starts, ends):
        sl = slice(st, en + 1)
        parts = {
            "pose": lambda: s[en],
            "vel": lambda: v[sl].mean(0),
            "effort": lambda: np.concatenate([eff[en, idx], eff[sl, idx].mean(0)]),
            "delta": lambda: s[en] - s[st],
            "track": lambda: np.concatenate([err[en], err[sl].mean(0)]),
            "wrench": lambda: np.concatenate([wr[en], wr[sl].mean(0)]),
        }
        rows.append(np.concatenate([parts[g]() for g in groups]))
    return np.asarray(rows, np.float32)
