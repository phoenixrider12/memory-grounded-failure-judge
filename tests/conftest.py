"""Synthetic episodes: no data needed. Failing windows are shifted along one feature direction, so every score should
separate them."""

import numpy as np
import pytest

from memjudge.data.episodes import TaskEpisode
from memjudge.memory import Block

CAM = ("cam",)
BLOCKS = (Block("vis", norm="center"),)


def make_episodes(n=40, d=8, seed=0):
    rng = np.random.default_rng(seed)
    eps = []
    for i in range(n):
        frames, fail = 200, i % 2 == 1
        ep = TaskEpisode(index=i, task="a", success=not fail, fps=25.0, num_frames=frames,
                         avoid_frame=120 if fail else None, correct_frame=170 if fail else None,
                         failure_type="drop" if fail else None, videos={},
                         signals={k: rng.normal(size=(frames, 14)).astype(np.float32)
                                  for k in ("state", "velocity", "effort", "action")},
                         cameras=CAM, events={"split": "train" if i < 8 else "test", "type_group": (i // 2) % 2})
        x = rng.normal(size=(len(ep.t), d)).astype(np.float32)
        x[ep.y == 1, 0] += 3.0
        ep.features[("vis", "cam")] = x
        eps.append(ep)
    return eps


@pytest.fixture
def episodes():
    return make_episodes()
