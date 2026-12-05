"""Window embeddings and the per-task experience memory.

A window's embedding phi(x) is a weighted set of feature blocks: the V-JEPA 2 vector of each camera and the
proprioceptive vector. Each (block, camera) part is normalized with statistics of the task's memory windows only
(video: centered and whitened with a shrunk covariance; proprio: z-scored), L2-normalized and scaled by
sqrt(weight / n_cameras), so that

    <phi(a), phi(b)> = sum_blocks weight_b * mean_cameras cos_b(a, b),     weights summing to 1     (Eq. 1)

Nothing is learned: everything is a statistic of the stored experience. The memory M_tau of a task is the set of its
stored labeled windows (TaskMemory); storing or removing experience only changes this set.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from memjudge.data.episodes import TaskEpisode
from memjudge.features import proprio

VIDEO = "vjepa2-l_f16"  # feature name of the V-JEPA 2 block (bank encoder "vjepa2")


@dataclass(frozen=True)
class Block:
    source: str  # VIDEO or "proprio"
    weight: float = 1.0
    norm: str = "whiten"  # video only: whiten | center (proprio is always z-scored)
    groups: tuple | None = None  # proprio only: feature groups (None = the dataset's default groups)


# the paper's embedding: video 0.7 (w in Eq. 1), proprioception 0.3
FUSED = (Block(VIDEO, 0.7), Block("proprio", 0.3))
VIDEO_ONLY = (Block(VIDEO, 1.0),)
POSE_ONLY_PROPRIO = (Block(VIDEO, 0.7), Block("proprio", 0.3, groups=("pose",)))

_CACHE: dict = {}  # (groups, episode key) -> proprio window features (they depend on the episode only)


def raw_part(ep: TaskEpisode, block: Block, camera) -> np.ndarray:
    """Un-normalized per-window features of one block and camera."""
    if block.source == "proprio":
        key = (block.groups, ep.key)
        if key not in _CACHE:
            _CACHE[key] = proprio.window_features(ep, block.groups)
        return _CACHE[key]
    if (block.source, camera) not in ep.features:
        raise KeyError(f"episode {ep.key} has no {block.source} features for {camera}: load it from the feature bank")
    return ep.features[block.source, camera].astype(np.float32)


class Embedder:
    """Fit on a task's memory episodes, then embed any episode of that task."""

    def __init__(self, blocks, memory_eps, shrink=0.1):
        total = sum(b.weight for b in blocks)
        self.blocks = [(b, b.weight / total) for b in blocks if b.weight > 0]
        self.parts = {b: ("proprio",) if b.source == "proprio" else memory_eps[0].cameras for b, _ in self.blocks}
        self.stats = {}
        for b, _ in self.blocks:
            for c in self.parts[b]:
                x = np.concatenate([raw_part(e, b, c) for e in memory_eps])
                mu = x.mean(0)
                if b.source == "proprio":
                    self.stats[b, c] = (mu, 1.0 / np.maximum(x.std(0), 1e-3))
                elif b.norm == "whiten":
                    cov = np.cov((x - mu).T)
                    cov = (1 - shrink) * cov + shrink * np.trace(cov) / len(cov) * np.eye(len(cov))
                    w, v = np.linalg.eigh(cov)
                    self.stats[b, c] = (mu, v / np.sqrt(np.maximum(w, 1e-8)))
                else:
                    self.stats[b, c] = (mu, None)

    def __call__(self, ep: TaskEpisode) -> np.ndarray:
        out = []
        for b, w in self.blocks:
            cams = self.parts[b]
            for c in cams:
                mu, s = self.stats[b, c]
                x = raw_part(ep, b, c) - mu
                if s is not None:
                    x = x * s if s.ndim == 1 else x @ s
                x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
                out.append(x * np.sqrt(w / len(cams)))
        return np.concatenate(out, 1).astype(np.float32)


@dataclass
class TaskMemory:
    """All stored windows of a task's memory episodes, flattened, with their labels and origin."""
    X: np.ndarray  # (N, D) embeddings
    t: np.ndarray  # window end time (s)
    y: np.ndarray  # 1 = failing window
    ep: np.ndarray  # position of the window's episode in `episodes`
    pos: np.ndarray  # window position inside its episode
    episodes: list

    @classmethod
    def build(cls, embed: Embedder, episodes, skip_ignored=True):
        """skip_ignored: leave out windows ending inside the episode's ignored intervals (events["ignore"]: AgiBot
        human takeovers and disturbances, and experience removed by the memory-editing experiments)."""
        X, t, y, epi, pos = [], [], [], [], []
        for i, e in enumerate(episodes):
            keep = ~e.ignored() if skip_ignored else np.ones(len(e.t), bool)
            X.append(embed(e)[keep])
            t.append(e.t[keep])
            y.append(e.y[keep])
            epi.append(np.full(keep.sum(), i))
            pos.append(np.arange(len(e.t))[keep])
        cat = np.concatenate
        return cls(cat(X), cat(t), cat(y), cat(epi), cat(pos), list(episodes))


def select_memory(mem: TaskMemory, budget: float, how: str, seed: int = 0) -> np.ndarray:
    """Indices of the windows a budgeted memory keeps: every failure window plus `budget` of the nominal ones, chosen
    at random, as a k-center coreset (greedy farthest-point in embedding space, starting from a random window), or
    as the nominal windows most similar to any failure window (most failure-like)."""
    fail, nom = np.flatnonzero(mem.y == 1), np.flatnonzero(mem.y == 0)
    m = max(1, int(round(budget * len(nom))))
    rng = np.random.default_rng(seed)
    if how == "random" or m >= len(nom):
        keep = rng.choice(nom, min(m, len(nom)), replace=False)
    elif how == "kcenter":
        X = mem.X[nom]
        chosen = [int(rng.integers(len(nom)))]
        d = 1 - X @ X[chosen[0]]
        for _ in range(m - 1):
            j = int(np.argmax(d))
            chosen.append(j)
            d = np.minimum(d, 1 - X @ X[j])
        keep = nom[chosen]
    elif how == "hard":
        if not len(fail):
            keep = rng.choice(nom, m, replace=False)
        else:
            near = np.concatenate([(mem.X[nom[i:i + 4096]] @ mem.X[fail].T).max(1) for i in range(0, len(nom), 4096)])
            keep = nom[np.argsort(-near)[:m]]
    else:
        raise ValueError(how)
    return np.sort(np.concatenate([fail, keep]))
