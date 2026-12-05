"""Cross-validation folds: every episode is judged with a memory built only from other episodes.

Recording-block folds (ViFailback, AgiBot World, RoboVAD test stream): robots record episodes in runs, so a random
split would let the memory contain the query's next-door recordings. Each task's episodes are sorted by recording
order and cut into blocks of `block` consecutive episodes that are dealt to `k` folds; a fold's memory holds every
other episode of the task except those within `buffer` recordings of an evaluated one.

Type folds (BotFails): nominal training demonstrations are always in memory; the test episodes of each anomaly type
are dealt to folds.
"""

from __future__ import annotations

import zlib
from collections import defaultdict
from dataclasses import dataclass

import numpy as np


@dataclass
class Fold:
    memory: list
    eval: list


def block_folds(episodes, k=4, block=10, buffer=3, seed=0) -> list[Fold]:
    """A task's folds depend only on its own episodes and `seed`, not on which other tasks are included."""
    by_task = defaultdict(list)
    for e in episodes:
        by_task[e.task].append(e)
    folds = [Fold([], []) for _ in range(k)]
    for task in sorted(by_task):
        eps = sorted(by_task[task], key=lambda e: e.rec)
        blocks = [eps[i:i + block] for i in range(0, len(eps), block)]
        rng = np.random.default_rng([seed, zlib.crc32(task.encode())])
        owner = np.empty(len(blocks), int)
        owner[rng.permutation(len(blocks))] = np.arange(len(blocks)) % k
        for f in range(k):
            ev = [e for b, o in zip(blocks, owner) if o == f for e in b]
            ev_rec = np.array([e.rec for e in ev])
            mem = [e for e in eps if not len(ev_rec) or np.abs(ev_rec - e.rec).min() > buffer]
            folds[f].memory += mem
            folds[f].eval += ev
    return folds


def type_folds(episodes, mode="seen", k=5) -> list[Fold]:
    """Folds for BotFails (events["split"], events["type_group"]). Training episodes are always in memory; only test
    episodes are evaluated.
      seen     the main protocol: test episodes of each type group are dealt round-robin to k folds, so the memory
               holds the other episodes of the same failure type
      unseen   one fold per type group: its episodes are evaluated with every other group in memory (the failure
               type has never been seen)
      nominal  one fold: memory = training demonstrations only (no failures at all)"""
    train = [e for e in episodes if e.events["split"] == "train"]
    test = [e for e in episodes if e.events["split"] == "test"]
    if mode == "nominal":
        return [Fold(train, test)]
    if mode == "seen":
        groups = defaultdict(list)
        for e in test:
            groups[e.task, e.events["type_group"]].append(e)
        slot = {e.key: i % k for eps in groups.values() for i, e in enumerate(sorted(eps, key=lambda e: e.rec))}
        owner = lambda e: slot[e.key]
        n = k
    elif mode == "unseen":
        owner = lambda e: e.events["type_group"]
        n = max(owner(e) for e in test) + 1
    else:
        raise ValueError(mode)
    return [Fold(train + [e for e in test if owner(e) != f], [e for e in test if owner(e) == f]) for f in range(n)]
