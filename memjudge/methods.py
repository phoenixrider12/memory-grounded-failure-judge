"""The scores compared in the report, under one name each, and the runner that evaluates a score over folds.

A method's per-window outputs are saved as <runs>/<experiment>/<task set>/[<condition>/]<method>.{windows,episodes}
.parquet (eval.save_run), so every metric is a rescoring of saved outputs and never a rerun.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from memjudge.memory import POSE_ONLY_PROPRIO, VIDEO_ONLY
from memjudge.scores import ClassifierConfig, EnsembleConfig, OneClassConfig, RetrievalConfig, make

CMR = RetrievalConfig("cmr", k=10)
CLASSIFIER = ClassifierConfig(C=1.0)

# method id -> (display name, config); "Table" = where the report uses it
METHODS = {
    # Table 2 (judge benchmark) and Table 4 (monitoring)
    "cmr": ("CMR", CMR),
    "successes_only": ("Successes only, nearest nominal (k = 10)", RetrievalConfig("successes", k=10)),
    "mahalanobis": ("Successes only, Mahalanobis", OneClassConfig("mahalanobis")),
    **{f"rnd_seed{s}": (f"Successes only, RND (FIPER), seed {s}", OneClassConfig("rnd", seed=s)) for s in range(3)},
    "failures_only": ("Failures only, nearest failures (k = 10)", RetrievalConfig("failures", k=10)),
    "classifier": ("Binary classifier", CLASSIFIER),
    "cmr_classifier": ("CMR + classifier", EnsembleConfig((CMR, CLASSIFIER))),
    # score variants discussed in Sec. 4.3 ("the contrast matters more than the exact score")
    "cmr_k5": ("CMR, k = 5", RetrievalConfig("cmr", k=5)),
    "cmr_k20": ("CMR, k = 20", RetrievalConfig("cmr", k=20)),
    "cmr_max": ("Max - max (k = 1)", RetrievalConfig("cmr", k=1)),
    "vote_k20": ("kNN vote, k = 20", RetrievalConfig("vote", k=20, temp=0.05)),
    "successes_only_max": ("Successes only, single nearest", RetrievalConfig("successes", k=1)),
    "failures_only_max": ("Failures only, single nearest", RetrievalConfig("failures", k=1)),
    # proprioception ablation of CMR
    "cmr_video_only": ("CMR, video only", RetrievalConfig("cmr", k=10, blocks=VIDEO_ONLY)),
    "cmr_pose_proprio": ("CMR, video + pose-only proprio", RetrievalConfig("cmr", k=10, blocks=POSE_ONLY_PROPRIO)),
}
RND_MEAN = "rnd_mean"  # summary row: RND averaged over its 3 seeds


def name_of(method: str) -> str:
    return "RND (FIPER), mean of 3 seeds" if method == RND_MEAN else METHODS[method][0]


def run(cfg, folds) -> pd.DataFrame:
    """One row per evaluated window: fold, task, ep, success, t, y, score. Each task of each fold gets its own
    scorer built on that fold's memory of the task."""
    rows = []
    for f, fold in enumerate(folds):
        for task in sorted({e.task for e in fold.eval}):
            memory = [e for e in fold.memory if e.task == task]
            if not memory:  # tiny task: this fold's buffer removed every other episode
                continue
            scorer = make(cfg, memory)
            for ep in (e for e in fold.eval if e.task == task):
                rows.append(pd.DataFrame({"fold": f, "task": task, "ep": ep.index, "success": ep.success, "t": ep.t,
                                          "y": ep.y, "score": np.asarray(scorer(ep), float)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
