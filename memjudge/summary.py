"""From saved per-window outputs to the report's tables: per-task metrics of every run, then means over the tasks of
each dataset (development and held-out task sets pooled) and over the four datasets.

Metric columns (eval.task_metrics):
  curve/detected@1.0     failures detected at 1 false alarm / min, thresholds matched on the evaluated episodes
                         (the paper's main metric; @0.5 and @2.0 too)
  curve/window_auroc     AUROC of failing against nominal windows
  cal@1/detected, cal@1/false_alarms_per_min   deployment: thresholds calibrated on the task's other folds
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from memjudge import eval as ev
from memjudge.data import DATASET_OF, DATASETS

PRIMARY = ["curve/detected@0.5", "curve/detected@1.0", "curve/detected@2.0", "curve/detection_pauc",
           "curve/window_auroc", "curve/window_auprc"]
DEPLOY = [f"cal@{b}/{k}" for b in ("0.5", "1", "2") for k in
          ("detected", "false_alarms_per_min", "window_fpr", "episodes_alarmed", "alarm_precision", "delay_median_s")]
METRICS = PRIMARY + DEPLOY


def _rows_of(item):
    root, stem = item
    parts = Path(stem).relative_to(root).parts
    return [{"stem": str(Path(stem).relative_to(root)), "parts": parts, **r} for r in ev.task_metrics(ev.load_run(stem))]


def task_rows(root: Path, jobs: int = 8) -> pd.DataFrame:
    """One row per (saved run, task) under `root`; `parts` = the run's path below root."""
    items = [(Path(root), s) for s in ev.stems(root)]
    with ProcessPoolExecutor(jobs) as ex:
        rows = [r for rs in ex.map(_rows_of, items, chunksize=4) for r in rs]
    return pd.DataFrame(rows)


def aggregate(rows: pd.DataFrame, keys: list, metrics=METRICS) -> pd.DataFrame:
    """Mean over the tasks of each dataset (task sets pooled), then the mean of the 4 datasets where all 4 are present
    (dataset = "mean")."""
    rows = rows.assign(dataset=rows.task_set.map(DATASET_OF))
    have = [m for m in metrics if m in rows]
    ds = rows.groupby(keys + ["dataset"], dropna=False)[have].mean().reset_index()
    ds["tasks"] = rows.groupby(keys + ["dataset"], dropna=False).size().to_numpy()
    full = ds.groupby(keys, dropna=False).dataset.nunique() == len(DATASETS)
    m4 = ds.set_index(keys).loc[full[full].index].reset_index() if full.any() else ds.iloc[:0]
    mean = m4.groupby(keys, dropna=False)[have].mean().reset_index().assign(dataset="mean")
    return pd.concat([ds, mean], ignore_index=True)


def seed_mean(rows: pd.DataFrame, keys: list) -> pd.DataFrame:
    """Per (keys, task set, task): the mean over random draws (seeds)."""
    k = [c for c in keys + ["task_set", "task"] if c in rows]
    return rows.groupby(k, dropna=False)[[m for m in METRICS if m in rows]].mean().reset_index()


def with_conditions(rows: pd.DataFrame, names: list) -> pd.DataFrame:
    """Split each run's path (<experiment>/<task set>/<conditions...>/<method>) into columns."""
    rows = rows.copy()
    rows["experiment"] = rows.parts.str[0]
    rows["task_set"] = rows.parts.str[1]
    rows["method"] = rows.parts.str[-1]
    for i, c in enumerate(names):  # storeback's "task" condition equals the evaluated task of its rows
        rows[c] = rows.parts.str[2 + i]
    if "seed" in rows:
        rows["seed"] = rows.seed.str.lstrip("s")
    if "added" in rows:
        rows["added"] = rows.added.str.lstrip("n").replace({"-1": "all"})
    for c in ("fraction", "level"):
        if c in rows:
            rows[c] = rows[c].astype(float)
    return rows.drop(columns="parts")
