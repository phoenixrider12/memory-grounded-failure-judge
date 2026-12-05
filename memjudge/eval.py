"""Failure-detection metrics for scores that run on every window, computed from saved per-window outputs.

Labels. A failure segment is an annotated failure span (ViFailback / BotFails: onset to the end of the episode; AgiBot
/ RoboVAD: each error span). A window is failing (label 1) when its end falls inside a segment and nominal (0)
otherwise, except a guard band (GUARD_S before each onset and POST_S after a segment ends) and ignored intervals
(AgiBot human takeovers), which are labeled -1 (neither).

Alarms. A score alarms while it is above the threshold, at most once per REFRACTORY_S.
  detected            an alarm in [onset - GUARD_S, min(segment end, onset + USEFUL_S)]
  false alarms / min  alarms outside every [onset - GUARD_S, segment end + POST_S) and ignored interval, per minute of
                      nominal time

Thresholds, per task:
  matched (curve/...)   swept on the evaluated episodes: detected@x = best detection rate with <= x false alarms per
                        minute. The paper's primary metric is curve/detected@1.0 (1 FA/min), averaged over tasks.
  calibrated (cal@b/...) deployment: per task and fold, the lowest threshold whose false alarms / min on the task's
                        OTHER folds stay within the budget b (no label of the evaluated episodes is used).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

GUARD_S, POST_S, USEFUL_S, REFRACTORY_S = 2.0, 1.0, 3.0, 2.0
BUDGETS = (0.5, 1.0, 2.0)  # false alarms per minute of nominal time
CURVE_X = np.linspace(0, 2, 21)


@dataclass
class Episode:
    ep: int
    task: str
    fold: int
    t: np.ndarray
    score: np.ndarray
    label: np.ndarray  # 1 failing, 0 nominal, -1 guard band / ignored
    spans: list  # (onset, end) seconds
    ignore: list
    nominal_min: float


def auroc(pos, neg):
    """Mann-Whitney AUROC with average ranks for ties; nan if a class is empty."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def auprc(y, s):
    o = np.argsort(-s, kind="stable")
    y = np.asarray(y)[o]
    tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].sum() / max(y.sum(), 1))


def _inside(x, spans, before=0.0, after=0.0):
    out = np.zeros(len(x), bool)
    for a, b in spans:
        out |= (x >= a - before) & (x < b + after)
    return out


def episodes(df: pd.DataFrame, by: dict) -> list[Episode]:
    """Per-window outputs (fold, task, ep, t, score) as Episodes; `by`: episode index -> the TaskEpisode as evaluated
    (its spans and ignored intervals give the labels)."""
    rows = []
    for e, g in df.groupby("ep", sort=True):
        ep = by[e]
        t, stride = g.t.to_numpy(), ep.grid.stride_s
        spans = [(a / ep.fps, b / ep.fps) for a, b in ep.spans]
        ign = [(a / ep.fps, b / ep.fps) for a, b in ep.events.get("ignore", [])]
        lab = np.where(_inside(t, spans), 1, 0)
        guard = (_inside(t, [(a - GUARD_S, a) for a, _ in spans]) | _inside(t, [(b, b + POST_S) for _, b in spans])
                 | _inside(t, ign))
        lab[(lab == 0) & guard] = -1
        rows.append(Episode(e, str(g.task.iat[0]), int(g.fold.iat[0]), t, g.score.to_numpy(), lab, spans, ign,
                            (lab == 0).sum() * stride / 60))
    return rows


# ------------------------------------------------------------------------------------------------ saved outputs

def save_run(df: pd.DataFrame, by: dict, stem) -> None:
    """Save one run:  <stem>.windows.parquet  one row per evaluated window (fold, task, ep, success, t, y, score and
    `label`: 1 failing, 0 nominal, -1 guard / ignored);  <stem>.episodes.parquet  one row per evaluated episode (fold,
    task, success, failure spans and ignored intervals in seconds, nominal minutes, stride)."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    eps = episodes(df, by)
    lab = pd.Series(np.concatenate([e.label for e in eps]),
                    index=pd.MultiIndex.from_arrays([np.concatenate([np.full(len(e.t), e.ep) for e in eps]),
                                                     np.concatenate([e.t for e in eps]).round(4)]))
    w = df.copy()
    w["label"] = lab.reindex(pd.MultiIndex.from_arrays([w.ep.to_numpy(), w.t.round(4).to_numpy()])).to_numpy()
    w.assign(task=w.task.astype(str)).to_parquet(f"{stem}.windows.parquet")
    pd.DataFrame([{"ep": e.ep, "task": e.task, "fold": e.fold, "success": not e.spans,
                   "spans_s": [list(x) for x in e.spans], "ignore_s": [list(x) for x in e.ignore],
                   "nominal_min": e.nominal_min, "stride_s": by[e.ep].grid.stride_s} for e in eps]
                 ).to_parquet(f"{stem}.episodes.parquet")


def load_run(stem) -> list[Episode]:
    """Episodes of a saved run, ready for every metric below."""
    w = pd.read_parquet(f"{stem}.windows.parquet", columns=["ep", "t", "score", "label"])
    meta = pd.read_parquet(f"{stem}.episodes.parquet").set_index("ep")
    out = []
    for e, g in w.sort_values(["ep", "t"]).groupby("ep", sort=True):
        m = meta.loc[e]
        out.append(Episode(int(e), str(m.task), int(m.fold), g.t.to_numpy(), g.score.to_numpy(float),
                           g.label.to_numpy(int), [tuple(x) for x in m.spans_s], [tuple(x) for x in m.ignore_s],
                           float(m.nominal_min)))
    return out


def stems(root: Path) -> list[str]:
    """Every saved run under a folder."""
    return sorted(str(f)[:-len(".windows.parquet")] for f in Path(root).rglob("*.windows.parquet"))


# ------------------------------------------------------------------------------------------------------ metrics

def alarms(e: Episode, cond) -> np.ndarray:
    out, last = [], -np.inf
    for i in np.flatnonzero(cond):
        if e.t[i] - last >= REFRACTORY_S:
            out.append(e.t[i])
            last = e.t[i]
    return np.array(out)


def failure_hits(e: Episode, al) -> list[bool]:
    """Detected or not, for every failure segment whose onset is not inside an ignored interval."""
    return [bool(((al >= a - GUARD_S) & (al <= min(b, a + USEFUL_S))).any()) for a, b in e.spans
            if not _inside(np.array([a]), e.ignore)[0]]


def evaluate(eps, threshold) -> dict:
    """Failure- and window-level metrics of a set of episodes; threshold(episode) -> its threshold."""
    det, early, delays, fa, nominal_min, quiet_alarmed, quiet, n_alarms, good_alarms = [], [], [], 0, 0.0, 0, 0, 0, 0
    yw, pw = [], []
    for e in eps:
        cond = e.score > threshold(e)
        al = alarms(e, cond)
        keep = e.label >= 0
        yw.append(e.label[keep])
        pw.append(cond[keep])
        for a, b in e.spans:
            if _inside(np.array([a]), e.ignore)[0]:
                continue
            hit = al[(al >= a - GUARD_S) & (al <= min(b, a + USEFUL_S))]
            det.append(len(hit) > 0)
            if len(hit):
                early.append(hit[0] < a)
                delays.append(hit[0] - a)
        ok = _inside(al, e.spans, GUARD_S, POST_S)
        ign = _inside(al, e.ignore)
        fa += int((~ok & ~ign).sum())
        n_alarms += int((~ign).sum())
        good_alarms += int((ok & ~ign).sum())
        nominal_min += e.nominal_min
        if not e.spans:
            quiet += 1
            quiet_alarmed += len(al) > 0
    y, p = np.concatenate(yw).astype(bool), np.concatenate(pw)
    tp, fp = (y & p).sum(), (~y & p).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / max(y.sum(), 1)
    return {"detected": np.mean(det) if det else np.nan, "early": np.mean(early) if early else np.nan,
            "delay_median_s": np.median(delays) if delays else np.nan,
            "delay_p90_s": np.percentile(delays, 90) if delays else np.nan,
            "false_alarms_per_min": fa / max(nominal_min, 1e-9),
            "episodes_alarmed": quiet_alarmed / quiet if quiet else np.nan,
            "alarm_precision": good_alarms / n_alarms if n_alarms else np.nan,
            "window_precision": prec, "window_recall": rec, "window_fpr": fp / max((~y).sum(), 1),
            "window_f1": 2 * prec * rec / (prec + rec) if tp else 0.0, "failures": len(det)}


def fa_rate(eps, thr) -> float:
    fa, minutes = 0, 0.0
    for e in eps:
        al = alarms(e, e.score > thr)
        fa += int((~_inside(al, e.spans, GUARD_S, POST_S) & ~_inside(al, e.ignore)).sum())
        minutes += e.nominal_min
    return fa / max(minutes, 1e-9)


def calibrate(ref, budget) -> float:
    """Lowest threshold (on a grid of nominal-score quantiles of `ref`) with false alarms / min <= budget on `ref`."""
    nom = np.concatenate([e.score[e.label == 0] for e in ref])
    grid = np.unique(np.quantile(nom, 1 - np.logspace(-4, np.log10(0.5), 60)))  # ascending thresholds
    lo, hi = 0, len(grid) - 1
    if fa_rate(ref, grid[hi]) > budget:
        return float(nom.max())
    while lo < hi:  # false alarms fall as the threshold rises
        mid = (lo + hi) // 2
        if fa_rate(ref, grid[mid]) <= budget:
            hi = mid
        else:
            lo = mid + 1
    return float(grid[lo])


def by_task(eps) -> dict:
    out = {}
    for e in eps:
        out.setdefault(e.task, []).append(e)
    return out


def calibrated_thresholds(eps, budget) -> dict:
    """(task, fold) -> threshold set on the task's other folds."""
    return {(task, f): calibrate([e for e in te if e.fold != f] or te, budget)
            for task, te in by_task(eps).items() for f in sorted({e.fold for e in te})}


def at_budget(eps, budget) -> dict:
    """Metrics at a false-alarm budget, thresholds per task and fold set on the task's other folds."""
    thr = calibrated_thresholds(eps, budget)
    return evaluate(eps, lambda e: thr[e.task, e.fold])


def curve_grid(te) -> np.ndarray:
    """Thresholds swept by the matched metric: 40 quantiles of the task's nominal scores."""
    nom = np.concatenate([e.score[e.label == 0] for e in te])
    return np.unique(np.quantile(nom, 1 - np.logspace(-4, np.log10(0.5), 40)))


def curve(eps) -> dict:
    """Threshold-free summary, per task then averaged: detection curve, its mean (detection pAUC), window AUROC and
    AUPRC (failing vs nominal windows)."""
    per_task, aucs, aps = [], [], []
    for task, te in by_task(eps).items():
        nom = np.concatenate([e.score[e.label == 0] for e in te])
        pos = np.concatenate([e.score[e.label == 1] for e in te])
        aucs.append(auroc(pos, nom))
        aps.append(auprc(np.r_[np.ones(len(pos)), np.zeros(len(nom))], np.r_[pos, nom]))
        pts = []
        for thr in curve_grid(te):
            m = evaluate(te, lambda e, thr=thr: thr)
            pts.append((m["false_alarms_per_min"], m["detected"]))
        pts = np.array(pts)
        per_task.append([pts[pts[:, 0] <= x + 1e-9, 1].max(initial=0.0) for x in CURVE_X])
    c = np.mean(per_task, 0)
    return {"detection_pauc": c.mean(), "window_auroc": np.nanmean(aucs), "window_auprc": np.nanmean(aps),
            **{f"detected@{x:.1f}": v for x, v in zip(CURVE_X, c)}}


def task_metrics(eps, budgets=BUDGETS) -> list[dict]:
    """One row per task: the matched curve (curve/...) and the calibrated operating points (cal@b/...)."""
    rows = []
    for task, te in sorted(by_task(eps).items()):
        r = {"task": task, "episodes": len(te), "failures": sum(len(e.spans) for e in te)}
        r |= {f"curve/{k}": v for k, v in curve(te).items()}
        for b in budgets:
            r |= {f"cal@{b:g}/{k}": v for k, v in at_budget(te, b).items()}
        rows.append(r)
    return rows
