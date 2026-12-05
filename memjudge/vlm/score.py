"""Scoring the judge benchmark (report Tables 2 and 3) from the answer key, the stored judgements and the saved
per-window outputs of the scores. No VLM is called.

Every score read from the memory is looked up at each moment in its saved run (runs/main/<dataset>/<method>); the
judges' answers are p_fail per case and condition. CMR-VLM averages the CMR score and the judge's p_fail, each as a
percentile rank among the dataset's moments. Subsets (positives against the nominal moments, strata random + phase):
  now     failing moments, 0-1 s after an onset (the main comparison)
  early   moments 0.5-2 s before an onset (prediction)
  all     both
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from memjudge.eval import auroc

DETECTORS = {  # moment-table name -> saved method (methods.METHODS)
    "CMR": "cmr", "Successes only": "successes_only", "Binary classifier": "classifier",
    "CMR + classifier": "cmr_classifier", "Failures only": "failures_only", "Mahalanobis": "mahalanobis",
    **{f"RND, seed {s}": f"rnd_seed{s}" for s in range(3)},
}
VLM = {"VLM, no memory": "zeroshot", "VLM + neighbors": "rag", "VLM + neighbors + statistics": "ragstats"}
FUSED = {"CMR-VLM (neighbors)": "VLM + neighbors", "CMR-VLM": "VLM + neighbors + statistics"}
SUBSETS = {"all": ("now", "early"), "now": ("now",), "early": ("early",)}
NEG = ("random", "phase")
TARGET_FPR = 0.10


def lookup(key: pd.DataFrame, runs: Path, method: str) -> np.ndarray:
    """A saved method's score at every moment of the key (moments of one benchmark dataset = one task set)."""
    out = np.full(len(key), np.nan)
    for ds, k in key.groupby("dataset"):
        w = pd.read_parquet(Path(runs) / ds / f"{method}.windows.parquet", columns=["ep", "t", "score"])
        look = w.set_index(["ep", w.t.round(3)]).score
        out[key.index.get_indexer(k.index)] = [look.get((e, round(t, 3)), np.nan) for e, t in zip(k.ep, k.t)]
    return out


def answers(bench: Path, cond: str) -> dict:
    return {x["case"]: x["p_fail"] for x in json.loads((Path(bench) / f"answers_{cond}.json").read_text())}


def moment_scores(bench: Path, runs: Path) -> tuple[pd.DataFrame, dict]:
    """The key with one column per method (its score at the moment), and each method's kind."""
    key = pd.read_csv(Path(bench) / "key.csv").reset_index(drop=True)
    key["task"] = key.task.astype(str)
    kinds = {}
    for name, method in DETECTORS.items():
        if all((Path(runs) / ds / f"{method}.windows.parquet").exists() for ds in key.dataset.unique()):
            key[name], kinds[name] = lookup(key, runs, method), "score"
    for name, cond in VLM.items():
        if (Path(bench) / f"answers_{cond}.json").exists():
            key[name], kinds[name] = key.case.map(answers(bench, cond)), "VLM"
    for name, vlm in FUSED.items():
        if vlm in key and "CMR" in key:
            key[name] = np.nan
            for _, k in key.groupby("dataset"):
                key.loc[k.index, name] = 0.5 * (k["CMR"].rank(pct=True) + k[vlm].rank(pct=True))
            kinds[name] = "CMR-VLM"
    return key, kinds


def auroc_table(key, kinds) -> pd.DataFrame:
    """AUROC of failing (or about-to-fail) against nominal moments, per dataset and the mean over datasets."""
    rows = []
    for sub, pos in SUBSETS.items():
        for ds, k in key.groupby("dataset"):
            d = k[k.stratum.isin(pos + NEG)]
            y = d.stratum.isin(pos).to_numpy()
            for n in kinds:
                s = d[n].to_numpy(float)
                rows.append({"subset": sub, "dataset": ds, "method": n, "kind": kinds[n], "n_pos": int(y.sum()),
                             "n_neg": int((~y).sum()), "auroc": auroc(s[y], s[~y])})
    d = pd.DataFrame(rows)
    mean = d.groupby(["subset", "method", "kind"], as_index=False, sort=False).mean(numeric_only=True)
    return pd.concat([d, mean.assign(dataset="mean")], ignore_index=True)


def detected_at_fpr(pos, neg, fpr=TARGET_FPR) -> float:
    """Share of positives above the threshold that flags exactly round(fpr * n) nominal moments, with ties between
    equal scores broken at random: the expected value over random tie-breaks, in closed form. If the threshold falls
    in a group of a tied nominal scores at value u, with r of them still above it, a positive scoring exactly u is
    above it with probability r / (a + 1)."""
    pos, neg = np.asarray(pos, float), np.sort(np.asarray(neg, float))[::-1]
    kk = int(round(fpr * len(neg)))
    if kk >= len(neg):
        return 1.0
    u = neg[kk]
    above, tied = int((neg > u).sum()), int((neg == u).sum())
    r = kk - above + 1
    return float(((pos > u).sum() + (pos == u).sum() * r / (tied + 1)) / len(pos))


def detection_table(key, kinds, fpr=TARGET_FPR) -> pd.DataFrame:
    """Share of positive moments detected at `fpr` on the dataset's nominal moments; VLM conditions also at their own
    rule p_fail >= 0.5 (recall, and the share of nominal moments flagged)."""
    rows = []
    for ds, k in key.groupby("dataset"):
        negs = k[k.stratum.isin(NEG)]
        for n in kinds:
            neg = negs[n].to_numpy(float)
            for sub, pos in SUBSETS.items():
                s_pos = k[k.stratum.isin(pos)][n].to_numpy(float)
                r = {"dataset": ds, "subset": sub, "method": n, "kind": kinds[n], "n_pos": len(s_pos),
                     "n_neg": len(neg), "detected@10%fpr": detected_at_fpr(s_pos, neg, fpr)}
                if kinds[n] == "VLM":
                    r |= {"recall@p>=0.5": float(np.mean(s_pos >= 0.5)), "flags_nominal@p>=0.5": float(np.mean(neg >= 0.5))}
                rows.append(r)
    d = pd.DataFrame(rows)
    mean = d.groupby(["subset", "method", "kind"], as_index=False, sort=False).mean(numeric_only=True)
    return pd.concat([d, mean.assign(dataset="mean")], ignore_index=True)


# ------------------------------------------------------------------------------------------- failure types

CATEGORY = {
    "grasp / approach": ["empty grip", "failed_grasp", "gripper state", "gripper 6d-pose"],
    "drop / spill": ["drop", "object_drop", "spill"],
    "wrong target / placement": ["incorrect placement position", "placement_failure", "wrong box", "wrong hole",
                                 "wrong placement", "wrong plate", "wrong plug", "wrong storing", "pour next to cup",
                                 "pour on table", "pour on the side", "iron off its base"],
    "collision": ["collision"],
    "task logic / sequencing": ["meaningless operation", "task planning", "slider or button order",
                                "hatch left open", "object_not_dropped"],
    "external (human, scene)": ["hand in the way", "human intervention", "missing container"],
}
CATEGORY_OF = {c: k for k, v in CATEGORY.items() for c in v}
TYPE_METHODS = {"CMR": "cmr", "VLM, no memory": "zeroshot", "VLM + neighbors + statistics": "ragstats",
                "CMR-VLM": "cmr_vlm"}


def categories(key: pd.DataFrame, episodes_of) -> pd.Series:
    """Failure category of each moment: the annotated cause at a failing moment, the cause of the upcoming failure at
    an early moment ("none" for nominal moments). episodes_of(dataset) -> {episode index: TaskEpisode}."""
    from memjudge.vlm.cases import cause_at

    out = []
    for ds, g in key.groupby("dataset", sort=False):
        by = episodes_of(ds)
        for i, r in g.iterrows():
            cause = r.cause
            if r.label == 1 and r.stratum == "early":
                e = by[r.ep]
                nxt = [a for a, _ in e.spans if a / e.fps > r.t]
                cause = cause_at(e, min(nxt)) if nxt else "failure"
            out.append((i, CATEGORY_OF.get(cause, "none" if not r.label else "other")))
    return pd.Series(dict(out)).reindex(key.index)


def failure_type_table(bench: Path, runs: Path, episodes_of, seed=0) -> pd.DataFrame:
    """Per failure category (Table 3): AUROC of the category's failing moments against the nominal moments of the same
    tasks, for CMR (percentile among its task's windows), the judge with and without memory and CMR-VLM; detection
    at 10% FPR (random tie-breaks, 100 draws); and a bootstrap 95% CI of the judge-with-memory minus CMR AUROC (1000
    resamples of the positives and negatives). One random generator drives the tie-breaks and the bootstrap."""
    key = pd.read_csv(Path(bench) / "key.csv")
    m = pd.concat([g for _, g in key.groupby("dataset")], ignore_index=True)  # row order fixes the random draws
    m["category"] = categories(m, episodes_of)
    for c in ("zeroshot", "ragstats"):
        m[c] = m.case.map(answers(bench, c))
    m["s_raw"] = lookup(m, runs, "cmr")
    m["cmr"] = np.nan
    for ds, g in m.groupby("dataset"):  # CMR as its percentile among the task's evaluated windows
        w = pd.read_parquet(Path(runs) / ds / "cmr.windows.parquet", columns=["task", "score"])
        by_task = {t: x.score.to_numpy() for t, x in w.assign(task=w.task.astype(str)).groupby("task")}
        m.loc[g.index, "cmr"] = [np.mean(by_task[str(tk)] <= v) for tk, v in zip(g.task, g.s_raw)]
    m["cmr_vlm"] = np.nan
    for ds, g in m.groupby("dataset"):
        m.loc[g.index, "cmr_vlm"] = 0.5 * (g.s_raw.rank(pct=True) + g.ragstats.rank(pct=True))

    rng = np.random.default_rng(seed)
    thr = {}  # (dataset, method) -> (100 tie-broken thresholds flagging 10% of the nominal moments, jitter scale)
    for ds, g in m.groupby("dataset"):
        neg = g[g.label == 0]
        for c in TYPE_METHODS.values():
            vals = neg[c].to_numpy(float)
            u = np.unique(g[c].dropna())
            eps = np.diff(u).min() / 10 if len(u) > 1 else 1e-9  # jitter below the smallest gap: breaks ties only
            kk = int(round(TARGET_FPR * len(vals)))
            thr[ds, c] = ([np.sort(vals + rng.uniform(0, eps, len(vals)))[::-1][kk] for _ in range(100)], eps)
    rows = []
    for when, sub in (("all failing", m[m.label == 1]), ("failing now", m[(m.label == 1) & (m.stratum == "now")])):
        for cat, pos in sub.groupby("category"):
            same_tasks = m.set_index(["dataset", "task"]).index.isin(pos.set_index(["dataset", "task"]).index)
            neg = m[(m.label == 0) & same_tasks]
            row = {"moments": when, "category": cat, "failing": len(pos), "nominal": len(neg),
                   "datasets": ", ".join(sorted(pos.dataset.unique()))}
            for name, c in TYPE_METHODS.items():
                row[f"{name} AUROC"] = auroc(pos[c], neg[c])
                det = []
                for j in range(100):
                    det.append(np.mean([r[c] + rng.uniform(0, thr[r.dataset, c][1]) > thr[r.dataset, c][0][j]
                                        for _, r in pos.iterrows()]))
                row[f"{name} detected@10%fpr"] = np.mean(det)
            boot = []
            for _ in range(1000):
                p = pos.sample(len(pos), replace=True, random_state=int(rng.integers(1e9)))
                q = neg.sample(len(neg), replace=True, random_state=int(rng.integers(1e9)))
                boot.append(auroc(p.ragstats, q.ragstats) - auroc(p.cmr, q.cmr))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            row["judge - CMR AUROC"] = row["VLM + neighbors + statistics AUROC"] - row["CMR AUROC"]
            row["judge - CMR 95% CI low"], row["judge - CMR 95% CI high"] = lo, hi
            rows.append(row)
    return pd.DataFrame(rows)
