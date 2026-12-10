"""Editing the memory (report Sec. 4.3, Fig. 3): what CMR detects as experience is added to or removed from a task's
memory. Every experiment builds new memories for the folds of a task set, runs CMR (k = 10) on them and saves the
per-window outputs under <runs>/memory/<experiment>/<task set>/<condition...>/cmr; tables are computed from those
files (scripts/04_memory_experiments.py summarize). Removed experience is never relabeled: its windows become ignored
intervals, which leaves them out of memory (and out of the evaluation when they belong to an evaluated episode).

  storeback    (Fig. 3a) remove every failure of one type from a task's memory, then store back n = 0, 1, 3, 10, all
               of them (3 random draws). AgiBot / RoboVAD: per error cause, events removed; ViFailback: per failure
               type, episodes removed; evaluated on that type's failures only (other errors become ignored intervals).
               BotFails: leave one episode of the type out at a time, n = 0, 1, 3, all other episodes of the type.
               Pairs need >= 20 errors (AgiBot, RoboVAD), >= 10 failed episodes (ViFailback), >= 4 (BotFails).
  budget       (Fig. 3b, solid) keep every failure window, cut the nominal windows to a fraction: at random, as a
               k-center coreset (most diverse) or as the most failure-like windows.
  fail_budget  (Fig. 3b, dashed) keep every nominal window and a random fraction of the failure events.
  fail_select  (Fig. 3c) keep 10% / 25% of the failure events: random, stratified (one per type, round-robin),
               k-center on the events' mean embedding, or the most novel (streaming novelty rule).
  episodes     (Fig. 3d) keep whole episodes that look new (streaming novelty rule on unlabeled episodes) or the
               same number of random episodes.
  seen_unseen  (text) RoboVAD per anomaly type and BotFails: the type in memory (seen), only other types (unseen),
               no failures at all (nominal).
"""

from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import numpy as np
import pandas as pd

from memjudge import eval as ev
from memjudge import methods
from memjudge.data import robovad
from memjudge.data.splits import Fold, type_folds
from memjudge.memory import FUSED, Embedder, select_memory
from memjudge.scores import RetrievalScore

CMR = methods.CMR
METHOD = "cmr"
NS = (0, 1, 3, 10, -1)  # examples stored back; -1 = all
NS_BOTFAILS = (0, 1, 3, -1)  # BotFails: 4-15 episodes per type, so n = 10 is not possible
SEEDS = 3
MIN = {"agibot": 20, "vifailback": 10, "robovad": 20, "botfails": 4}  # by dataset
FRACTIONS = (0.02, 0.05, 0.1, 0.25, 0.5)
SELECT = ("random", "kcenter", "hard")
FAIL_FRACTIONS = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
FAIL_SELECT = ("random", "stratified", "kcenter", "novelty")
FAIL_SELECT_BUDGETS = (0.1, 0.25)
LEVELS = (0.7, 0.85, 0.95, 0.99)  # novelty quantile levels of the episode rule
EXPERIMENTS = ("storeback", "budget", "fail_budget", "fail_select", "episodes", "episodes_share", "seen_unseen")

# loaded once per process before the jobs are forked: task set -> episodes / folds
EPISODES: dict = {}
FOLDS: dict = {}
SAVE: Path = Path("outputs/runs/memory")


def stem(*parts) -> str:
    """Path of one run's saved outputs below SAVE: <experiment>/<task set>/<condition...>, safe characters only."""
    return "/".join(re.sub(r"[^A-Za-z0-9.=+-]+", "_", str(x)).strip("_") for x in parts)


def dataset_of(task_set: str) -> str:
    return task_set.split("_")[0]


def run_and_save(folds, name: str) -> str:
    """Run CMR on the folds and save its per-window outputs as <SAVE>/<name>/cmr; skipped when already saved."""
    target = SAVE / name / METHOD
    if not Path(f"{target}.episodes.parquet").exists():
        df = methods.run(CMR, folds)
        ev.save_run(df, {e.index: e for f in folds for e in f.eval}, target)
    return str(target)


def span_types(e) -> list:
    """Failure type of each annotated span: the error's cause (AgiBot, RoboVAD), else the episode's failure type."""
    errs = e.events.get("errors", [])
    if errs and len(errs) == len(e.spans):
        return [er.get("reason") or "unknown" for er in errs]
    return [e.failure_type or "unknown"] * len(e.spans)


def causes(e):
    return [er.get("reason") for er in e.events.get("errors", [])]


def with_spans(e, keep, ignore_extra=(), margin=(0, 0)):
    """Copy of an episode keeping only the error spans `keep`; spans `ignore_extra` become ignored intervals,
    widened by `margin` (frames before, after)."""
    spans = list(e.spans)
    evs = dict(e.events)
    evs["errors"] = [er for i, er in enumerate(e.events.get("errors", [])) if i in keep]
    evs["ignore"] = list(e.events.get("ignore", [])) + [[spans[i][0] - margin[0], spans[i][1] + margin[1]]
                                                        for i in ignore_extra]
    return dataclasses.replace(e, fail_spans=tuple(spans[i] for i in keep), events=evs)


def window_counts(eps) -> tuple[int, int]:
    """(failure windows, nominal windows) a memory holds: windows not ending inside an ignored interval."""
    fail = nom = 0
    for e in eps:
        ign = e.ignored()
        fail += int(((e.y == 1) & ~ign).sum())
        nom += int(((e.y == 0) & ~ign).sum())
    return fail, nom


# ------------------------------------------------------------------------------------------------- storeback

def storeback_items(task_sets) -> list[tuple]:
    items = []
    for ts in task_sets:
        ds = dataset_of(ts)
        for task in sorted({e.task for e in EPISODES[ts]}):
            te = [e for e in EPISODES[ts] if e.task == task]
            if ds == "agibot":
                counts = pd.Series([c for e in te for c in causes(e)]).value_counts()
            elif ds == "robovad":  # evaluated events of the task
                counts = pd.Series([c for f in FOLDS[ts] for e in f.eval if e.task == task
                                    for c in span_types(e)]).value_counts()
            elif ds == "botfails":  # test episodes of the type
                counts = pd.Series([e.failure_type for e in te if e.events["split"] == "test" and not e.success]
                                   ).value_counts()
            else:
                counts = pd.Series([e.failure_type for e in te if not e.success and e.avoid_s is not None]
                                   ).value_counts()
            for c, n in counts.items():
                if n >= MIN[ds] and c not in ("other", "unknown", None):
                    ns = NS_BOTFAILS if ds == "botfails" else NS
                    items += [(ts, task, c, k, s) for k in ns for s in range(SEEDS if k > 0 else 1)]
    return items


def botfails_storeback_folds(task, cause, n, rng) -> list[Fold]:
    """Leave one episode of the type out at a time (with the task's nominal test episodes dealt round-robin to the
    same folds); memory = the task's training demos, its test episodes of other types, the nominal test episodes
    outside the fold and n random other episodes of the type (n < 0: all of them)."""
    eps = [e for e in EPISODES["botfails"] if e.task == task]
    train = [e for e in eps if e.events["split"] == "train"]
    test = sorted((e for e in eps if e.events["split"] == "test"), key=lambda e: e.rec)
    typ = [e for e in test if not e.success and e.failure_type == cause]
    other = [e for e in test if not e.success and e.failure_type != cause]
    nom = [e for e in test if e.success]
    folds = []
    for f, held in enumerate(typ):
        rest = [e for e in typ if e is not held]
        back = rest if n < 0 else [rest[k] for k in rng.permutation(len(rest))[:n]]
        nom_eval = [e for i, e in enumerate(nom) if i % len(typ) == f]
        nom_mem = [e for i, e in enumerate(nom) if i % len(typ) != f]
        folds.append(Fold(train + other + nom_mem + back, [held] + nom_eval))
    return folds


def storeback_job(item):
    ts, task, cause, n, seed = item
    ds = dataset_of(ts)
    rng = np.random.default_rng([seed, n + 1, sum(map(ord, cause))])
    folds = botfails_storeback_folds(task, cause, n, rng) if ds == "botfails" else []
    for f in ([] if ds == "botfails" else FOLDS[ts]):
        mem = [e for e in f.memory if e.task == task]
        evl = [e for e in f.eval if e.task == task]
        if ds in ("agibot", "robovad"):  # remove events of the cause; other errors are ignored when evaluating
            types = causes if ds == "agibot" else span_types
            xs = [(j, i) for j, e in enumerate(mem) for i, c in enumerate(types(e)) if c == cause]
            back = set(xs) if n < 0 else {xs[k] for k in rng.permutation(len(xs))[:n]}
            new_mem = []
            for j, e in enumerate(mem):
                cs = types(e)
                drop = [i for i, c in enumerate(cs) if c == cause and (j, i) not in back]
                new_mem.append(with_spans(e, [i for i in range(len(cs)) if i not in drop], drop))
            new_ev = []
            for e in evl:
                cs = types(e)
                margin = (round(ev.GUARD_S * e.fps), round(ev.POST_S * e.fps)) if ds == "robovad" else (0, 0)
                new_ev.append(with_spans(e, [i for i, c in enumerate(cs) if c == cause],
                                         [i for i, c in enumerate(cs) if c != cause], margin))
        else:  # ViFailback: episodes of the type removed, then n of them stored back
            of_type = [e for e in mem if not e.success and e.failure_type == cause]
            back = of_type if n < 0 else [of_type[k] for k in rng.permutation(len(of_type))[:n]]
            new_mem = [e for e in mem if e.success or e.failure_type != cause] + back
            new_ev = [e for e in evl if e.success or e.failure_type == cause]
        if new_mem and new_ev:
            folds.append(Fold(new_mem, new_ev))
    run_and_save(folds, stem("storeback", ts, task, cause, f"n{n}", f"s{seed}"))
    return {"task_set": ts, "task": task, "cause": cause, "added": "all" if n < 0 else str(n), "seed": seed}


# ---------------------------------------------------------------------------------------------------- budget

def thin(memory, frac, how, seed=0):
    """Memory episodes with the nominal windows outside the selection turned into ignored intervals."""
    scorer = RetrievalScore(CMR, memory)
    mem = scorer.mem
    keep = np.zeros(len(mem.y), bool)
    keep[select_memory(mem, frac, how, seed)] = True
    out = []
    for j, e in enumerate(mem.episodes):
        drop = e.end_frames[mem.pos[(mem.ep == j) & ~keep]]
        ign = list(e.events.get("ignore", [])) + [[int(x), int(x) + 1] for x in drop]
        out.append(dataclasses.replace(e, events=dict(e.events) | {"ignore": ign}))
    return out


def budget_items(task_sets):
    return [(ts, f, h) for ts in task_sets for f in FRACTIONS for h in SELECT]


def budget_job(item):
    ts, frac, how = item
    folds, cnt = [], np.zeros(2)
    for f in FOLDS[ts]:
        mem = []
        for task in sorted({e.task for e in f.eval}):
            tm = [e for e in f.memory if e.task == task]
            mem += thin(tm, frac, how) if tm else tm
        folds.append(Fold(mem, f.eval))
        cnt += window_counts(mem)
    run_and_save(folds, stem("budget", ts, how, frac))
    return {"task_set": ts, "select": how, "fraction": frac, "fail_windows_kept": int(cnt[0]),
            "nominal_windows_kept": int(cnt[1])}


# -------------------------------------------------------------------------------------------------- episodes

def novelty_streams(memory, levels, chunk=2048):
    """Stream episodes in recording order and keep one if its 3 most novel windows (1 - max similarity to anything
    stored so far) average above a quantile of the pool's novelty (the first episode is always kept, and at least
    one failure episode)."""
    order = sorted(memory, key=lambda e: e.rec)
    emb = Embedder(FUSED, memory)
    X = np.concatenate([emb(e) for e in order])
    owner = np.concatenate([np.full(len(e.t), i) for i, e in enumerate(order)])
    start = np.r_[0, np.cumsum([len(e.t) for e in order])]
    best = np.empty(len(X), np.float32)
    for a in range(0, len(X), chunk):
        S = X[a:a + chunk] @ X.T
        S[owner[a:a + chunk, None] == owner[None, :]] = -np.inf
        best[a:a + chunk] = S.max(1)

    def nov(b, i):
        return np.sort(1 - b[start[i]:start[i + 1]])[-3:].mean()

    ref = np.array([nov(best, i) for i in range(len(order))])
    out = {}
    for q in levels:
        tau = np.quantile(ref, q)
        b = np.full(len(X), -np.inf, np.float32)
        kept = []
        for i in range(len(order)):
            if i == 0 or nov(b, i) > tau:
                kept.append(i)
                later = slice(start[i + 1], len(X))
                b[later] = np.maximum(b[later], (X[later] @ X[start[i]:start[i + 1]].T).max(1))
        if not any(len(order[i].spans) for i in kept):
            kept.append(next(i for i, e in enumerate(order) if len(e.spans)))
        out[q] = [order[i] for i in sorted(kept)]
    return out


def episodes_items(task_sets):
    return ([(ts, q, "novelty", 0) for ts in task_sets for q in LEVELS]
            + [(ts, q, "random", s) for ts in task_sets for q in LEVELS for s in range(SEEDS)])


def episodes_job(item):
    ts, q, how, seed = item
    folds, kept, total = [], 0, 0
    for fi, f in enumerate(FOLDS[ts]):
        mem = []
        for task in sorted({e.task for e in f.eval}):
            tm = [e for e in f.memory if e.task == task]
            if not tm:
                continue
            chosen = novelty_streams(tm, [q])[q]
            if how == "random":
                rng = np.random.default_rng([seed, fi, int(q * 100)])
                chosen = [tm[i] for i in rng.permutation(len(tm))[:len(chosen)]]
                if not any(len(e.spans) for e in chosen):
                    chosen.append(next(e for e in tm if len(e.spans)))
            mem += chosen
            kept, total = kept + len(chosen), total + len(tm)
        folds.append(Fold(mem, f.eval))
    run_and_save(folds, stem("episodes", ts, how, q, f"s{seed}"))
    return {"task_set": ts, "select": how, "level": q, "seed": seed, "frac_kept": kept / total}


def episodes_share_job(item):
    """Episodes the novelty rule keeps (and their share of failure episodes) against the whole memory; no score."""
    ts, q = item
    kept_fail = kept = pool_fail = pool = 0
    for f in FOLDS[ts]:
        for task in sorted({e.task for e in f.eval}):
            tm = [e for e in f.memory if e.task == task]
            if not tm:
                continue
            chosen = novelty_streams(tm, [q])[q]
            kept, kept_fail = kept + len(chosen), kept_fail + sum(len(e.spans) > 0 for e in chosen)
            pool, pool_fail = pool + len(tm), pool_fail + sum(len(e.spans) > 0 for e in tm)
    return {"task_set": ts, "level": q, "episodes_kept": kept, "fail_share_kept": kept_fail / kept,
            "episodes_pool": pool, "fail_share_pool": pool_fail / pool}


# --------------------------------------------------------------------------------------------- failure side

def events_of(mem) -> list[tuple]:
    """(episode position, span index, type, number of memory windows) of every failure event in a task's memory."""
    out = []
    for j, e in enumerate(mem):
        f, ign = e.end_frames, e.ignored()
        for i, ((a, b), typ) in enumerate(zip(e.spans, span_types(e))):
            out.append((j, i, typ, int(((f >= a) & (f < b) & ~ign).sum())))
    return out


def keep_events(mem, keep: set) -> list:
    """Memory with only the failure events `keep` ((episode position, span index)); the others become ignored."""
    out = []
    for j, e in enumerate(mem):
        n = len(e.spans)
        if not n:
            out.append(e)
            continue
        k = [i for i in range(n) if (j, i) in keep]
        out.append(with_spans(e, k, [i for i in range(n) if i not in k]))
    return out


def event_embeddings(mem, evs):
    """Per event: its windows' embeddings and their normalized mean."""
    emb = Embedder(FUSED, mem)
    X = {j: emb(e) for j, e in enumerate(mem) if len(e.spans)}
    wins, means = [], []
    for j, i, _, _ in evs:
        e = mem[j]
        a, b = e.spans[i]
        W = X[j][(e.end_frames >= a) & (e.end_frames < b)]
        wins.append(W)
        m = W.mean(0)
        means.append(m / max(np.linalg.norm(m), 1e-9))
    return wins, np.array(means)


def novelty_events(mem, evs, m):
    """The streaming novelty rule on failure events (recording order, then onset): an event is kept if its 3 most
    novel windows (1 - max similarity to the windows of the events kept so far) average above tau; tau is the highest
    value that keeps at least m events, and the first m kept are used."""
    order = sorted(range(len(evs)), key=lambda x: (mem[evs[x][0]].rec, mem[evs[x][0]].spans[evs[x][1]][0]))
    wins, _ = event_embeddings(mem, evs)

    def stream(tau):
        kept, K = [], None
        for x in order:
            W = wins[x]
            nov = np.inf if K is None else np.sort(1 - (W @ K.T).max(1))[-3:].mean()
            if nov > tau:
                kept.append(x)
                K = W if K is None else np.vstack([K, W])
                if len(kept) >= m and tau > -1:
                    break
        return kept

    lo, hi = -1.0, 2.0
    if len(stream(lo)) < m:
        return stream(lo)
    for _ in range(18):
        mid = (lo + hi) / 2
        if len(stream(mid)) >= m:
            lo = mid
        else:
            hi = mid
    return stream(lo)[:m]


def choose_events(mem, evs, m, rule, rng):
    """Indices into `evs` of the m events a rule keeps."""
    n = len(evs)
    if m >= n:
        return list(range(n))
    if rule == "random":
        return list(rng.permutation(n)[:m])
    if rule == "stratified":
        by = {}
        for x in rng.permutation(n):
            by.setdefault(evs[x][2], []).append(int(x))
        queues = [by[t] for t in rng.permutation(sorted(by))]
        out = []
        while len(out) < m:
            for q in queues:
                if q and len(out) < m:
                    out.append(q.pop(0))
        return out
    if rule == "kcenter":
        _, M = event_embeddings(mem, evs)
        chosen = [int(rng.integers(n))]
        d = 1 - M @ M[chosen[0]]
        for _ in range(m - 1):
            j = int(np.argmax(d))
            chosen.append(j)
            d = np.minimum(d, 1 - M @ M[j])
        return chosen
    if rule == "novelty":
        return novelty_events(mem, evs, m)
    raise ValueError(rule)


def fail_memory(ts, frac, rule, seed):
    """Folds whose memories keep every nominal window and `frac` of each task's failure events (>= 1), chosen by
    `rule`; plus, per (task, fold), the failure types with at least one kept event."""
    folds, covered = [], {}
    for fi, f in enumerate(FOLDS[ts]):
        mem = []
        for task in sorted({e.task for e in f.eval}):
            tm = [e for e in f.memory if e.task == task]
            evs = [x for x in events_of(tm) if x[3] > 0]
            if not evs:
                mem += tm
                continue
            m = max(1, int(round(frac * len(evs))))
            rng = np.random.default_rng([seed, fi, sum(map(ord, str(task))), int(frac * 1000)])
            pick = choose_events(tm, evs, m, rule, rng) if frac < 1 else list(range(len(evs)))
            keep = {(evs[x][0], evs[x][1]) for x in pick}
            keep |= {(x[0], x[1]) for x in events_of(tm) if x[3] == 0}  # events without windows: no effect
            mem += keep_events(tm, keep)
            covered[str(task), fi] = {evs[x][2] for x in pick}
        folds.append(Fold(mem, f.eval))
    return folds, covered


def fail_budget_items(task_sets):
    return [(ts, f, s) for ts in task_sets for f in FAIL_FRACTIONS for s in range(SEEDS if f < 1 else 1)]


def fail_budget_job(item):
    ts, frac, seed = item
    folds, _ = fail_memory(ts, frac, "random", seed)
    run_and_save(folds, stem("fail_budget", ts, frac, f"s{seed}"))
    return {"task_set": ts, "fraction": frac, "seed": seed}


def fail_select_items(task_sets):
    return [(ts, f, r, s) for ts in task_sets for f in FAIL_SELECT_BUDGETS for r in FAIL_SELECT
            for s in range(SEEDS if r != "novelty" else 1)]


def fail_select_job(item):
    """Also logs how many evaluated failures have a type with at least one kept event in their fold's memory."""
    ts, frac, rule, seed = item
    folds, covered = fail_memory(ts, frac, rule, seed)
    target = run_and_save(folds, stem("fail_select", ts, rule, frac, f"s{seed}"))
    by = {e.index: e for f in folds for e in f.eval}
    cov = []
    for e in ev.load_run(target):
        types = [t for (a, _), t in zip(e.spans, span_types(by[e.ep])) if not ev._inside(np.array([a]), e.ignore)[0]]
        cov += [t in covered.get((e.task, e.fold), set()) for t in types]
    return {"task_set": ts, "fraction": frac, "select": rule, "seed": seed,
            "failures_type_covered": int(np.sum(cov)), "failures": len(cov)}


# ------------------------------------------------------------------------------------------- seen / unseen

def seen_unseen_items():
    return ([("robovad", t, m) for t in robovad.TYPES for m in ("seen", "unseen", "nominal")]
            + [("botfails", "all", m) for m in ("seen", "unseen", "nominal")])


def seen_unseen_job(item):
    """BotFails: splits.type_folds (nominal = training demos only). RoboVAD: robovad.type_folds for the type;
    nominal = the seen memory with every failure span made an ignored interval."""
    ts, typ, mode = item
    eps = EPISODES[ts]
    if ts == "botfails":
        folds = type_folds(eps, mode)
    else:
        folds = robovad.type_folds(eps, typ, mode != "unseen")
        if mode == "nominal":
            folds = [Fold(keep_events(f.memory, set()), f.eval) for f in folds]
    run_and_save(folds, stem("seen_unseen", ts, typ, mode))
    return {"task_set": ts, "type": typ, "memory": mode}


JOBS = {  # experiment -> (items(task sets), job)
    "storeback": (storeback_items, storeback_job),
    "budget": (budget_items, budget_job),
    "fail_budget": (fail_budget_items, fail_budget_job),
    "fail_select": (fail_select_items, fail_select_job),
    "episodes": (episodes_items, episodes_job),
    "episodes_share": (lambda task_sets: [(ts, q) for ts in task_sets for q in LEVELS], episodes_share_job),
    "seen_unseen": (lambda task_sets: [it for it in seen_unseen_items() if it[0] in EPISODES], seen_unseen_job),
}
# names of the condition folders below <experiment>/<task set>/ (summaries parse saved stems with these)
CONDITIONS = {"storeback": ["task", "cause", "added", "seed"], "budget": ["select", "fraction"],
              "fail_budget": ["fraction", "seed"], "fail_select": ["select", "fraction", "seed"],
              "episodes": ["select", "level", "seed"], "seen_unseen": ["type", "memory"]}
