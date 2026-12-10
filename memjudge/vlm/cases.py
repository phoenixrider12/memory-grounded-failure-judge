"""Judge benchmark cases: moments sampled from the evaluated episodes, each rendered as a case folder that a read-only
VLM judge reads (report Sec. 3.4 and 4.2).

Sampling (independent of every method's scores): per dataset, moments from the evaluated (out-of-fold) episodes of
the dataset's protocol, in four strata:
  now      the window ending 0-1 s after a failure onset                    label 1
  early    a window ending 0.5-2 s before a failure onset                   label 1 (failure prediction)
  random   a random nominal window (> 4 s from any failure)                 label 0
  phase    a nominal window of another episode of the same task at the elapsed time of a sampled failure onset
           (same task step, so visually similar to the failures)            label 0
Each case uses only the memory of the fold that evaluated the moment. Conditions:
  zeroshot   query only: now.png (all cameras at t), clip.png (cameras x 6 steps over the window), history.png (main
             camera, last 8 s at 1 fps), robot-state table
  rag        + references: the 2 nearest stored failure windows, the 2 nearest nominal windows (distinct episodes) and
             one stored example of up to 2 other failure types of the task, each with its label
  ragstats   + retrieval statistics: the labels and causes of the 20 most similar stored windows
The answer key (labels, strata, episode ids, times) is written separately and never goes into a case folder.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from memjudge.features.video import decode
from memjudge.memory import FUSED
from memjudge.scores import RetrievalConfig, RetrievalScore

# the retriever of the stored benchmark: CMR's embedding and memory, ignored intervals (AgiBot takeovers) kept
RETRIEVER = RetrievalConfig("cmr", k=10, blocks=FUSED, skip_ignored=False)
MAIN_CAMERA = {"vifailback": "cam_high", "agibot": "top_head", "botfails": "logitech_1", "robovad": "left"}
GRIPPERS = {"vifailback": (6, 13), "agibot": (14, 15), "botfails": (5,), "robovad": (5,)}
ARMS = {"vifailback": (range(0, 6), range(7, 13)), "agibot": (range(0, 7), range(7, 14)),
        "botfails": (range(0, 5),), "robovad": (range(0, 5),)}
STRATA = {"now": 1, "early": 1, "random": 0, "phase": 0}
CONDITIONS = ("zeroshot", "rag", "ragstats")
ROBOTS = {"vifailback": "two-armed ALOHA robot (3 cameras: high, left wrist, right wrist)",
          "agibot": "two-armed AgiBot robot (3 cameras: head, left hand, right hand)",
          "botfails": "single SO-100 arm (2 fixed cameras)", "robovad": "single SO-ARM101 arm (2 fixed cameras)"}
ROBOVAD_TASKS = {"h_pickandplace": "pick up an object and place it at the target",
                 "h_pickandplace_multi": "pick up several objects one by one and place them at the target",
                 "h_stackcubes": "stack the cubes on top of each other", "h_pour_rice": "pour the rice into the container",
                 "h_rings_on_peg": "put the rings onto the peg"}


# ------------------------------------------------------------------------------------------------- sampling

def _span_of(ep, frame):
    for a, b in ep.spans:
        if a <= frame < b:
            return a, b
    return None


def _ignored(ep, frame):
    return any(a <= frame < b for a, b in ep.events.get("ignore", []))


def cause_at(ep, frame):
    """Annotated cause of the failure at a frame (AgiBot / RoboVAD errors, else the episode's failure type)."""
    for er in ep.events.get("errors", []):
        if er["start"] <= frame < er["end"]:
            return er.get("reason") or "failure"
    return ep.failure_type or "failure" if _span_of(ep, frame) else None


def sample_moments(folds, n: dict, seed=0) -> pd.DataFrame:
    """One row per moment: fold, episode index, window position, stratum, label. n = {stratum: count}."""
    rng = np.random.default_rng(seed)
    evals = [(f, e) for f, fold in enumerate(folds) for e in fold.eval]
    now, early, nominal, onsets = [], [], [], []
    for f, e in evals:
        fr = e.end_frames
        for a, b in e.spans:
            if _ignored(e, a):
                continue
            i = np.flatnonzero((fr >= a) & (fr < min(b, a + round(e.fps))))
            if len(i):
                now.append((f, e, int(i[0])))
                onsets.append((f, e, a / e.fps))
            j = np.flatnonzero((fr < a) & (fr >= a - 2 * e.fps) & (fr <= a - 0.5 * e.fps))
            if len(j):
                early.append((f, e, int(rng.choice(j))))
        far = np.isinf(e.ttf) | (e.ttf > 4)
        ok = np.flatnonzero((e.y == 0) & far & np.array([not _ignored(e, x) for x in fr]))
        if len(ok):
            nominal.append((f, e, ok))
    pick = lambda xs, k: [xs[i] for i in rng.choice(len(xs), min(k, len(xs)), replace=False)]
    rows = [(f, e, p, "now") for f, e, p in pick(now, n["now"])]
    rows += [(f, e, p, "early") for f, e, p in pick(early, n["early"])]
    for f, e, ok in pick(nominal, n["random"]):
        rows.append((f, e, int(rng.choice(ok)), "random"))
    by_task = {}
    for f, e, ok in nominal:
        by_task.setdefault(e.task, []).append((f, e, ok))
    for f, e, t_on in pick(onsets, 3 * n["phase"]):
        if sum(r[3] == "phase" for r in rows) >= n["phase"]:
            break
        cands = [(f2, e2, ok) for f2, e2, ok in by_task.get(e.task, []) if e2.index != e.index]
        if not cands:
            continue
        f2, e2, ok = cands[int(rng.integers(len(cands)))]
        p = int(ok[np.argmin(np.abs(e2.t[ok] - t_on))])
        if abs(e2.t[p] - t_on) <= 2.0:
            rows.append((f2, e2, p, "phase"))
    return pd.DataFrame([{"fold": f, "ep": e.index, "pos": p, "stratum": s, "label": STRATA[s]}
                         for f, e, p, s in rows])


# ------------------------------------------------------------------------------------------------ rendering

def _font(size):
    from PIL import ImageFont
    for name in ("DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def _tag(img, xy, text, size=15):
    """Black-on-yellow label box at xy (readable on any background)."""
    from PIL import ImageDraw
    d, f = ImageDraw.Draw(img), _font(size)
    x0, y0, x1, y1 = d.textbbox(xy, text, font=f)
    d.rectangle((x0 - 3, y0 - 3, x1 + 3, y1 + 3), fill=(255, 230, 0))
    d.text(xy, text, fill=(0, 0, 0), font=f)


def _frames(ep, end_frame, n, span_s):
    lo = max(0, int(end_frame - round(span_s * ep.fps)))
    fr = np.unique(np.round(np.linspace(lo, end_frame, n)).astype(int))
    return fr, [("now" if f == end_frame else f"{(f - end_frame) / ep.fps:+.1f} s") for f in fr]


def _clip(ep, end_frame, n=6, cell=(260, 200), banner=None):
    from PIL import Image
    frames, labels = _frames(ep, end_frame, n, ep.grid.length_s)
    W, H = cell
    top = 34 if banner else 0
    img = Image.new("RGB", (W * len(frames), top + H * len(ep.cameras)), (255, 255, 255))
    if banner:
        _tag(img, (8, 8), banner, 18)
    for r, cam in enumerate(ep.cameras):
        got = decode(ep.videos[cam], frames, size=None, seek=True)
        for c, (f, lab) in enumerate(zip(frames, labels)):
            x, y = c * W + 2, top + r * H + 2
            img.paste(Image.fromarray(got[f]).resize((W - 4, H - 4)), (x, y))
            _tag(img, (x + 5, y + 5), f"{cam} {lab}", 13)
    return img


def _now(ep, end_frame, width=520):
    from PIL import Image
    tiles = []
    for cam in ep.cameras:
        fr = Image.fromarray(decode(ep.videos[cam], np.array([int(end_frame)]), size=None, seek=True)[int(end_frame)])
        tiles.append((cam, fr.resize((width, round(fr.height * width / fr.width)))))
    img = Image.new("RGB", (width * len(tiles) + 4 * (len(tiles) - 1), max(t.height for _, t in tiles)), (255,) * 3)
    for i, (cam, t) in enumerate(tiles):
        img.paste(t, (i * (width + 4), 0))
        _tag(img, (i * (width + 4) + 6, 6), f"{cam}, now", 16)
    return img


def _history(ep, end_frame, cam, seconds=8, cell=(220, 165)):
    from PIL import Image
    frames, labels = _frames(ep, end_frame, seconds + 1, seconds)
    got = decode(ep.videos[cam], frames, size=None, seek=True)
    W, H = cell
    img = Image.new("RGB", (W * len(frames), H), (255, 255, 255))
    for c, (f, lab) in enumerate(zip(frames, labels)):
        img.paste(Image.fromarray(got[f]).resize((W - 4, H - 4)), (c * W + 2, 2))
        _tag(img, (c * W + 7, 7), lab, 13)
    return img


def robot_state(ep, end_frame, grip_range, n=6) -> list[str]:
    """Markdown table at the clip's time steps: gripper position scaled to the range seen in memory, arm speed (mean
    joint speed), wrist force when the robot has a force sensor."""
    frames, labels = _frames(ep, end_frame, n, ep.grid.length_s)
    S, V = ep.signals["state"], ep.signals["velocity"]
    F = ep.signals.get("wrench")
    g, arms = GRIPPERS[ep.dataset], ARMS[ep.dataset]
    lo, hi = grip_range
    head = ["time"] + [f"gripper {i + 1} position (0-100)" for i in range(len(g))] + \
        [f"arm {i + 1} speed" for i in range(len(arms))] + \
        ([f"wrist {i + 1} force (N)" for i in range(len(arms))] if F is not None else [])
    rows = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for f, lab in zip(frames, labels):
        f = min(int(f), len(S) - 1)
        cells = [lab] + [f"{np.clip(100 * (S[f, j] - lo[k]) / max(hi[k] - lo[k], 1e-6), 0, 100):.0f}"
                         for k, j in enumerate(g)]
        cells += [f"{np.abs(V[f, list(a)]).mean():.2f}" for a in arms]
        if F is not None:
            cells += [f"{np.linalg.norm(F[f, 12 * i:12 * i + 3]):.1f}" for i in range(len(arms))]
        rows.append("| " + " | ".join(cells) + " |")
    return rows


# ---------------------------------------------------------------------------------------------- references

def retrieve(scorer: RetrievalScore, ep, pos, n_fail=2, n_ok=2, n_gallery=2, n_stats=20):
    """Nearest stored failure / nominal windows (distinct episodes), a gallery of other failure types, and the labels
    of the n_stats nearest windows."""
    mem = scorer.mem
    s = scorer.embed(ep)[pos] @ mem.X.T
    order = np.argsort(-s)
    eps = mem.episodes

    def cause(j):
        e = eps[mem.ep[j]]
        return cause_at(e, e.end_frames[mem.pos[j]]) or "failure"

    def take(mask, k, seen):
        out = []
        for j in order:
            if mask[j] and mem.ep[j] not in seen:
                out.append(j)
                seen.add(mem.ep[j])
                if len(out) == k:
                    break
        return out

    seen = set()
    fails = take(mem.y == 1, n_fail, seen)
    oks = take(mem.y == 0, n_ok, seen)
    shown = {cause(j) for j in fails}
    gallery = []
    for j in order:
        if mem.y[j] == 1 and mem.ep[j] not in seen and cause(j) not in shown:
            gallery.append(j)
            seen.add(mem.ep[j])
            shown.add(cause(j))
            if len(gallery) == n_gallery:
                break
    stats = Counter(cause(j) if mem.y[j] == 1 else "nominal" for j in order[:n_stats])
    as_ref = lambda j, kind: {"ep": eps[mem.ep[j]], "frame": int(eps[mem.ep[j]].end_frames[mem.pos[j]]),
                              "kind": kind, "cause": cause(j) if mem.y[j] == 1 else None}
    return ([as_ref(j, "nearest failure") for j in fails] + [as_ref(j, "nearest normal") for j in oks] +
            [as_ref(j, "other failure type") for j in gallery]), stats


def _grip_range(memory, dataset):
    g = GRIPPERS[dataset]
    v = np.concatenate([e.signals["state"][:, list(g)] for e in memory])
    return np.percentile(v, 2, axis=0), np.percentile(v, 98, axis=0)


# ------------------------------------------------------------------------------------------------------ build

def build(moments: pd.DataFrame, folds, episodes, dataset, out_dir, instructions: dict, seed=0, prefix="",
          conditions=CONDITIONS) -> pd.DataFrame:
    """Write case folders out_dir/<condition>/<case> and return the answer key (one row per case).
    instructions: task -> instruction text shown to the judge (never taken from the evaluated episode's labels)."""
    out_dir = Path(out_dir)
    by_ep = {e.index: e for e in episodes}
    ids = np.random.default_rng(seed).permutation(len(moments))
    key = []
    for (f, task), grp in moments.assign(task=[by_ep[i].task for i in moments.ep]).groupby(["fold", "task"]):
        memory = [e for e in folds[f].memory if e.task == task]
        scorer = RetrievalScore(RETRIEVER, memory)
        grip = _grip_range(memory, dataset)
        for idx, m in grp.iterrows():
            ep, pos = by_ep[m.ep], int(m.pos)
            fr = int(ep.end_frames[pos])
            name = f"{prefix}case_{ids[list(moments.index).index(idx)]:04d}"
            refs, stats = retrieve(scorer, ep, pos)
            base = {"case": name, "robot": ROBOTS[dataset], "task_instruction": instructions[task],
                    "cameras": list(ep.cameras), "robot_state": robot_state(ep, fr, grip)}
            imgs = {"now.png": _now(ep, fr), "clip.png": _clip(ep, fr),
                    "history.png": _history(ep, fr, MAIN_CAMERA[dataset])}
            ref_imgs, ref_info = {}, []
            for k, r in enumerate(refs, 1):
                lab = f"FAILURE ({r['cause']})" if r["cause"] else "NORMAL"
                ref_imgs[f"ref_{k}.png"] = _clip(r["ep"], r["frame"], n=4, cell=(240, 180),
                                                 banner=f"Reference {k}: {lab} - {r['kind']}")
                ref_info.append({"image": f"ref_{k}.png", "label": lab, "kind": r["kind"],
                                 "robot_state": robot_state(r["ep"], r["frame"], grip, n=4)})
            for cond in conditions:
                d = out_dir / cond / name
                d.mkdir(parents=True, exist_ok=True)
                for fn, img in imgs.items():
                    img.save(d / fn)
                info = dict(base)
                if cond != "zeroshot":
                    for fn, img in ref_imgs.items():
                        img.save(d / fn)
                    info["references"] = ref_info
                if cond == "ragstats":
                    info["retrieval_statistics"] = (
                        "Of the 20 stored moments of this task most similar to now: "
                        + ", ".join(f"{v} {k}" for k, v in stats.most_common()) + ".")
                (d / "case.json").write_text(json.dumps(info, indent=1))
            key.append({"case": name, "dataset": dataset, "task": task, "ep": ep.index, "pos": pos,
                        "t": float(ep.t[pos]), "fold": int(f), "stratum": m.stratum, "label": int(m.label),
                        "cause": cause_at(ep, fr) or ("failure" if m.label else "none")})
    return pd.DataFrame(key).sort_values("case")


def instructions(episodes, dataset, vifailback=None) -> dict:
    """Task instruction per task, from information that does not depend on whether an episode failed.
    vifailback: the raw ViFailback dataset (memjudge.data.vifailback.ViFailback), which holds its instructions."""
    out = {}
    if dataset == "vifailback":
        for e in episodes:
            out.setdefault(e.task, vifailback.instruction(e.index))
    elif dataset == "botfails":  # test episodes' "instruction" lists the anomaly types: use the nominal demos'
        for e in episodes:
            if e.events.get("split") == "train":
                out.setdefault(e.task, e.events["instruction"])
    elif dataset == "robovad":
        out = dict(ROBOVAD_TASKS)
    else:
        for e in episodes:
            out.setdefault(e.task, str(e.events.get("instruction") or e.task).removesuffix(" dagger"))
    return out
