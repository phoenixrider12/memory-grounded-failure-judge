"""Fig. 1 (overview): CMR and the judge on a real BotFails episode in which the robot knocks over a cup and spills
coffee (domotic_pouringCoffee, episode 135, fold 0 of the "seen" protocol, query at t = 16.5 s).

The fold's task memory is rebuilt with the same code as step 2, its scores are checked against the saved run
($OUTPUT_ROOT/runs/main/botfails/cmr), and the real F_k / N_k of every window and the neighbours' thumbnails are
drawn. The alarm threshold gamma_tau is the deployment calibration (the lowest threshold with at most 1 false alarm
per minute on the task's other folds). The judge's answer (with references, "rag" condition) comes from the pilot run
of the benchmark, with the same instructions.

Needs the feature bank, the raw BotFails videos, the saved CMR run (step 2), Ghostscript and Times New Roman.
  python scripts/figures/fig1_overview.py [--out figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from memjudge import paths
from memjudge.viz import FAIL_C, INK, LIGHT, MUTED, NORM_C, PANEL, setup_fonts

EXAMPLE = dict(name="spill", task="domotic_pouringCoffee", episode=135, query_t=16.5, camera="logitech_1",
               crop=(110, 30, 570, 405), query_frames=(12.5, 14.5, 15.5, 16.5), xmax=29.5, proprio="arm speed",
               # the judge's answer for this moment (pilot benchmark case botfails_case_0026, rag condition)
               vlm={"case": "pilot/botfails_case_0026", "p_fail": 0.97, "cause": "spill"})
BUDGET = 1.0  # false alarms per minute (deployment operating point)
N_SHOW = 3  # thumbnails per memory half
W, H = 7.0, 2.3


def compute() -> dict:
    from memjudge import eval as ev
    from memjudge.data import folds_for, load_episodes, load_raw_task_set
    from memjudge.features.video import decode
    from memjudge.methods import CMR
    from memjudge.scores import RetrievalScore

    ex = EXAMPLE
    task, episode, query_t, cam = ex["task"], ex["episode"], ex["query_t"], ex["camera"]
    eps = load_episodes("botfails")  # all tasks, as in step 2: episode indices and folds match the saved run
    videos = {e.index: e.videos for e in load_raw_task_set("botfails")}
    for e in eps:
        e.videos = videos[e.index]
    folds = folds_for("botfails", eps)
    fold = next(i for i, f in enumerate(folds) if any(e.index == episode for e in f.eval))
    scorer = RetrievalScore(CMR, [e for e in folds[fold].memory if e.task == task])
    ep = next(e for e in eps if e.index == episode)
    score = scorer(ep)

    # deployment threshold from the saved run: the task's other folds, BUDGET false alarms / min
    run_stem = paths.runs_root() / "main" / "botfails" / "cmr"
    run = [e for e in ev.load_run(run_stem) if e.task == task]
    saved = next(e for e in run if e.ep == episode)
    diff = float(np.abs(saved.score - score).max())
    assert diff < 1e-5 and saved.fold == fold, f"recomputed scores differ from {run_stem} by {diff}"
    gamma = ev.calibrate([e for e in run if e.fold != fold], BUDGET)
    alarms = ev.alarms(saved, saved.score > gamma)

    # both halves for every window; their difference is the score
    mem, k = scorer.mem, CMR.k
    S = scorer.embed(ep) @ mem.X.T
    top = lambda label: np.sort(S[:, mem.y == label], 1)[:, ::-1][:, :k].mean(1)
    fk, nk = top(1), top(0)
    assert np.abs(fk - nk - score).max() < 1e-5
    i = int(np.flatnonzero(np.isclose(ep.t, query_t))[0])
    sim = S[i]

    def describe(j, rank):
        e = mem.episodes[mem.ep[j]]
        return dict(rank=rank, sim=float(sim[j]), ep=e.index, frame=int(e.end_frames[mem.pos[j]]),
                    video=str(e.videos[cam]))

    def nearest(mask):
        idx = np.flatnonzero(mask)
        half = [describe(j, r + 1) for r, j in enumerate(idx[np.argsort(-sim[idx])][:k])]
        seen = set()
        for d in half:  # thumbnails for the nearest windows of distinct episodes
            if d["ep"] in seen or len(seen) >= N_SHOW:
                continue
            seen.add(d["ep"])
            d["thumb"] = decode(Path(d["video"]), np.array([d["frame"]]), size=None, seek=True)[d["frame"]]
        return half

    q_frames = np.round(np.array(ex["query_frames"]) * ep.fps).astype(int)
    got = decode(ep.videos[cam], np.unique(q_frames), size=None, seek=True)
    st = ep.signals["state"]
    return dict(
        name="spill", task=task, episode=episode, fold=fold, t=ep.t, score=score, fk=fk, nk=nk, gamma=gamma,
        alarms=alarms, onset=ep.avoid_frame / ep.fps, query_t=query_t, query_score=float(score[i]),
        fk_mean=float(fk[i]), nk_mean=float(nk[i]), neighbours={"F": nearest(mem.y == 1), "N": nearest(mem.y == 0)},
        sim_all=sim.astype(np.float32), y_all=mem.y.copy(), k=k,
        query_frames=[(float(t), got[f]) for t, f in zip(ex["query_frames"], q_frames)],
        proprio_t=np.arange(len(st)) / ep.fps, vlm=ex["vlm"],
        proprio={"gripper": st[:, 5], "arm speed": np.abs(ep.signals["velocity"][:, :5]).mean(1)},
    )


# ---------------------------------------------------------------------------------------------------- style

class Canvas:
    """A W x H inch figure with an inch-coordinate drawing layer."""

    def __init__(self, crop):
        import matplotlib.pyplot as plt

        self.plt, self.crop = plt, crop
        self.fig = plt.figure(figsize=(W, H))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.axis("off")

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / W, y / H, w / W, h / H], **kw)

    def image(self, x, y, w, h, img, edge=None, lw=1.2, tag=None, tag_color=INK):
        ax = self.axes(x, y, w, h)
        x0, y0, x1, y1 = self.crop
        ax.imshow(img[y0:y1, x0:x1], aspect="auto", interpolation="lanczos")
        if tag:  # small label in the top-right corner
            ax.text(0.97, 0.94, tag, transform=ax.transAxes, ha="right", va="top", color=tag_color, zorder=5,
                    bbox=dict(boxstyle="round,pad=0.12,rounding_size=0.12", fc="white", ec="none", alpha=0.9))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(edge or LIGHT)
            s.set_linewidth(lw if edge else 0.5)
        return ax

    def text(self, x, y, s, **kw):
        return self.ax.text(x, y, s, **{"ha": "left", "va": "center", "color": INK, **kw})

    def rich(self, x, y, parts, ha="left", **kw):
        """Text pieces on one line: parts = [(string, color) or (string, color, extra text kwargs), ...]."""
        r = self.fig.canvas.get_renderer()
        inch = self.ax.transData.inverted()
        objs = [self.text(x, y, p[0], color=p[1], **{**kw, **(p[2] if len(p) > 2 else {})}) for p in parts]
        widths = []
        for o in objs:
            bb = o.get_window_extent(r)
            widths.append(inch.transform((bb.x1, 0))[0] - inch.transform((bb.x0, 0))[0])
        x0 = x - (sum(widths) if ha == "right" else sum(widths) / 2 if ha == "center" else 0)
        for o, w in zip(objs, widths):
            o.set_x(x0)
            x0 += w
        return x0

    def header(self, x, s, y=H - 0.08, memory=False):
        """Bold panel title; memory=True appends a calligraphic M_tau (STIX: Times New Roman has no script M)."""
        end = self.rich(x, y, [(s, INK)], fontsize=8, fontweight="bold")
        if memory:
            self.rich(end + 0.015, y, [(r"$\mathcal{M}$", INK, {"math_fontfamily": "stix"}), (r"$_\tau$", INK)],
                      fontsize=8)

    def arrow(self, p, q, color=INK, lw=0.7, ls="-", rad=0.0):
        from matplotlib.patches import FancyArrowPatch

        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=lw, color=color, ls=ls,
                                          shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))

    def box(self, x, y, w, h, fc="white", ec=INK, lw=0.6, ls="-"):
        from matplotlib.patches import FancyBboxPatch

        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05", fc=fc, ec=ec,
                                         lw=lw, linestyle=ls))

    def save(self, out_dir: Path, stem: str):
        from memjudge.viz import save

        save(self.fig, out_dir, stem, dpi=600)  # dpi = resolution of the embedded thumbnails


MINUS = "−"


def num(v, sign=False):
    return (f"{v:+.2f}" if sign else f"{v:.2f}").replace("-", MINUS)


def formula(c: Canvas, x, y, d, size=8, dy=0.2, indent=0.14, gamma_c=FAIL_C):
    """s_t = mean sim(F_k) - mean sim(N_k), each half in its color, and the values at the query time."""
    kw = dict(fontsize=size)
    c.rich(x, y, [(r"$s_t$", INK), (" = ", INK), (r"$\overline{\mathrm{sim}}(F_k)$", FAIL_C), (f" {MINUS} ", INK),
                  (r"$\overline{\mathrm{sim}}(N_k)$", NORM_C)], **kw)
    c.rich(x + indent, y - dy, [("= ", INK), (num(d["fk_mean"]), FAIL_C), (f" {MINUS} ", INK),
                                (num(d["nk_mean"]), NORM_C), (f" = {num(d['query_score'], True)} > ", INK),
                                (r"$\gamma_\tau$", gamma_c)], **kw)


def free_spot(ax, text, curves, xr, target, avoid_x=(), taken=None, under=None, pad=(0.03, 0.025), **kw):
    """Place `text` (data coordinates of `ax`) where no curve passes through it, as close as possible to `target`
    (x, y). curves: [(x, y)] arrays in the same coordinates; xr: allowed x range of the label; avoid_x: x intervals
    the label must not overlap; taken: boxes already used (the label's box is appended); under: a curve the label
    must stay below. pad: clearance in inches."""
    r = ax.figure.canvas.get_renderer()
    o = ax.text(0, 0, text, ha="left", va="bottom", **kw)
    bb = o.get_window_extent(r)
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    per_in = lambda span, px: span / (px / ax.figure.dpi)
    ux, uy = per_in(x1 - x0, ax.bbox.width), per_in(y1 - y0, ax.bbox.height)  # data units per inch
    w, h = bb.width / ax.figure.dpi * ux, bb.height / ax.figure.dpi * uy
    px, py = pad[0] * ux, pad[1] * uy
    best, cost = None, np.inf
    for x in np.linspace(xr[0], xr[1] - w, 60):
        if any(x < b + px and x + w > a - px for a, b in avoid_x):
            continue
        for y in np.linspace(y0 + py, y1 - h - py, 60):
            ok = not any(x < bx + bw + px and x + w > bx - px and y < by + bh + py and y + h > by - py
                         for bx, by, bw, bh in taken or [])
            if ok and under is not None:
                ok = y + h < np.interp(np.linspace(x, x + w, 12), *under).min()
            for cx, cy in curves:
                m = (cx >= x - px) & (cx <= x + w + px)
                v = np.interp(np.linspace(x - px, x + w + px, 12), cx, cy)
                v = np.r_[v, cy[m]]
                if ((v > y - py) & (v < y + h + py)).any() or (v.min() <= y - py and v.max() >= y + h + py):
                    ok = False
                    break
            if ok:
                c_ = np.hypot((x + w / 2 - target[0]) / ux, (y + h / 2 - target[1]) / uy)
                if c_ < cost:
                    best, cost = (x, y), c_
    if best is None:
        best = (xr[0], y1 - h)
    o.set_position(best)
    if taken is not None:
        taken.append((best[0], best[1], w, h))
    return o, (best[0], best[1], w, h)


def score_plot(c: Canvas, d: dict, x, y, w, h, right_axis=True, gamma_c=FAIL_C, alarm_pad=(0.03, 0.025)):
    """s_t (thick) with its two halves (thin, on the same scale, so their vertical gap is s_t), the threshold
    gamma_tau, the first alarm, the annotated failure and the query window [t - L, t] (dashed, as in the query
    panel). All labels are placed where no curve passes."""
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MultipleLocator

    t, s, xmax, t0 = d["t"], d["score"], EXAMPLE["xmax"], d["query_t"]
    keep = t <= xmax
    t, s, fk, nk = t[keep], s[keep], d["fk"][keep], d["nk"][keep]
    lo, hi = min(s.min(), d["gamma"]) - 0.02, s.max() + 0.03
    span = max(hi - lo, np.r_[fk, nk].max() - np.r_[fk, nk].min() + 0.03) + 0.06
    top2 = np.r_[fk, nk].max() + 0.09
    shift = top2 - span - lo  # s_t + shift = position on the halves' axis
    ax = c.axes(x, y, w, h)
    ax2 = ax.twinx()
    ax.set_zorder(ax2.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax2.axvspan(d["onset"], xmax, color=FAIL_C, alpha=0.10, lw=0)
    ax2.plot(t, fk, color=FAIL_C, lw=0.6)
    ax2.plot(t, nk, color=NORM_C, lw=0.6)
    ax2.set_ylim(top2 - span, top2)
    ax.set_ylim(lo, lo + span)
    ax.add_patch(Rectangle((t0 - 2.0, lo), 2.0, span, fc="#0000000d", ec=INK, lw=0.5, ls=(0, (2, 1.5)), zorder=1))
    ax.plot(t, s, color=INK, lw=1.0, zorder=3)
    ax.axhline(d["gamma"], color=gamma_c, lw=0.6, ls=(0, (3, 2)), zorder=2)
    a = d["alarms"][0]
    ia = int(np.flatnonzero(np.isclose(t, a))[0])
    ax.plot(a, s[ia], marker="v", color=FAIL_C, ms=4.5, mec="white", mew=0.4, zorder=5, clip_on=False)
    for a_ in (ax, ax2):
        a_.set_xlim(0, xmax)
        a_.yaxis.set_major_locator(MultipleLocator(0.1))
        a_.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace("-", MINUS) if abs(v) > 1e-9 else "0")
        a_.tick_params(pad=1)
        a_.spines["top"].set_visible(False)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    # the threshold is a tick of the s_t axis (replacing nearby round ticks)
    ticks = [v for v in np.arange(-0.5, 0.51, 0.1) if lo <= v <= lo + span and abs(v - d["gamma"]) > 0.05]
    ax.set_yticks(sorted(ticks + [d["gamma"]]))
    ax.set_yticklabels([r"$\gamma_\tau$" if v == d["gamma"] else f"{v:.1f}".replace("-", MINUS)
                        for v in sorted(ticks + [d["gamma"]])])
    for lab, v in zip(ax.get_yticklabels(), sorted(ticks + [d["gamma"]])):
        if v == d["gamma"]:
            lab.set_color(gamma_c)
    ax.set_xlabel("time (s)", labelpad=1)
    ax.set_ylabel("$s_t$", labelpad=1)
    ax.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    if right_axis:
        ax2.set_ylabel("mean sim", labelpad=2, color=MUTED)
        ax2.tick_params(colors=MUTED)
        ax2.spines["right"].set_color(MUTED)
    else:
        ax2.set_yticks([])
        ax2.spines["right"].set_visible(False)
    ax.text(t0 - 1.0, lo + span, "$x_t$", ha="center", va="bottom")

    # labels, in the halves' coordinates, away from every curve, the query window and each other
    curves = [(t, fk), (t, nk), (t, s + shift), (np.array([0, xmax]), np.full(2, d["gamma"] + shift))]
    band, taken = [(t0 - 2.0, t0)], [(a - 0.8, s[ia] + shift - 0.03, 1.6, 0.06)]
    free_spot(ax2, "failure", curves, (d["onset"], 0.98 * xmax), (xmax, top2), band, taken, color=FAIL_C)
    free_spot(ax2, "alarm", curves, (0, d["onset"]), (a, s[ia] + shift), band, taken, pad=alarm_pad, color=FAIL_C)
    # legend, above the plot (left of the x_t label): only the score curve, since the colored equation above already
    # names the two thin halves
    # centered between the y axis and the left edge of the query window band
    lx, ly = x + w * ((t0 - 2.0) / 2.0) / xmax - 0.16, y + h + 0.07
    c.ax.plot([lx, lx + 0.14], [ly, ly], color=INK, lw=1.0)
    c.rich(lx + 0.17, ly, [("$s_t$", INK)])
    return ax, ax2


def vlm_box(c: Canvas, d: dict, x, y, w, h, title="(5) VLM judge"):
    c.box(x, y, w, h, fc=PANEL)
    c.text(x + 0.07, y + h - 0.11, title, fontsize=8, fontweight="bold")
    c.text(x + 0.07, y + 0.11, "query + labeled neighbors", color=MUTED)
    v = d["vlm"]
    c.text(x + w - 0.07, y + h - 0.11, rf"$p(\mathrm{{fail}})$ = {v['p_fail']:.2f}", ha="right")
    c.text(x + w - 0.07, y + 0.11, f"cause: {v['cause']}", ha="right", color=FAIL_C)


def query_panel(c: Canvas, d: dict, x, top, fw, fh, fg, frames, rows=2):
    """Query frames (those inside the 2 s window framed and inside a dashed box) and one proprio trace.
    Returns the dashed box (x0, y0, w, h)."""
    from matplotlib.patches import Rectangle

    t0 = d["query_t"]
    sel = [f for f in d["query_frames"] if f[0] in frames]
    ncol = len(sel) // rows
    inside_y = []
    for k, (t, img) in enumerate(sel):
        r, col = divmod(k, ncol)
        xx, yy = x + col * (fw + fg), top - fh - r * (fh + 0.16)
        inside = t0 - 2.0 < t <= t0
        if inside:
            inside_y.append(yy)
        c.image(xx, yy, fw, fh, img, edge=INK if inside else None, lw=0.8)
        rel = t - t0
        lab = rf"$t$ = {t0:g} s" if rel == 0 else f"$t$ {MINUS} {-rel:.0f} s"
        c.text(xx + fw / 2, yy - 0.065, lab, ha="center", color=INK if inside else MUTED)
    bw = ncol * fw + (ncol - 1) * fg
    y_top = max(inside_y) + fh + 0.04
    pax_h = 0.34
    y_bot = min(inside_y) - 0.14 - pax_h - 0.06
    box = (x - 0.025, y_bot, bw + 0.05, y_top - y_bot)
    c.ax.add_patch(Rectangle(box[:2], box[2], box[3], fill=False, ec=INK, lw=0.6, ls=(0, (2, 1.5))))
    pax = c.axes(x + 0.02, y_bot + 0.04, bw - 0.04, pax_h)
    signal = EXAMPLE["proprio"]
    pt, g = d["proprio_t"] - t0, d["proprio"][signal]
    m = (pt >= -2.0) & (pt <= 0.01)
    pax.plot(pt[m], g[m], color=INK, lw=0.8)
    pax.set_xlim(-2.0, 0.0)
    gl, gh = g[m].min(), g[m].max()
    pax.set_ylim(gl - 0.05 * (gh - gl + 1e-6), gh + 0.6 * (gh - gl + 1e-6))
    pax.axis("off")
    c.text(x + 0.0, y_bot + pax_h + 0.02, f"{signal} (proprio)", color=MUTED, va="top")
    return box


def crop_aspect(d: dict) -> float:
    x0, y0, x1, y1 = EXAMPLE["crop"]
    return (x1 - x0) / (y1 - y0)


def thumbs(d: dict, key):
    return [nb for nb in d["neighbours"][key] if nb.get("thumb") is not None]


# ------------------------------------------------------------------------------------------------- figure

def draw(d: dict, out_dir: Path, stem: str, gamma_c=MUTED, alarm_pad=(0.015, 0.012)):
    """Contrast-centred: the query between its nearest stored failures and normal windows in a similarity view
    (radius = 1 - cosine similarity to z_t, real; angles schematic), then the score and the VLM judge."""
    from matplotlib.patches import Arc, Circle

    c = Canvas(EXAMPLE["crop"])

    # (1) query ------------------------------------------------------------------------------------------------
    qx = 0.04
    c.header(qx, r"(1) Query $x_t$")
    fw = 0.58  # frames keep the aspect of the crop
    qb = query_panel(c, d, qx, 2.04, fw, fw / crop_aspect(d), 0.03, [t for t, _ in d["query_frames"]], rows=2)
    c.text(qb[0], qb[1] - 0.1, r"last $L$ = 2 s, every $\Delta$ = 0.5 s")

    # (2) similarity view -----------------------------------------------------------------------------------------
    cx, cy = 3.03, 1.04
    # r = r0 + (s_top - sim) * scale (inches); the scale shrinks if needed so both k-th neighbours stay in view
    F = [nb["sim"] for nb in d["neighbours"]["F"]]
    N = [nb["sim"] for nb in d["neighbours"]["N"]]
    r0, r_max = 0.10, 0.84
    s_top = max(0.50, np.ceil((max(F + N) + 0.02) * 20) / 20)
    scale = min(2.45, (r_max - r0) / (s_top - min(F + N)))
    rad = lambda s: r0 + (s_top - np.asarray(s)) * scale
    s_min = s_top - (r_max - r0) / scale
    c.header(1.42, "(2) Contrast in task memory", memory=True)
    for s_ring, lab in ((0.4, "0.4"), (0.3, "similarity 0.3")):
        c.ax.add_patch(Circle((cx, cy), rad(s_ring), fill=False, ec=LIGHT, lw=0.5, ls=(0, (1.5, 1.5)), zorder=0))
        c.text(cx, cy - rad(s_ring), lab, ha="center", va="center", color=MUTED, zorder=5,
               bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    sim, y = d["sim_all"], d["y_all"]
    rng = np.random.default_rng(0)
    # the rest of the memory within the view: real radii, random angles in the half of its label
    for label, color, (a0, a1), kth in ((1, FAIL_C, (100, 260), min(F)), (0, NORM_C, (-80, 80), min(N))):
        rest = sim[(y == label) & (sim >= s_min) & (sim < kth)]
        ang = np.deg2rad(rng.uniform(a0, a1, len(rest)))
        c.ax.scatter(cx + rad(rest) * np.cos(ang), cy + rad(rest) * np.sin(ang), s=1.5, color=color, alpha=0.35,
                     lw=0, zorder=2)
    # the k nearest of each half; thumbnails for the nearest distinct episodes, at fixed angles near their column
    pos = {}
    for key, color, base, thumb_ang in (("F", FAIL_C, 180, (150, 180, 210)), ("N", NORM_C, 0, (30, 0, -30))):
        half = d["neighbours"][key]
        free = iter(np.linspace(base - 72, base + 72, len(half) + 3))
        k_thumb = 0
        for nb in half:
            if nb.get("thumb") is not None and k_thumb < 3:
                a = thumb_ang[k_thumb]
                k_thumb += 1
            else:
                a = next(free)
                while any(abs(a - t_) < 9 for t_ in thumb_ang):
                    a = next(free)
            a = np.deg2rad(a)
            p = (cx + rad(nb["sim"]) * np.cos(a), cy + rad(nb["sim"]) * np.sin(a))
            pos[(key, nb["rank"])] = p
            c.ax.scatter(*p, s=9, color=color, lw=0.4, ec="white", zorder=4)
        r_k = rad(min(nb["sim"] for nb in half))  # the k-th neighbour: retrieval radius of this half
        c.ax.add_patch(Arc((cx, cy), 2 * r_k, 2 * r_k, theta1=base - 78, theta2=base + 78, ec=color, lw=0.6,
                           ls=(0, (3, 2)), zorder=3))
    c.ax.scatter(cx, cy, s=26, marker="*", color=INK, zorder=6, lw=0)
    c.text(cx, cy - 0.09, "$z_t$", ha="center", va="top", zorder=6)

    tw, tg = 0.64, 0.04
    th = tw / crop_aspect(d)
    cols = ((FAIL_C, "F", 1.42, rf"$F_k(x_t)$: {d['k']} nearest failures", "left"),
            (NORM_C, "N", 4.64 - tw, rf"$N_k(x_t)$: {d['k']} nearest nominal", "right"))
    for color, key, tx, label, side in cols:
        c.text(tx + (0 if side == "left" else tw), 1.98, label, color=color, ha=side)
        for row, nb in enumerate(thumbs(d, key)):
            ty = 1.91 - th - row * (th + tg)
            c.image(tx, ty, tw, th, nb["thumb"], edge=color, tag=f"{nb['sim']:.2f}")
            p = pos[(key, nb["rank"])]
            edge_x = tx + tw if side == "left" else tx
            c.ax.plot([edge_x, p[0]], [ty + th / 2, p[1]], color=color, lw=0.4, alpha=0.8, zorder=3)
    c.text(1.42, 0.12, f"mean {num(d['fk_mean'])}", color=FAIL_C)
    c.text(4.64, 0.12, f"mean {num(d['nk_mean'])}", color=NORM_C, ha="right")
    c.text(cx, 0.12, "new episode: append its windows", ha="center", color=MUTED)
    c.arrow((qb[0] + qb[2] + 0.01, cy), (1.40, cy))
    c.text((qb[0] + qb[2] + 1.40) / 2, cy + 0.08, r"$\varphi$", ha="center")

    # (3) score and (4) VLM ------------------------------------------------------------------------------------
    sx = 4.80
    c.header(sx, "(3) Contrastive score")
    formula(c, sx, 1.99, d, size=7.5, dy=0.19, indent=0.12, gamma_c=gamma_c)
    score_plot(c, d, sx + 0.22, 0.71, W - sx - 0.22 - 0.32, 0.83, gamma_c=gamma_c, alarm_pad=alarm_pad)
    vlm_box(c, d, sx, 0.03, W - sx - 0.04, 0.38, title="(4) VLM judge")
    c.save(out_dir, stem)



def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--font-dir", type=Path, default=None, help="folder with Times New Roman .ttf files")
    a = p.parse_args()
    setup_fonts(*([a.font_dir] if a.font_dir else []))
    d = compute()
    print({k: d[k] for k in ("task", "episode", "fold", "gamma", "alarms", "onset", "query_t", "query_score",
                             "fk_mean", "nk_mean", "vlm")})
    draw(d, a.out, "overview_spill")


if __name__ == "__main__":
    main()
