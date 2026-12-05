"""Fig. 2 (similarity plane): every evaluated window of one task as a point (X, Y), X = its mean similarity to the 10
nearest stored nominal windows, Y = its mean similarity to the 10 nearest stored failure windows. Each score is a
straight cut of this plane at its threshold matched to 1 false alarm / min (thin lines: 2 false alarms / min):

  successes only (nearest nominal)   score = -X       vertical line
  failures only (nearest failures)   score = Y        horizontal line
  CMR                                score = Y - X    diagonal line

X and Y are read back from the saved per-window scores of step 2 (successes_only = -X, failures_only = Y, cmr = Y - X,
checked); thresholds and "failures detected" are the primary metric (eval.curve's sweep; of the thresholds reaching
the best detection, the lowest is drawn). Task choice (a rule, not hand-picked): within AgiBot World and BotFails, the
task whose gap (CMR minus the weaker single-half score there, failures detected at 1 FA/min) is closest to the
dataset's median gap; of the two middle tasks, the one with the larger gap.

  python scripts/figures/fig2_simplane.py [--out figures]          (CPU, a few minutes; Times New Roman, Ghostscript)
"""

from __future__ import annotations

from memjudge.paths import limit_threads

limit_threads()

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from memjudge import eval as ev  # noqa: E402
from memjudge import paths  # noqa: E402
from memjudge.data import DATASET_OF, TASK_SETS  # noqa: E402
from memjudge.viz import FAIL_C, INK, MUTED, NORM_C, save, setup_fonts  # noqa: E402

DS_NAME = {"vifailback": "ViFailback", "agibot": "AgiBot World", "botfails": "BotFails", "robovad": "RoboVAD"}
STEMS = {"succ": "successes_only", "fail": "failures_only", "cmr": "cmr"}
BUDGET, BUDGET2 = 1.0, 2.0  # false alarms per minute: the primary operating point, and the thin lines
# method -> (legend name, colour, line width, dashes); CMR black and thicker
LINES = {"cmr": ("CMR (ours)", INK, 1.4, None),
         "succ": ("Successes only", "#0072B2", 0.9, (4, 1.6)),
         "fail": ("Failures only", "#D55E00", 0.9, (1.2, 1.2))}
NOM_C, FAILW_C = NORM_C, FAIL_C


# ------------------------------------------------------------------------------------------------- data

def matched(te: list, budgets=(BUDGET, BUDGET2)) -> dict:
    """eval.curve's sweep for one task, per budget: (detected, threshold drawn, false alarms / min there); of the
    thresholds with the best detection, the lowest."""
    best = {b: (0.0, np.nan, np.nan) for b in budgets}
    for thr in ev.curve_grid(te):
        m = ev.evaluate(te, lambda e, thr=thr: thr)
        for b in budgets:
            d = best[b]
            if m["false_alarms_per_min"] <= b + 1e-9 and (m["detected"] > d[0] or np.isnan(d[1])
                                                          or (m["detected"] == d[0] and thr < d[1])):
                best[b] = (m["detected"], float(thr), m["false_alarms_per_min"])
    return best


def task_job(item):
    runs, ts, task = item
    return ts, task, {k: matched([e for e in ev.load_run(Path(runs) / ts / s) if e.task == task])
                      for k, s in STEMS.items()}


def windows(runs: Path, ts: str) -> pd.DataFrame:
    cols = ["fold", "task", "ep", "t", "score", "label"]
    w = {k: pd.read_parquet(runs / ts / f"{s}.windows.parquet", columns=cols) for k, s in STEMS.items()}
    for k in ("fail", "cmr"):
        assert (w[k][["ep", "t"]].to_numpy() == w["succ"][["ep", "t"]].to_numpy()).all()
    d = w["succ"][["fold", "task", "ep", "t", "label"]].assign(task=lambda x: x.task.astype(str))
    d["X"], d["Y"], d["s"] = -w["succ"].score.to_numpy(), w["fail"].score.to_numpy(), w["cmr"].score.to_numpy()
    err = np.abs(d.s - (d.Y - d.X)).max()
    assert err < 1e-6, f"{ts}: CMR != Y - X (max error {err})"
    return d


def load_all(runs: Path, jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    sets = [ts for ts in TASK_SETS if DATASET_OF[ts] in ("agibot", "botfails")]
    W = pd.concat([windows(runs, ts).assign(task_set=ts) for ts in sets], ignore_index=True)
    items = [(str(runs), ts, task) for ts, g in W.groupby("task_set") for task in sorted(g.task.unique())]
    rows = []
    with ProcessPoolExecutor(jobs) as ex:
        for ts, task, out in ex.map(task_job, items):
            r = {"task_set": ts, "dataset": DATASET_OF[ts], "task": task}
            for k, per_budget in out.items():
                for b, pre in ((BUDGET, ""), (BUDGET2, "2")):
                    det, thr, fa = per_budget[b]
                    r |= {f"det{pre}_{k}": det, f"thr{pre}_{k}": thr, f"fa{pre}_{k}": fa}
            rows.append(r)
    T = pd.DataFrame(rows)
    T["gap_succ"] = T.det_cmr - T.det_succ
    T["gap_fail"] = T.det_cmr - T.det_fail
    return W, T


def choose(T: pd.DataFrame, dataset: str, gap: str) -> pd.Series:
    """The task of `dataset` whose gap is closest to the median gap; ties (the two middle tasks) go to the larger gap."""
    d = T[T.dataset == dataset].copy()
    med = d[gap].median()
    d["dist"] = (d[gap] - med).abs().round(9)
    r = d.sort_values(["dist", gap], ascending=[True, False]).iloc[0]
    print(f"{dataset}: median {gap} = {med:.3f}; chosen {r.task} ({r[gap]:.3f})")
    return r


# ------------------------------------------------------------------------------------------------- plotting

def data_range(v, pad=0.015):
    return np.quantile(v, 0.001) - pad, np.quantile(v, 0.999) + pad


def span_of(*gs) -> float:
    """Common side length (both axes, every panel) so all panels share one scale and are square."""
    return max(max(np.diff(data_range(g.X))[0], np.diff(data_range(g.Y))[0]) for g in gs)


def axis_limits(v, span):
    lo, hi = data_range(v)
    lo = lo - (span - (hi - lo)) / 2
    lo = np.floor(lo * 40) / 40
    return lo, lo + np.ceil(span * 40) / 40


# the same baselines at 2 false alarms / min: same colour, thinner, lighter, another dash
LINES2 = {"succ": (0.6, 0.6, (2.2, 1.0, 0.6, 1.0)), "fail": (0.6, 0.6, (4.5, 1.8))}  # lw, alpha, dashes


def cut(ax, key, thr, xl, yl, second=False):
    """Decision boundary of one monitor at its threshold (the axes clip it); second=True: the thin 2 FA/min style."""
    name, col, lw, dash = LINES[key]
    alpha = 1.0
    if second:
        lw, alpha, dash = LINES2[key]
    if key == "succ":
        xs, ys = [-thr, -thr], [yl[0] - 1, yl[1] + 1]
    elif key == "fail":
        xs, ys = [xl[0] - 1, xl[1] + 1], [thr, thr]
    else:
        xs = [xl[0] - 1, xl[1] + 1]
        ys = [x + thr for x in xs]
    kw = dict(color=col, lw=lw, alpha=alpha, zorder=4 if second else 5, solid_capstyle="butt")
    if dash:
        kw["dashes"] = dash
    ax.plot(xs, ys, **kw)


def shade(ax, key, thr, xl, yl, alpha=0.07, color=None):
    """Light fill of one monitor's alarm side."""
    col = color or LINES[key][1]
    x0, x1, y1 = xl[0] - 1, xl[1] + 1, yl[1] + 1
    if key == "succ":
        ax.fill_between([x0, -thr], yl[0] - 1, y1, color=col, alpha=alpha, lw=0, zorder=0)
    elif key == "fail":
        ax.fill_between([x0, x1], thr, y1, color=col, alpha=alpha, lw=0, zorder=0)
    else:
        ax.fill_between([x0, x1], [x0 + thr, x1 + thr], y1, color=col, alpha=alpha, lw=0, zorder=0)


def line_xy(key, thr, xl, yl, n=200):
    """Points along a cut inside the axes (data coordinates)."""
    if key == "succ":
        return np.c_[np.full(n, -thr), np.linspace(*yl, n)]
    if key == "fail":
        return np.c_[np.linspace(*xl, n), np.full(n, thr)]
    x = np.linspace(*xl, n)
    xy = np.c_[x, x + thr]
    return xy[(xy[:, 1] >= yl[0]) & (xy[:, 1] <= yl[1])]


def place_labels(ax, g, specs: list, size):
    """specs: [(line key, threshold, text, alpha, anchors)] in priority order. Each label goes next to one of its
    anchor lines (thresholds of the same cut, its own line first), where it covers the fewest windows, never on
    another label, another line or outside the axes. Candidates slide along the lines on both sides; costs are
    counted in display space. A 2 FA/min label ("2/min: ...") may sit by the same baseline's 1 FA/min line when the
    narrow band between the two has no room: its prefix and tint say which line it belongs to. A vertical line's label
    may also sit just above the top of the axes, over the line (like a tick label), when nothing inside is free."""
    fig = ax.figure
    ax.apply_aspect()
    rend = fig.canvas.get_renderer()
    xl, yl = ax.get_xlim(), ax.get_ylim()
    to_disp = ax.transData.transform
    pts = to_disp(g[["X", "Y"]].to_numpy())
    box_ax = ax.get_window_extent(rend)
    lines = [to_disp(line_xy(k, thr, xl, yl)) for k, thr, *_ in specs]
    taken = [t.get_window_extent(rend) for t in (ax.title, ax._left_title) if t.get_text()]
    fig_box = fig.bbox
    ox, oy = 0.012 * (xl[1] - xl[0]), 0.012 * (yl[1] - yl[0])
    for j, (k, thr0, text, alpha, anchors) in enumerate(specs):
        col = LINES[k][1]
        bold = k == "cmr"
        cands = []
        for thr, f in ((t, f) for t in anchors for f in np.linspace(0.04, 0.96, 47)):
            if k == "succ":  # beside the vertical line, upright or along it (rotated, narrower)
                y = yl[0] + f * (yl[1] - yl[0])
                cands += [(-thr - ox, y, "right", "center", 0), (-thr + ox, y, "left", "center", 0),
                          # rotated 90 degrees with rotation_mode "anchor": the text's bottom faces right
                          (-thr - ox / 2, y, "center", "bottom", 90), (-thr + ox / 2, y, "center", "top", 90)]
                if f == 0.04:  # above the axes, over the line
                    cands += [(-thr, yl[1] + 1.5 * oy, ha, "bottom", 0) for ha in ("center", "left", "right")]
                if len(anchors) == 2 and thr == anchors[0]:  # rotated, centred in the band between 2/min and 1/min
                    cands.append((-(anchors[0] + anchors[1]) / 2, y, "center", "center", 90))
            elif k == "fail":
                x = xl[0] + f * (xl[1] - xl[0])
                cands += [(x, thr + oy, ha, "bottom", 0) for ha in ("center", "left", "right")]
                cands += [(x, thr - oy, ha, "top", 0) for ha in ("center", "left", "right")]
            else:
                x = xl[0] + f * (xl[1] - xl[0])
                cands += [(x - ox, x + thr + oy, "right", "bottom", 0), (x + ox, x + thr - oy, "left", "top", 0)]
        best = None
        for i, (x, y, ha, va, rot) in enumerate(cands):
            t = ax.text(x, y, text, ha=ha, va=va, fontsize=size, fontweight="bold" if bold else "normal",
                        rotation=rot, rotation_mode="anchor")
            bb = t.get_window_extent(rend)
            pad = 1.0 * fig.dpi / 72  # 1 pt clearance on every side
            bb = type(bb).from_extents(bb.x0 - pad, bb.y0 - pad, bb.x1 + pad, bb.y1 + pad)
            t.remove()
            above = y > yl[1]
            frame = fig_box if above else box_ax
            if not (frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1):
                continue
            if above and bb.y0 < box_ax.y1:
                continue
            inside = lambda P: int(((P[:, 0] >= bb.x0) & (P[:, 0] <= bb.x1) & (P[:, 1] >= bb.y0)
                                    & (P[:, 1] <= bb.y1)).sum())
            cost = inside(pts) + 1000 * sum(inside(L) for jj, L in enumerate(lines) if jj != j)
            cost += 1000 * sum(bb.overlaps(o) for o in taken) + 1e-3 * i + 0.5 * bool(rot) + 0.8 * above  # inside, upright first
            if best is None or cost < best[0]:
                best = (cost, x, y, ha, va, rot, bb)
        cost, x, y, ha, va, rot, bb = best
        taken.append(bb)
        ax.text(x, y, text, ha=ha, va=va, fontsize=size, color=col, alpha=alpha, zorder=7, clip_on=False,
                fontweight="bold" if bold else "normal", rotation=rot, rotation_mode="anchor",
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85))
        print(f"  label {k} {text!r}: covers {int(cost) % 1000} windows" + (" (CONFLICT)" if cost >= 1000 else ""))


def points(ax, g, s_nom=None, s_fail=None):
    """Every evaluated window: nominal as small blue dots, failing as red-orange triangles on top."""
    nom, pos = g[g.label == 0], g[g.label == 1]
    s_nom = s_nom or (1.0 if len(nom) > 4000 else 1.6)
    s_fail = s_fail or (2.6 if len(pos) > 1000 else 3.4)
    ax.scatter(nom.X, nom.Y, s=s_nom, color=NOM_C, alpha=0.3, lw=0, zorder=2, rasterized=True)
    ax.scatter(pos.X, pos.Y, s=s_fail, marker="^", color=FAILW_C, alpha=0.55, lw=0, zorder=3, rasterized=True)


def ticks_of(lim, step):
    t = np.arange(np.ceil(lim[0] / step - 1e-9) * step, lim[1] + 1e-9, step)
    return t, [f"{v:.1f}".replace("-", "\u2212") if abs(v) > 1e-9 else "0" for v in t]


def style(ax, xl, yl, xlabel=True, ylabel=True, step=0.1):
    ax.set_xlim(*xl)
    ax.set_ylim(*yl)
    ax.set_aspect("equal")  # 45 degrees means equal weight on both similarities
    for setter, lim in ((ax.set_xticks, xl), (ax.set_yticks, yl)):
        setter(*ticks_of(lim, step))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, pad=1.5)
    if xlabel:
        ax.set_xlabel("Similarity to nearest nominal", labelpad=1.5)
    if ylabel:
        ax.set_ylabel("Similarity to nearest failures", labelpad=1.5)


def pct(v):
    return f"{100 * v:.0f}%"


def task_windows(W, r):
    return W[(W.task_set == r.task_set) & (W.task == r.task) & (W.label >= 0)]


def combined(ax, g, r, span, title=None, ylabel=True, size=6.5, second=()):
    """One task, all three cuts at their own matched threshold, CMR's alarm side shaded; the percentage labels go where
    they cover no window, line or other label (place_labels). second: baselines also drawn at 2 FA/min."""
    xl, yl = axis_limits(g.X, span), axis_limits(g.Y, span)
    shade(ax, "cmr", r.thr_cmr, xl, yl, alpha=0.06)
    points(ax, g)
    texts = {k: pct(r[f"det_{k}"]) for k in ("succ", "fail", "cmr")}
    for k in ("succ", "fail", "cmr"):
        cut(ax, k, r[f"thr_{k}"], xl, yl)
    for k in second:  # baselines at 2 FA/min (thin)
        cut(ax, k, r[f"thr2_{k}"], xl, yl, second=True)
    style(ax, xl, yl, ylabel=ylabel)
    if title:
        ax.set_title(title, fontsize=7, color=INK, pad=3, loc="left")
    specs = [(k, r[f"thr_{k}"], texts[k], 1.0, [r[f"thr_{k}"]]) for k in ("cmr", "succ", "fail")]
    specs += [(k, r[f"thr2_{k}"], f"2/min: {pct(r[f'det2_{k}'])}", 0.8, [r[f"thr2_{k}"], r[f"thr_{k}"]])
              for k in second]
    place_labels(ax, g, specs, size)
    return xl, yl


def fig_legend(fig, y, lines=True, points_=True, fontsize=6.5, ncol=None, x=0.5, thin=False):
    h = []
    if points_:
        h += [Line2D([], [], ls="", marker="o", ms=2.4, color=NOM_C, alpha=0.8, label="nominal window"),
              Line2D([], [], ls="", marker="^", ms=3.0, color=FAILW_C, alpha=0.9, label="failing window")]
    if lines:
        for k in ("succ", "fail", "cmr"):
            name, col, lw, dash = LINES[k]
            h.append(Line2D([], [], color=col, lw=lw, dashes=dash or (None, None), label=name))
        if thin:
            h.append(Line2D([], [], color=MUTED, lw=0.6, alpha=0.8, dashes=(4.5, 1.8), label="thin: 2 FA/min"))
    fig.legend(handles=h, loc="center", bbox_to_anchor=(x, y), ncol=ncol or len(h), frameon=False,
               fontsize=fontsize, handlelength=1.8, handletextpad=0.35, columnspacing=0.9, borderaxespad=0)


def figure(W, ra, rb, width=3.5):
    """Two panels side by side, an AgiBot World task and a BotFails task, both baselines also at 2 FA/min."""
    fig, axs = plt.subplots(1, 2, figsize=(width, width * 0.62))
    fig.subplots_adjust(left=0.105, right=0.99, bottom=0.13, top=0.83, wspace=0.22)
    span = span_of(task_windows(W, ra), task_windows(W, rb))
    for i, (ax, r) in enumerate(zip(axs, (ra, rb))):
        combined(ax, task_windows(W, r), r, span, title=f"({'ab'[i]}) {DS_NAME[r.dataset]}", ylabel=i == 0, size=6,
                 second=("succ", "fail"))
    fig_legend(fig, 0.975, lines=False, fontsize=6)
    fig_legend(fig, 0.93, points_=False, fontsize=5.6, thin=True)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=None, help="default: $OUTPUT_ROOT/runs/main")
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--font-dir", type=Path, default=None, help="folder with Times New Roman .ttf files")
    p.add_argument("--jobs", type=int, default=24)
    a = p.parse_args()
    setup_fonts(*([a.font_dir] if a.font_dir else []))
    W, T = load_all(a.runs or paths.runs_root() / "main", a.jobs)
    ra, rb = choose(T, "agibot", "gap_succ"), choose(T, "botfails", "gap_fail")
    for r in (ra, rb):
        print(f"{r.dataset} {r.task}: " + ", ".join(f"{k} {pct(r[f'det_{k}'])} @1 / {pct(r[f'det2_{k}'])} @2"
                                                    for k in ("succ", "fail")) + f", CMR {pct(r.det_cmr)} @1")
    save(figure(W, ra, rb), a.out, "simplane", dpi=600)


if __name__ == "__main__":
    main()
