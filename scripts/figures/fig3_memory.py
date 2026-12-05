"""Fig. 3 (editing the memory): four panels from the tables of step 4 (scripts/04_memory_experiments.py summarize)
and the full-memory CMR value of step 3. Values are failures detected at 1 false alarm / min, averaged over tasks per
dataset; (b)-(d) average the four datasets.
  (a) memory_storeback.csv     a failure type is removed from memory and n of its examples stored back (per dataset,
                               mean over task / type pairs)
  (b) memory_budget.csv        all failures kept, nominal windows thinned by three rules; dashed: all nominal windows
      memory_fail_budget.csv   kept, failure events cut at random. At 100% every rule keeps the full memory.
  (c) memory_fail_select.csv   all nominal windows kept, 10% / 25% of the failure events chosen by four rules
  (d) memory_episodes.csv      whole episodes kept by the novelty rule or at random; x = the share of episodes kept,
      memory_episodes_share_log.csv   averaged over the four development task sets; 100% = the full memory

  python scripts/figures/fig3_memory.py [--out figures]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from memjudge import paths  # noqa: E402
from memjudge.viz import INK, save, setup_fonts  # noqa: E402

Y = "curve/detected@1.0"
W, H = 7.0, 1.75

# Okabe-Ito colours (colour-blind safe); markers differ too, so series stay apart in grayscale
DATASETS = {"vifailback": ("ViFailback", "#0072B2", "o"), "agibot": ("AgiBot", "#D55E00", "s"),
            "botfails": ("BotFails", "#009E73", "^"), "robovad": ("RoboVAD", "#E69F00", "D")}
# selection rules, same colour and marker in (b)-(d); "random" (the default) is Fig. 1's blue, drawn thicker
RULES = {"random": ("random", "#257de0", "o"), "stratified": ("one per type", "#CC79A7", "v"),
         "kcenter": ("most diverse", "#009E73", "s"), "novelty": ("most novel", "#E69F00", "D"),
         "hard": ("most failure-like", "#D55E00", "^")}
CUT_FAIL = ("cut failures", "#6E6E6E", "o")
RANDOM_LW = 1.7
HATCHED = {"stratified", "kcenter"}  # hatched bars in (c)
GRID = "#e6e6e6"


def data(tables: Path) -> dict:
    read = lambda name: pd.read_csv(tables / name)
    det = read("detection.csv")
    full = float(det[(det.method == "cmr") & (det.dataset == "mean")][Y].iloc[0])
    sb = read("memory_storeback.csv").astype({"added": str})
    a = {ds: sb[sb.dataset == ds].set_index("added")[Y].reindex(["0", "1", "3", "10", "all"]) for ds in DATASETS}

    bud = read("memory_budget.csv")
    bud = bud[bud.dataset == "mean"].pivot_table(index="fraction", columns="select", values=Y)
    bud.loc[1.0] = full  # at 100% every rule keeps the whole memory
    fb = read("memory_fail_budget.csv")
    b = {**{r: bud[r] for r in ("random", "kcenter", "hard")},
         "cut": fb[fb.dataset == "mean"].set_index("fraction")[Y]}

    fs = read("memory_fail_select.csv")
    c = fs[fs.dataset == "mean"].pivot_table(index="fraction", columns="select", values=Y)

    ep = read("memory_episodes.csv")
    ep = ep[ep.dataset == "mean"].pivot_table(index="level", columns="select", values=Y)
    sh = read("memory_episodes_share_log.csv")
    sh = sh[sh.task_set.isin(DATASETS)]  # the development task sets (ViFailback and AgiBot held-out sets excluded)
    share = (sh.episodes_kept / sh.episodes_pool).groupby(sh.level).mean()
    d = {"share": [1.0] + share.reindex(ep.index).tolist(),
         **{r: [full] + ep[r].tolist() for r in ("novelty", "random")}}
    return dict(a=a, b=b, c=c, d=d, full=full)


# ------------------------------------------------------------------------------------------------- plotting

def style(ax, title, ylim, yticks):
    """Title flush with the tick labels, ticks shown as percent, light y grid, no top/right spines."""
    ax.text(-0.2, 1.04, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=INK)
    ax.set_ylim(*ylim)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{t * 100:.0f}" for t in yticks])
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, pad=1.5)


LINE = dict(ms=3.6, mec="white", mew=0.4, zorder=3)


def line(ax, x, y, rule, **kw):
    """One selection-rule line in its colour and marker; random on top and thicker."""
    name, col, mk = RULES[rule]
    ax.plot(x, y, marker=mk, color=col, label=name, lw=RANDOM_LW if rule == "random" else 1.2,
            **{**LINE, "zorder": 4 if rule == "random" else 3}, **kw)


def legend(ax, **kw):
    ax.legend(**{**dict(frameon=False, fontsize=7, handlelength=1.6, handletextpad=0.4, labelspacing=0.25,
                        borderaxespad=0.2, columnspacing=0.8), **kw})


def panel_a(ax, a):
    xs = range(5)
    for ds, (name, col, mk) in DATASETS.items():
        v = a[ds]
        ok = v.notna().to_numpy()
        ax.plot([x for x, k in zip(xs, ok) if k], v[ok].to_numpy(), marker=mk, color=col, label=name, lw=1.2,
                **LINE)
    ax.set_xticks(list(xs), ["0", "1", "3", "10", "all"])
    ax.set_xlim(-0.3, 4.3)
    ax.set_xlabel("Examples of the type stored back", labelpad=1.5)
    style(ax, "(a) Storing a new failure type", (0.2, 0.9), [0.2, 0.4, 0.6, 0.8])
    legend(ax, loc="upper left", ncol=2)


def panel_b(ax, b):
    fr = b["random"].index.tolist()
    xs = range(len(fr))
    for r in ("random", "kcenter", "hard"):
        line(ax, xs, b[r].reindex(fr).to_numpy(), r)
    name, col, mk = CUT_FAIL
    ax.plot(xs, b["cut"].reindex(fr).to_numpy(), marker=mk, color=col, label=name, lw=1.2, dashes=(3, 1.5),
            **{**LINE, "ms": 3.0})
    ax.set_xticks(list(xs), [f"{f * 100:g}" for f in fr])
    ax.set_xlim(-0.3, len(fr) - 0.7)
    ax.set_xlabel("Share kept (%)", labelpad=1.5)
    style(ax, "(b) Memory budget", (0.2, 0.9), [0.2, 0.4, 0.6, 0.8])
    legend(ax, loc="upper left", ncol=2)


def panel_c(ax, c, full):
    rules = ["random", "stratified", "kcenter", "novelty"]
    w = 0.19
    for i, r in enumerate(rules):
        name, col, _ = RULES[r]
        x = [g + (i - 1.5) * w for g in range(len(c.index))]
        hatch = "/////" if r in HATCHED else None  # pairs of equal luminance stay apart in grayscale
        ax.bar(x, c[r].to_numpy(), w * 0.9, color=col, label=name, zorder=3, lw=0, hatch=hatch, edgecolor="white")
    ax.axhline(full, color="#6E6E6E", lw=0.8, ls=(0, (1, 1.2)), zorder=2)
    ax.text(1.48, full - 0.015, "all kept", ha="right", va="top", fontsize=7, color="#666666")
    ax.set_xticks(range(len(c.index)), [f"{f * 100:g}%" for f in c.index])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.5, 1.5)
    ax.set_xlabel("Failure events kept", labelpad=1.5)
    style(ax, "(c) Choosing failures to keep", (0.0, 1.0), [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    legend(ax, loc="upper left", ncol=2, handlelength=0.9)


def panel_d(ax, d):
    order = np.argsort(np.asarray(d["share"]))  # increasing share kept, as in (b)
    xs = range(len(order))
    for r in ("novelty", "random"):
        line(ax, xs, np.asarray(d[r])[order], r)
    ax.set_xticks(list(xs), [f"{np.asarray(d['share'])[i] * 100:.0f}" for i in order])
    ax.set_xlim(-0.3, len(xs) - 0.7)
    ax.set_xlabel("Episodes kept (%)", labelpad=1.5)
    style(ax, "(d) Choosing episodes to keep", (0.5, 0.75), [0.5, 0.55, 0.6, 0.65, 0.7, 0.75])
    legend(ax, loc="lower right")


def figure(v: dict):
    plt.rcParams["hatch.linewidth"] = 0.5
    fig, axs = plt.subplots(1, 4, figsize=(W, H), gridspec_kw=dict(width_ratios=[1, 1.05, 1, 1]))
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.215, top=0.885, wspace=0.3)
    panel_a(axs[0], v["a"])
    panel_b(axs[1], v["b"])
    panel_c(axs[2], v["c"], v["full"])
    panel_d(axs[3], v["d"])
    axs[0].set_ylabel("Failures detected (%)", labelpad=2)
    return fig


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tables", type=Path, default=None, help="default: $OUTPUT_ROOT/tables")
    p.add_argument("--out", type=Path, default=Path("figures"))
    p.add_argument("--font-dir", type=Path, default=None, help="folder with Times New Roman .ttf files")
    a = p.parse_args()
    setup_fonts(*([a.font_dir] if a.font_dir else []))
    v = data(a.tables or paths.tables_root())
    print("(a)\n", pd.DataFrame(v["a"]).T.round(3).to_string())
    print("(b)\n", pd.DataFrame(v["b"]).round(3).to_string())
    print("(c)\n", v["c"].round(3).to_string())
    print("(d)\n", pd.DataFrame(v["d"]).round(3).to_string())
    save(figure(v), a.out, "memory")


if __name__ == "__main__":
    main()
