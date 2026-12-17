"""
Plots for experiment 3. Reads experiment3_results.json (written by exp3.py)
and saves one figure, experiment3.png, next to this file. Works on partial
results: panels show whichever cells have been run.

Run:   python exp3.py     # first (or some cells with --cells)
       python vis3.py

Panels
  a  insider rents vs. the learning-rate ratio (H1), history yes/no, 15 and 31 orders
  b  learned lambda vs. the grid-Kyle lambda, by ratio
  c  learned insider order slope vs. the grid-Kyle slope, by ratio
  d  example paths of lambda and slope over a run (H2)
  e  NashConv (distance from equilibrium), revised block 1: visited states and the worst single state
  f  robustness: slower exploration and synchronous updating next to their main cell
  g  block 1 (mechanism): lambda vs. grid Kyle for each update rule x history level
  h  block 1: the market maker's gap to its own best lambda
  i  block 1: insider rent
  j  block 1: continuation test (lambda before and after the market maker explores again)
  k  block 2b: speed without precision (the slower side updates on 1 round in 10)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "experiment3_results.json"
OUT = HERE / "experiment3.png"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e6e5e0"
BAND = "#f0efec"

HIST_COLOR = {True: SERIES[0], False: SERIES[1]}        # history yes = blue, no = orange
GRID_STYLE = {15: ("-", "o"), 31: ("--", "s")}          # 15 orders solid circles, 31 dashed squares
INSIDER_COLOR, MM_COLOR = SERIES[2], SERIES[3]           # agent identity in panels d and e
# history levels are ordered (how much the agents remember): one blue ramp, light = none, dark = full
LEVEL_COLOR = {"none": "#86b6ef", "price": "#2a78d6", "full": "#104281"}
LEVEL_LABEL = {"none": "no history", "price": "price only", "full": "full (insider sees last λ)"}
RULES = ["A", "S", "M", "I"]
RULE_LABEL = {"A": "A\nboth async", "S": "S\nboth sync", "M": "M\nMM sync", "I": "I\ninsider sync"}


def style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _stat(cell, key):
    s = cell["summary"].get(key)
    return None if not s else (100 * s["mean"], 100 * s["ci95"][0], 100 * s["ci95"][1])


def panel_by_ratio(ax, cells, key, letter, title, ylabel, legend=False):
    """One line per (history, grid) across the three learning-rate ratios."""
    ax.axhline(0, color=MUTED, linewidth=1)
    drawn = False
    for hist in (True, False):
        for n_x in (15, 31):
            pts = sorted([c for c in cells.values() if c["group"] == "main" and c["hist"] == hist
                          and c["n_x"] == n_x and c["summary"].get(key)], key=lambda c: c["ratio"])
            if not pts:
                continue
            ls, mk = GRID_STYLE[n_x]
            off = (-0.04 if hist else 0.04) + (-0.015 if n_x == 15 else 0.015)
            xs = [c["ratio"] * 10 ** off for c in pts]
            st = [_stat(c, key) for c in pts]
            ax.errorbar(xs, [s[0] for s in st], yerr=[[s[0] - s[1] for s in st], [s[2] - s[0] for s in st]],
                        color=HIST_COLOR[hist], linestyle=ls, marker=mk, markersize=6, linewidth=2, capsize=0,
                        label=f"history {'yes' if hist else 'no'}, {n_x} orders")
            for c, x, s in zip(pts, xs, st):
                n, N = c["summary"]["n_converged"], c["summary"]["n_seeds"]
                if n < N:
                    ax.annotate(f"{n}/{N}", (x, s[0]), xytext=(7, 0), textcoords="offset points",
                                va="center", fontsize=7.5, color=INK_2)
            drawn = True
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10], ["0.1\nslow market maker", "1", "10\nslow insider"])
    ax.minorticks_off()
    ax.set_xlim(0.06, 17)
    ax.set_xlabel("Learning-rate ratio, market maker ÷ insider (labels: converged seeds, if not all)",
                  color=INK_2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    if drawn and legend:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    style(ax, f"{letter}  {title}")


def panel_paths(ax, cells):
    """Lambda and slope relative to their targets over one example run."""
    pref = ["ratio=1,n_x=15,hist=yes", "ratio=0.1,n_x=15,hist=yes", "ratio=10,n_x=15,hist=yes"]
    name = next((n for n in pref if n in cells), None) or next(iter(cells), None)
    if not name:
        style(ax, "d  Example run")
        return
    cell = cells[name]
    run = next((r for r in cell["runs"] if "path_lam" in r), None)
    if run is None:
        style(ax, "d  Example run")
        return
    f = run["path_block_rounds"]
    x = (np.arange(len(run["path_lam"])) + 0.5) * f / 1e6
    tg = cell["targets"]
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.plot(x, 100 * (np.array(run["path_lam"]) / tg["target_lam"] - 1), color=MM_COLOR, linewidth=1.8,
            label="λ played (market maker) vs. grid Kyle")
    ax.plot(x, 100 * (np.array(run["path_slope"]) / tg["target_slope"] - 1), color=INSIDER_COLOR, linewidth=1.8,
            label="Order slope (insider) vs. grid Kyle")
    ax.axvline(cell["t_explore"] / 1e6, color=INK_2, linewidth=1, linestyle=":")
    ax.text(cell["t_explore"] / 1e6, ax.get_ylim()[1], " exploration below 1%", fontsize=8, color=INK_2, va="top")
    ax.set_xlabel(f"Rounds (millions) · cell {name} · seed {run['seed']}", color=INK_2, fontsize=9)
    ax.set_ylabel("Gap from grid-Kyle value (%), averaged per block", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper right", bbox_to_anchor=(0.98, 0.93))
    style(ax, "d  One run over time: settle or cycle? (H2)")


def panel_nashconv(ax, cells):
    names = [n for n in cells if cells[n].get("group") == "block1" and cells[n]["summary"].get("nashconv")]
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        s = cells[n]["summary"]
        for key, color, dy in (("eps_insider", INSIDER_COLOR, 0.15), ("eps_mm", MM_COLOR, -0.15)):
            st, worst = s.get(key), s.get(key + "_all_max")
            if st:
                ax.errorbar(st["mean"], yi + dy, xerr=[[st["mean"] - st["ci95"][0]], [st["ci95"][1] - st["mean"]]],
                            fmt="o", markersize=5, color=color, ecolor=color, elinewidth=1.5, capsize=0,
                            label=("insider ε, visited states" if key == "eps_insider" else
                                   "market maker ε, visited states") if yi == y[0] else None)
            if worst:
                ax.plot(worst["mean"], yi + dy, marker="o", markersize=6, markerfacecolor="none",
                        markeredgecolor=color, linestyle="none",
                        label=("worst single state (all states)" if key == "eps_insider" else None)
                        if yi == y[0] else None)
    short = [n.replace(",ratio=1,n_x=15", "").replace("upd=", "").replace("hist=", "") for n in names]
    ax.set_yticks(y, short, fontsize=8)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Per-round gain from switching to the best response (symlog scale)", color=INK_2, fontsize=9)
    ax.grid(axis="y", visible=False)
    if names:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower right")
    style(ax, "e  Distance from equilibrium, block 1")


def panel_robust(ax, cells):
    groups = [("main", "ratio=1,n_x=15,hist={}"), ("slower exploration", "slow_explore,hist={}"),
              ("synchronous", "sync,hist={}")]
    ax.axhline(0, color=MUTED, linewidth=1)
    for gi, (label, pat) in enumerate(groups):
        for hist, dx in (("yes", -0.12), ("no", 0.12)):
            c = cells.get(pat.format(hist))
            if not c:
                continue
            for key, mk, dd in (("rent", "o", -0.05), ("lam_error", "D", 0.05)):
                st = _stat(c, key)
                if st:
                    ax.errorbar(gi + dx + dd, st[0], yerr=[[st[0] - st[1]], [st[2] - st[0]]], fmt=mk, markersize=6,
                                color=HIST_COLOR[hist == "yes"], elinewidth=1.5, capsize=0,
                                label=f"{'insider rent' if key == 'rent' else 'λ error'}, history {hist}"
                                if gi == 0 else None)
    ax.set_xticks(range(len(groups)), [g[0] for g in groups])
    ax.set_xlim(-0.5, len(groups) - 0.5)
    ax.set_ylabel("% vs. grid Kyle (circles: insider rent · diamonds: λ)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.09),
                  ncol=2)
    style(ax, "f  Robustness at ratio 1, 15 orders")


def _block1(cells):
    """Block 1 cells keyed by (update rule, history level)."""
    return {(c["update_rule"], c["history"]): c for c in cells.values()
            if c.get("group") == "block1" and "mm_alpha" not in c["name"]}


def panel_grid(ax, cells, key, letter, title, ylabel, legend=False):
    b1 = _block1(cells)
    ax.axhline(0, color=MUTED, linewidth=1)
    for li, level in enumerate(["none", "price", "full"]):
        for ri, rule in enumerate(RULES):
            c = b1.get((rule, level))
            st = _stat(c, key) if c else None
            if st:
                ax.errorbar(ri + (li - 1) * 0.22, st[0], yerr=[[st[0] - st[1]], [st[2] - st[0]]], fmt="o",
                            markersize=6, color=LEVEL_COLOR[level], elinewidth=1.5, capsize=0,
                            label=LEVEL_LABEL[level])
    ax.set_xticks(range(len(RULES)), [RULE_LABEL[r] for r in RULES], fontsize=8.5)
    ax.set_xlim(-0.5, len(RULES) - 0.5)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if legend and b1:
        handles, labels = ax.get_legend_handles_labels()
        seen = {}
        for h, l in zip(handles, labels):
            seen.setdefault(l, h)
        ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=8, labelcolor=INK_2, loc="lower left")
    style(ax, f"{letter}  {title}")


def panel_continuation(ax, res):
    cont = res.get("continuation", {})
    names = [n for n in cont if n.startswith("upd=")]
    variants = [("before", MUTED, "o", "main run"), ("mm_reexplores", SERIES[0], "o", "insider frozen, MM explores again"),
                ("both_learn_mm_reexplores", SERIES[1], "D", "both learn, MM explores again")]
    ax.axhline(0, color=MUTED, linewidth=1)
    for xi, n in enumerate(names):
        for vi, (key, color, mk, label) in enumerate(variants):
            s = cont[n]["summary"].get(key, {}).get("lam_error")
            if s:
                ax.errorbar(xi + (vi - 1) * 0.22, 100 * s["mean"], yerr=[[100 * (s["mean"] - s["ci95"][0])],
                            [100 * (s["ci95"][1] - s["mean"])]], fmt=mk, markersize=5.5, color=color,
                            elinewidth=1.5, capsize=0, label=label if xi == 0 else None)
    short = [n.replace(",ratio=1,n_x=15", "").replace("upd=", "").replace("hist=", "").replace(",", " · ")
             .replace(" · mm_alpha=sync", " · MM α 0.001") for n in names]
    ax.set_xticks(range(len(names)), short, fontsize=7.5, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_ylabel("λ vs. grid Kyle (%)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if names:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="lower left")
    style(ax, "j  Continuation test, block 1 (cells with an asynchronous agent)")


def panel_speed(ax, cells):
    b1 = _block1(cells)
    ax.axhline(0, color=MUTED, linewidth=1)
    xs = {0.1: 0, 1.0: 1, 10.0: 2}
    for rule, ls in (("A", "-"), ("M", "--")):
        for level in ("none", "full"):
            pts = []
            for r in (0.1, 1.0, 10.0):
                c = b1.get((rule, level)) if r == 1.0 else next(
                    (c for c in cells.values() if c.get("group") == "block2b" and c["update_rule"] == rule
                     and c["history"] == level and c.get("speed_ratio") == r), None)
                st = _stat(c, "rent") if c else None
                if st:
                    pts.append((xs[r], *st))
            if pts:
                p = np.array(pts)
                ax.errorbar(p[:, 0], p[:, 1], yerr=[p[:, 1] - p[:, 2], p[:, 3] - p[:, 1]], fmt="o", linestyle=ls,
                            markersize=5.5, color=LEVEL_COLOR[level], elinewidth=1.5, capsize=0,
                            label=f"rule {rule}, {LEVEL_LABEL[level]}")
    for level, name in (("full", "ratio={},n_x=15,hist=yes"), ("none", "ratio={},n_x=15,hist=no")):
        pts = [(xs[r], _stat(cells.get(name.format(f"{r:g}")), "rent")) for r in (0.1, 1.0, 10.0)]
        pts = [(x, s[0]) for x, s in pts if s]
        if pts:
            p = np.array(pts)
            ax.plot(p[:, 0], p[:, 1], marker="o", markersize=5, markerfacecolor="none", linestyle=":",
                    color=LEVEL_COLOR[level], label=f"block 2 (rule A, slower = smaller α), {LEVEL_LABEL[level]}")
    ax.set_xticks([0, 1, 2], ["0.1\n(MM slower)", "1", "10\n(insider slower)"])
    ax.set_xlim(-0.4, 2.4)
    ax.set_xlabel("Learning-speed ratio, market maker over insider", color=INK_2, fontsize=9)
    ax.set_ylabel("Insider profit vs. grid Kyle (%)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  ncol=2)
    style(ax, "k  Speed without precision (block 2b): slower side updates 1 round in 10")


def main():
    if not RESULTS.exists():
        raise SystemExit("experiment3_results.json not found: run `python exp3.py` first.")
    res = json.loads(RESULTS.read_text())
    cells = res.get("cells", {})
    fig, axes = plt.subplots(6, 2, figsize=(13, 30), facecolor=SURFACE)
    panel_by_ratio(axes[0, 0], cells, "rent", "a", "Insider rent vs. grid Kyle (H1)", "Insider profit vs. grid Kyle (%)")
    panel_by_ratio(axes[0, 1], cells, "lam_error", "b", "Learned λ vs. grid Kyle", "λ vs. grid Kyle (%)")
    panel_by_ratio(axes[1, 0], cells, "slope_error", "c", "Insider order slope vs. grid Kyle",
                   "Order slope vs. grid Kyle (%)", legend=True)
    panel_paths(axes[1, 1], cells)
    panel_nashconv(axes[2, 0], cells)
    panel_robust(axes[2, 1], cells)
    panel_grid(axes[3, 0], cells, "lam_error", "g", "Block 1: λ vs. grid Kyle", "λ vs. grid Kyle (%)", legend=True)
    panel_grid(axes[3, 1], cells, "lam_gap_to_best_pct", "h", "Block 1: market maker's gap to its own best λ",
               "Learned λ vs. its own best λ (%)")
    panel_grid(axes[4, 0], cells, "rent", "i", "Block 1: insider rent", "Insider profit vs. grid Kyle (%)")
    panel_continuation(axes[4, 1], res)
    panel_speed(axes[5, 0], cells)
    axes[5, 1].axis("off")
    s = res["settings"]["alphas_from"]
    fig.suptitle(f"Experiment 3: both sides learn  ·  {len(cells)} cells run", x=0.03, ha="left",
                 fontsize=15, color=INK, y=0.999)
    fig.text(0.03, 0.987, f"Base α = {min(s['insider']['alpha'], s['mm']['alpha']):g} for both at ratio 1; "
             f"slower side α ÷ 10 at ratios 0.1 and 10; synchronous α = {s['sync']['alpha']:g}; K = 3  ·  "
             f"means and 95% CIs over converged seeds  ·  panels a–c share the legend in c; g–i the legend in g", fontsize=9.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.984), h_pad=3, w_pad=3)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"Saved {OUT.name}")


if __name__ == "__main__":
    main()
