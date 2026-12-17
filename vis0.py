"""
Plots for experiment 0. Reads experiment0_results.json (written by exp0.py)
and saves one figure, experiment0.png, next to this file.

Run:   python exp0.py      # first, to produce the results
       python vis0.py

Panels
  a  Part A: is each simulated average within 3 standard errors of Kyle's formula?
  b  Part B: the insider's grid orders for each value of v vs. Kyle's straight line
  c  Part B: how far each grid benchmark sits from theory, default grid (15 orders, 30 lambdas),
     with the number of equilibria on that grid under each case
  d  Part B: the same, experiment 4 grid (31 orders, 60 lambdas)
  e  Part C: insider profit across seeds (one insider on the default grid,
     two insiders on the experiment 4 grid)
  f  Part C: measured seed-to-seed spread vs. the formula's prediction
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "experiment0_results.json"
OUT = HERE / "experiment0.png"

# Colors (reference palette, light mode): series in fixed order, text in ink, never series color
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e6e5e0"
BAND = "#f0efec"

CASES = ["one_insider", "two_competitive", "two_cartel"]
CASE_LABELS = ["One insider", "Two insiders,\ncompetitive", "Two insiders,\ncartel"]
CASE_LABELS_E = ["One insider\n(default grid)", "Two insiders, competitive\n(exp. 4 grid)",
                 "Two insiders, cartel\n(exp. 4 grid)"]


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


def panel_a(ax, a):
    """Gap between simulated mean and Kyle's value, in standard errors."""
    keys = ["insider_profit", "noise_profit", "mm_profit", "info_linear"]
    labels = ["Insider profit", "Noise-trader profit", "Market-maker profit", "Informativeness"]
    gaps = [a["checks"][k]["gap_in_se"] for k in keys]
    y = np.arange(len(keys))[::-1]
    ax.axvspan(-3, 3, color=BAND, zorder=0)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.scatter(gaps, y, s=64, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
    for g, yi in zip(gaps, y):
        ax.annotate(f"{g:+.2f}", (g, yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, labels)
    ax.set_xlim(-4.5, 4.5)
    ax.set_xlabel("Simulated mean minus Kyle value (standard errors)", color=INK_2, fontsize=9)
    ax.text(-2.9, len(keys) - 0.35, "pass zone (±3 SE)", ha="left", fontsize=8, color=INK_2)
    z = a["checks"]["zero_sum"]["max_error"]
    ax.text(0.0, -0.22, f"Zero-sum identity: largest error {z:.0e}",
            transform=ax.transAxes, fontsize=8.5, color=INK_2)
    ax.set_ylim(-0.6, len(keys) - 0.1)
    ax.grid(axis="y", visible=False)
    style(ax, "a  Part A: simulation matches Kyle (continuous v)")


def panel_b(ax, b):
    """Grid orders per value of v vs. Kyle's line, one insider, sigma_u = 1."""
    v = np.array(b["value_grid"])
    cfg15 = b["configs"]["sigma_u=1,n_x=15,n_lam=30"]
    cfg31 = b["configs"]["sigma_u=1,n_x=31,n_lam=30"]
    slope = cfg15["cases"]["one_insider"]["theory"]["slope_per_insider"][0]

    # the 15-point menu for each v, faint, to show how coarse the choices are
    menu = np.array(cfg15["order_multipliers"])[None, :] * cfg15["kyle_slope"] * v[:, None]
    for vi, row in zip(v, menu):
        ax.scatter(np.full_like(row, vi), row, s=6, color=MUTED, linewidth=0, zorder=1)

    vv = np.linspace(v.min() * 1.08, v.max() * 1.08, 50)
    ax.plot(vv, slope * vv, color=INK_2, linewidth=2, linestyle="--", zorder=2, label="Kyle: x = βv")
    # nudge the two grids apart sideways so neither hides the other
    for cfg, color, label, marker, dx in [(cfg15, SERIES[0], "Grid, 15 orders", "o", -0.035),
                                          (cfg31, SERIES[1], "Grid, 31 orders", "D", 0.035)]:
        orders = np.array(cfg["cases"]["one_insider"]["grid"]["orders"][0])
        ax.scatter(v + dx, orders, s=56 if marker == "o" else 40, marker=marker, color=color,
                   edgecolor=SURFACE, linewidth=1.5, zorder=3, label=label)
    ax.scatter([], [], s=6, color=MUTED, label="15-order menu")
    ax.set_xlabel("Asset value v (10 equally likely values)", color=INK_2, fontsize=9)
    ax.set_ylabel("Insider order x", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper left")
    style(ax, "b  Part B: grid orders follow Kyle's line")


def panel_gap(ax, b, key, letter, title, show_legend):
    """Signed % gap of the grid benchmark from theory, by case and quantity,
    with the number of grid equilibria under each case."""
    cfg = b["configs"][key]
    metrics = [("lam", "Price impact λ"), ("slope", "Order slope"), ("insider_profit_total", "Insider profit")]
    x = np.arange(len(CASES))
    width = 0.26
    ax.axhline(0, color=MUTED, linewidth=1)
    for j, (key, label) in enumerate(metrics):
        vals = [100 * cfg["cases"][c]["grid"]["gap_vs_theory"][key] for c in CASES]
        pos = x + (j - 1) * width
        ax.bar(pos, vals, width=width - 0.03, color=SERIES[j], label=label, zorder=2)
        for p, val in zip(pos, vals):
            if abs(val) >= 4:   # label only the large gaps
                ax.annotate(f"{val:+.0f}%", (p, val), xytext=(0, 3 if val > 0 else -11),
                            textcoords="offset points", ha="center", fontsize=8, color=INK_2)
    counts = []
    for c in CASES:
        cen = cfg["cases"][c]["census"]
        counts.append("unique" if cen["unique"] else
                      f"NOT unique ({cen['n_outcomes']} outcomes)")
    ax.set_xticks(x, [f"{lab}\n{cnt}" for lab, cnt in zip(CASE_LABELS, counts)])
    for lab, cnt in zip(ax.get_xticklabels(), counts):
        if cnt != "unique":
            lab.set_fontweight("bold")
    ax.set_ylabel("Grid minus theory (%)", color=INK_2, fontsize=9)
    ax.set_ylim(-17, 6)
    ax.grid(axis="x", visible=False)
    if show_legend:
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="lower left")
    style(ax, f"{letter}  Part B: {title}")


def panel_e(ax, c):
    """Insider total profit: mean across seeds, range of 95% of single seeds, exact value."""
    x = np.arange(len(CASES))
    for i, case in enumerate(CASES):
        sim = c[case]["simulation"]["insider_total"]
        exact = c[case]["exact"]["insider_profit_total"]
        m, sd = sim["mean"], sim["sd_across_seeds"]
        ax.errorbar(i, m, yerr=1.96 * sd, fmt="o", markersize=8, color=SERIES[0],
                    ecolor=SERIES[0], elinewidth=2, capsize=0, zorder=3,
                    label="Simulated (mean, 95% of seeds)" if i == 0 else None)
        ax.scatter(i + 0.18, exact, marker="_", s=260, linewidth=2.5, color=INK, zorder=3,
                   label="Exact (no simulation)" if i == 0 else None)
    gap = c["collusion_gap_vs_noise"]
    ax.annotate("", xy=(2, c["two_cartel"]["exact"]["insider_profit_total"]),
                xytext=(1, c["two_competitive"]["exact"]["insider_profit_total"]),
                arrowprops=dict(arrowstyle="->", color=INK_2, linewidth=1))
    lo = c["two_competitive"]["exact"]["insider_profit_total"]
    hi = c["two_cartel"]["exact"]["insider_profit_total"]
    ax.text(1.3, lo + 0.75 * (hi - lo), f"collusion gap {gap['profit_gap']:+.3f}\n"
                         f"= {gap['gap_in_seed_sds']:.0f} seed-to-seed SDs",
            ha="right", fontsize=8.5, color=INK_2)
    ax.set_xticks(x, CASE_LABELS_E)
    ax.set_xlim(-0.5, 2.6)
    ax.set_ylabel("Total insider profit per round", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="lower right")
    style(ax, "e  Part C: luck is far smaller than the collusion gap")


def panel_f(ax, a, c):
    """Measured / predicted seed-to-seed spread."""
    names = ["Continuous\nKyle"] + CASE_LABELS
    ratios = [a["checks"]["noise_floor"]["ratio"]] + [c[k]["noise_floor"]["ratio"] for k in CASES]
    y = np.arange(len(names))[::-1]
    ax.axvspan(0.6, 1.4, color=BAND, zorder=0)
    ax.axvline(1, color=MUTED, linewidth=1)
    ax.scatter(ratios, y, s=64, color=SERIES[0], edgecolor=SURFACE, linewidth=2, zorder=3)
    for r, yi in zip(ratios, y):
        ax.annotate(f"{r:.2f}", (r, yi), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, names)
    ax.set_xlim(0.4, 1.6)
    ax.set_ylim(-0.6, len(names) - 0.1)
    ax.text(0.62, len(names) - 0.35, "pass zone (0.6 to 1.4)", ha="left", fontsize=8, color=INK_2)
    ax.set_xlabel("Measured ÷ predicted spread across seeds", color=INK_2, fontsize=9)
    ax.grid(axis="y", visible=False)
    style(ax, "f  Part C: noise floor matches the formula")


def main():
    if not RESULTS.exists():
        raise SystemExit("experiment0_results.json not found: run `python exp0.py` first.")
    r = json.loads(RESULTS.read_text())
    a, b, c = r["part_a"], r["part_b"], r["part_c"]
    s = r["settings"]

    fig, axes = plt.subplots(3, 2, figsize=(13, 14), facecolor=SURFACE)
    panel_a(axes[0, 0], a)
    panel_b(axes[0, 1], b)
    panel_gap(axes[1, 0], b, "sigma_u=1,n_x=15,n_lam=30", "c",
              "default grid (15 orders, 30 λ) vs. theory", show_legend=True)
    panel_gap(axes[1, 1], b, "sigma_u=1,n_x=31,n_lam=60", "d",
              "experiment 4 grid (31 orders, 60 λ) vs. theory", show_legend=False)
    axes[1, 1].sharey(axes[1, 0])
    panel_e(axes[2, 0], c)
    panel_f(axes[2, 1], a, c)

    fig.suptitle("Experiment 0: Kyle benchmarks and noise floor", x=0.03, ha="left",
                 fontsize=15, color=INK, y=0.995)
    fig.text(0.03, 0.968,
             f"σᵥ = {s['sigma_v']:g}, σᵤ = {s['sigma_u']:g}  ·  v on {s['n_v']} values  ·  "
             f"λ menu {s['n_lam']} points (60 for experiment 4)  ·  {s['seeds']} seeds × {s['window']:,} rounds",
             fontsize=9.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3, w_pad=3)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"Saved {OUT.name}")


if __name__ == "__main__":
    main()
