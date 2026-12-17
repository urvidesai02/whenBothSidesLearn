"""
Plots for experiment 1. Reads experiment1_results.json (written by exp1.py)
and saves one figure, experiment1.png, next to this file.

Run:   python exp1.py     # first, to produce the results
       python vis1.py

Panels
  a  learned order for each value of v vs. the target, sigma_u = 1 (one line per seed)
  b  the same, sigma_u = 2
  c  calibration: order-slope error by learning rate and exploration length, with the
     share of seeds that pass and the chosen setting marked
  d  how long each main run took to converge, against the exploration time and the cap
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "experiment1_results.json"
BENCH = HERE / "experiment0_results.json"
OUT = HERE / "experiment1.png"

# Same palette as vis0.py: series in fixed order, text in ink, never series color
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e6e5e0"
BAND = "#f0efec"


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


def panel_orders(ax, main, v, key, letter):
    """Each seed's learned order (most common order in the evaluation window) per value of v."""
    cell = main[key]
    for i, r in enumerate(cell["runs"]):
        if r["converged"]:
            ax.plot(v, r["modal_orders"], color=SERIES[0], linewidth=1, alpha=0.25,
                    label="Learned, one line per seed" if i == 0 else None)
    ax.plot(v, cell["target_orders"], color=INK, linewidth=0, marker="o", markersize=6,
            label="Target (best response on the grid)", zorder=3)
    s = cell["summary"]
    lo, hi = s["slope_error_ci95"]
    ax.text(0.98, 0.04,
            f"pass {s['pass_share']:.0%} of seeds  ·  slope error {s['slope_error_mean']:+.1%}\n"
            f"(95% CI {lo:+.1%} to {hi:+.1%})  ·  converged {s['n_converged']}/{s['n_seeds']}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5, color=INK_2)
    ax.set_xlabel("Asset value v (10 equally likely values)", color=INK_2, fontsize=9)
    ax.set_ylabel("Insider order x", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper left")
    style(ax, f"{letter}  Learned orders vs. target, σᵤ = {cell['sigma_u']:g}")


def panel_calibration(ax, res):
    """Mean slope error (95% CI) by alpha, one line per K; pass share labelled."""
    cal, chosen = res["calibration"], res.get("chosen")
    alphas = sorted({c["alpha"] for c in cal.values()})
    ks = sorted({c["K"] for c in cal.values()})
    ax.axhspan(-10, 10, color=BAND, zorder=0)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.text(alphas[0] * 0.92, 9, "pass band (±10%)", fontsize=8, color=INK_2, va="top")
    bias_max = 100 * res["settings"].get("bias_max", 0.05)
    for y in (-bias_max, bias_max):
        ax.axhline(y, color=INK_2, linewidth=1, linestyle="--")
    ax.text(alphas[0] * 0.92, bias_max - 0.4, f"bias-first rule: 95% CI within ±{bias_max:g}%",
            fontsize=8, color=INK_2, va="top")
    offsets = np.linspace(-0.06, 0.06, len(ks))       # nudge lines apart on the log axis
    for j, (K, off) in enumerate(zip(ks, offsets)):
        xs, ys, los, his, shares = [], [], [], [], []
        for a in alphas:
            c = cal.get(f"alpha={a:g},K={K}")
            if not c or "slope_error_mean" not in c["summary"]:
                continue
            s = c["summary"]
            xs.append(a * 10 ** off)
            ys.append(100 * s["slope_error_mean"])
            los.append(100 * (s["slope_error_mean"] - s["slope_error_ci95"][0]))
            his.append(100 * (s["slope_error_ci95"][1] - s["slope_error_mean"]))
            shares.append(s["pass_share"])
        ax.errorbar(xs, ys, yerr=[los, his], color=SERIES[j], marker="o", markersize=6,
                    linewidth=2, capsize=0, label=f"K = {K}")
        for x, y, sh in zip(xs, ys, shares):
            if sh < 1:
                ax.annotate(f"{sh:.0%}", (x, y), xytext=(0, -14), textcoords="offset points",
                            ha="center", fontsize=8, color=INK_2)
    if chosen:
        c = cal[f"alpha={chosen['alpha']:g},K={chosen['K']}"]["summary"]
        ax.annotate("chosen", (chosen["alpha"] * 10 ** offsets[ks.index(chosen["K"])],
                               100 * c["slope_error_mean"]),
                    xytext=(10, 12), textcoords="offset points", fontsize=8.5, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=1))
    ax.set_xscale("log")
    ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
    ax.minorticks_off()
    ax.set_xlabel("Learning rate α (labels under points: share of seeds passing, if below 100%)",
                  color=INK_2, fontsize=9)
    ax.set_ylabel("Order-slope error vs. target (%)", color=INK_2, fontsize=9)
    lows = [100 * (c["summary"]["slope_error_ci95"][0]) for c in cal.values() if "slope_error_ci95" in c["summary"]]
    ax.set_ylim(min(-14, min(lows) - 3), 12)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper right", ncol=3,
              title="exploratory visits per cell = K / α", title_fontsize=8.5)
    style(ax, "c  Calibration: smaller α is more accurate but slower")


def panel_time(ax, res):
    """Rounds to convergence per seed, main runs."""
    main, chosen = res["main"], res["chosen"]
    for i, (key, cell) in enumerate(main.items()):
        rounds = np.array([r["rounds"] for r in cell["runs"]])
        conv = np.array([r["converged"] for r in cell["runs"]])
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(rounds))
        ax.scatter(i + jitter[conv], rounds[conv] / 1e6, s=36, color=SERIES[0], edgecolor=SURFACE,
                   linewidth=1, zorder=3, label="Converged run" if i == 0 else None)
        if (~conv).any():
            ax.scatter(i + jitter[~conv], rounds[~conv] / 1e6, s=36, marker="x", color=SERIES[1],
                       zorder=3, label="Hit the cap" if i == 0 else None)
    ax.axhline(chosen["t_explore"] / 1e6, color=INK_2, linewidth=1, linestyle="--")
    ax.text(-0.55, chosen["t_explore"] / 1e6, "exploration below 1%", fontsize=8,
            color=INK_2, va="bottom", ha="left")
    ax.axhline(chosen["t_cap"] / 1e6, color=MUTED, linewidth=1, linestyle=":")
    ax.text(-0.55, chosen["t_cap"] / 1e6, "cap", fontsize=8, color=INK_2, va="bottom", ha="left")
    ax.set_xticks(range(len(main)), [f"σᵤ = {c['sigma_u']:g}" for c in main.values()])
    ax.set_xlim(-0.6, len(main) - 0.4)
    ax.set_ylim(0, chosen["t_cap"] / 1e6 * 1.08)
    ax.set_ylabel("Rounds until converged (millions)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="center right")
    style(ax, "d  Time to converge, main runs")


def main():
    if not RESULTS.exists():
        raise SystemExit("experiment1_results.json not found: run `python exp1.py` first.")
    res = json.loads(RESULTS.read_text())
    if "main" not in res:
        raise SystemExit("experiment1_results.json has no main runs yet: run `python exp1.py --stage main`.")
    v = np.array(json.loads(BENCH.read_text())["part_b"]["value_grid"])
    ch, chk = res["chosen"], res["checks"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), facecolor=SURFACE)
    panel_orders(axes[0, 0], res["main"], v, "sigma_u=1", "a")
    panel_orders(axes[0, 1], res["main"], v, "sigma_u=2", "b")
    panel_calibration(axes[1, 0], res)
    panel_time(axes[1, 1], res)

    fig.suptitle(f"Experiment 1: the insider learns alone  ·  {'PASS' if chk['pass'] else 'FAIL'}",
                 x=0.03, ha="left", fontsize=15, color=INK, y=0.995)
    fig.text(0.03, 0.955,
             f"Market maker fixed at grid-Kyle λ  ·  chosen α = {ch['alpha']:g}, K = {ch['K']} "
             f"(β = {ch['beta']:.2g})  ·  {res['settings']['seeds']} seeds per cell  ·  "
             f"slope ratio σᵤ=2 / σᵤ=1: {chk['slope_ratio_learned']:.3f} (target {chk['slope_ratio_target']:.3f})",
             fontsize=9.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3, w_pad=3)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"Saved {OUT.name}")


if __name__ == "__main__":
    main()
