"""
Plots for experiment 5 (Experiment5.md). Reads experiment5_results.json (written by exp5.py), which
also carries the matching tabular cells of experiment 3 (block 1, ratio 1, 15 orders), and saves
experiment5.png.

Run:   python exp5.py --stage pilot ...   # then --stage pilot_merge, then --stage main
       python vis5.py

Panels
  a  pilot: each learner alone against a fixed grid-Kyle opponent (per seed), with the 10% pass band
  b  lambda vs. grid Kyle: DQN next to tabular rules A, M, S, at "full" and "price only"
  c  the market maker's gap to its own best lambda (sign matters: below = it underprices)
  d  the insider's gap to its own best order
  e  insider rent against the grid benchmark
  f  distance from equilibrium: each agent's gain from switching (DQN: approximate, from the
     bucket projection)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vis4 import style, SERIES, SURFACE, INK, INK_2, MUTED

HERE = Path(__file__).parent
RESULTS = HERE / "experiment5_results.json"
OUT = HERE / "experiment5.png"

ALGOS = [("upd=A", "tabular A (all async)", SERIES[1], "s"), ("upd=M", "tabular M (MM sync)", SERIES[3], "^"),
         ("upd=S", "tabular S (all sync)", SERIES[2], "D"), ("dqn", "DQN", SERIES[0], "o")]
LEVELS = [("full", "full\n(insider sees last λ)"), ("price", "price only")]


def lookup(res, algo, level):
    if algo == "dqn":
        c = res.get("cells", {}).get(f"dqn,hist={level},ratio=1,n_x=15")
        return c["summary"] if c else None
    return res.get("tabular_reference", {}).get(f"{algo},hist={level},ratio=1,n_x=15")


def panel(ax, res, key, title, ylabel, f=100.0, legend=False, zero=True):
    if zero:
        ax.axhline(0, color=MUTED, linewidth=1)
    for xi, (lv, _) in enumerate(LEVELS):
        for ai, (algo, label, color, mk) in enumerate(ALGOS):
            s = lookup(res, algo, lv)
            st = (s or {}).get(key)
            if not st:
                continue
            m, lo, hi = f * st["mean"], f * st["ci95"][0], f * st["ci95"][1]
            ax.errorbar(xi + (ai - 1.5) * 0.17, m, yerr=[[m - lo], [hi - m]], fmt=mk, color=color, markersize=6,
                        elinewidth=1.5, capsize=0, label=label if xi == 0 else None)
    ax.set_xticks(range(len(LEVELS)), [l for _, l in LEVELS])
    ax.set_xlim(-0.6, len(LEVELS) - 0.4)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if legend:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    style(ax, title)


def panel_pilot(ax, res):
    pil = res.get("pilot", {})
    tried = pil.get("settings_tried", [])
    ax.axhspan(-10, 10, color="#f0efec", zorder=0)
    ax.axhline(0, color=MUTED, linewidth=1)
    ticks = []
    for si, t in enumerate(tried):
        for ai, (agent, key, color, label) in enumerate([("insider", "slope_error", SERIES[0], "insider alone: slope vs. grid Kyle"),
                                                          ("mm", "lam_error", SERIES[3], "market maker alone: λ vs. grid Kyle")]):
            if agent not in t:
                continue
            vals = 100 * np.array([r[key] for r in t[agent]["runs"]])
            x = si + (ai - 0.5) * 0.3 + np.linspace(-0.06, 0.06, len(vals))
            ax.scatter(x, vals, s=18, color=color, label=label if si == 0 else None, zorder=3)
        ticks.append(t["setting"]["name"] + ("\n(chosen)" if pil.get("chosen") and t["setting"]["name"] == pil["chosen"]["name"] else ""))
    ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
    ax.set_xlim(-0.6, max(len(ticks), 1) - 0.4)
    ax.set_ylabel("error vs. grid benchmark (%)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    style(ax, "a  Pilot: one learner, the other fixed at grid Kyle (band ±10%)")


def panel_eps(ax, res):
    floor = 1e-6
    for xi, (lv, _) in enumerate(LEVELS):
        for ai, (algo, label, color, mk) in enumerate(ALGOS):
            s = lookup(res, algo, lv)
            if not s:
                continue
            for k, (key, fill) in enumerate([("eps_insider", True), ("eps_mm", False)]):
                st = s.get(key)
                if st:
                    ax.scatter(xi + (ai - 1.5) * 0.17 + (k - 0.5) * 0.06, max(st["mean"], floor), marker=mk, s=40,
                               color=color, facecolors=color if fill else "none", zorder=3)
    ax.axhline(0.01 * 0.461, color=MUTED, linestyle="--", linewidth=1)          # 1% of grid-Kyle insider profit
    ax.set_yscale("log")
    ax.set_ylim(floor * 0.8, 1)
    ax.set_xticks(range(len(LEVELS)), [l for _, l in LEVELS])
    ax.set_xlim(-0.6, len(LEVELS) - 0.4)
    ax.set_ylabel("gain from switching per round (log; 1e-6 = zero)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    h = [plt.Line2D([], [], marker="o", color=INK_2, linestyle="none", label="insider (filled)"),
         plt.Line2D([], [], marker="o", color=INK_2, markerfacecolor="none", linestyle="none", label="market maker (hollow)"),
         plt.Line2D([], [], color=MUTED, linestyle="--", label="1% of grid-Kyle insider profit")]
    ax.legend(handles=h, frameon=False, fontsize=8, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    style(ax, "f  Gain from switching (DQN: approximate)")


def main():
    res = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
    fig, axes = plt.subplots(2, 3, figsize=(17, 10.5), facecolor=SURFACE)
    panel_pilot(axes[0, 0], res)
    panel(axes[0, 1], res, "lam_error", "b  λ vs. grid Kyle", "%", legend=True)
    panel(axes[0, 2], res, "lam_gap_to_best_pct", "c  Market maker's gap to its own best λ", "% (below 0 = underprices)")
    panel(axes[1, 0], res, "insider_gap_to_best_pct", "d  Insider's gap to its own best order", "% (below 0 = under-trades)")
    panel(axes[1, 1], res, "rent", "e  Insider rent vs. grid benchmark", "%")
    panel_eps(axes[1, 2], res)
    n = {lv: (res.get("cells", {}).get(f"dqn,hist={lv},ratio=1,n_x=15") or {}).get("summary", {}).get("n_seeds") for lv, _ in LEVELS}
    fig.suptitle("Experiment 5: DQN vs. tabular Q-learning, both sides learning", x=0.03, ha="left", fontsize=15, color=INK)
    fig.text(0.03, 0.935, f"15 orders, 30 λ values, ratio 1, δ = 0.95  ·  DQN seeds: full {n['full']}, price only {n['price']}  ·  "
             "tabular: experiment 3 block 1 (fresh seeds), synchronous cells at their modal policy  ·  means with 95% CIs",
             fontsize=9, color=INK_2)
    fig.subplots_adjust(left=0.05, right=0.98, top=0.88, bottom=0.12, hspace=0.55, wspace=0.28)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"Saved {OUT.name}")


if __name__ == "__main__":
    main()
