"""
Plots for version B (ExperimentB.md). Reads experimentB_results.json (written by expB.py)
and saves experimentB.png next to this file. Works on partial results.

Run:   python expB.py --stage B1; python expB.py --stage B2   # first
       python visB.py

Panels
  a  winning lambda vs. grid Kyle, by update rule x history (B2), B1 as hollow markers;
     the shaded band is the competitive range (menu points 10 and 11)
  b  market makers' collusion index Delta_MM
  c  insider rent
  d  distance from equilibrium: each agent's gain from switching to its best response
  e  impulse response: change in the rival's lambda after market maker 1 undercuts once
     (history cells with synchronous market makers; rule A is far from equilibrium, see ExperimentB.md)
  f  continuation test: winning lambda before and after the market makers explore again
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "experimentB_results.json"
OUT = HERE / "experimentB.png"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
SURFACE, INK, INK_2, MUTED, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e0", "#f0efec"
LEVEL_COLOR = {"none": "#86b6ef", "price": "#2a78d6", "full": "#104281"}     # ordered: how much agents remember
LEVEL_LABEL = {"none": "no history", "price": "price only", "full": "full (insider sees last winning λ)"}
RULES = ["A", "S", "M"]
RULE_LABEL = {"A": "A\nall async", "S": "S\nall sync", "M": "M\nmarket makers sync"}
INSIDER_COLOR, MM_COLOR = SERIES[2], SERIES[3]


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


def _stat(s, key, pct=True):
    st = (s or {}).get(key)
    if not st:
        return None
    f = 100 if pct else 1
    return f * st["mean"], f * st["ci95"][0], f * st["ci95"][1]


def panel_by_cell(ax, res, key, letter, title, ylabel, pct=True, band=None, legend=False):
    cells = res.get("cells", {})
    if band:
        ax.axhspan(*band, color=BAND, zorder=0, label="competitive range")
    ax.axhline(0, color=MUTED, linewidth=1)
    for li, level in enumerate(["none", "price", "full"]):
        for ri, rule in enumerate(RULES):
            c = cells.get(f"B2,upd={rule},hist={level}")
            st = _stat(c["summary"], key, pct) if c else None
            if st:
                ax.errorbar(ri + (li - 1) * 0.22, st[0], yerr=[[st[0] - st[1]], [st[2] - st[0]]], fmt="o",
                            markersize=6, color=LEVEL_COLOR[level], elinewidth=1.5, capsize=0,
                            label=f"B2, {LEVEL_LABEL[level]}")
    for rule in ("A", "S"):                         # B1: insider fixed at the grid-Kyle orders
        for hl, li in (("none", 0), ("yes", 2)):
            c = cells.get(f"B1,upd={rule},hist={hl}")
            st = _stat(c["summary"], key, pct) if c else None
            if st:
                ax.plot(RULES.index(rule) + (li - 1) * 0.22 + 0.08, st[0], marker="D", markersize=6,
                        markerfacecolor="none", markeredgecolor=LEVEL_COLOR["none" if hl == "none" else "full"],
                        linestyle="none", label=f"B1 (insider fixed), {'no history' if hl == 'none' else 'history'}")
    ax.set_xticks(range(len(RULES)), [RULE_LABEL[r] for r in RULES], fontsize=8.5)
    ax.set_xlim(-0.5, len(RULES) - 0.5)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if legend:
        h, l = ax.get_legend_handles_labels()
        seen = {}
        for hh, ll in zip(h, l):
            seen.setdefault(ll, hh)
        ax.legend(seen.values(), seen.keys(), frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper right")
    style(ax, f"{letter}  {title}")


def panel_eps(ax, res):
    cells = {n: c for n, c in res.get("cells", {}).items()}
    names = [n for n in cells if cells[n]["summary"].get("nashconv")]
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        s = cells[n]["summary"]
        for key, color, dy, lab in (("eps_insider", INSIDER_COLOR, 0.2, "insider ε"),
                                    ("eps_mm1", MM_COLOR, 0.0, "market maker 1 ε"),
                                    ("eps_mm2", SERIES[1], -0.2, "market maker 2 ε")):
            st = s.get(key)
            if st:
                ax.plot(max(st["mean"], 1e-6), yi + dy, "o", markersize=5, color=color,
                        label=lab + ", visited states" if yi == y[0] else None)
            worst = s.get(key + "_all_max")
            if worst:
                ax.plot(max(worst["mean"], 1e-6), yi + dy, marker="o", markersize=6, markerfacecolor="none",
                        markeredgecolor=color, linestyle="none",
                        label="worst single state" if (yi == y[0] and key == "eps_insider") else None)
    ax.set_yticks(y, [n.replace("upd=", "").replace("hist=", "") for n in names], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1)
    ax.set_xlabel("Per-round gain from switching to the best response (log scale; 1e-6 = zero)",
                  color=INK_2, fontsize=9)
    ax.grid(axis="y", visible=False)
    if names:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                  ncol=2)
    style(ax, "d  Distance from equilibrium (B1: insider fixed, not counted)")


def panel_impulse(ax, res):
    cells = res.get("cells", {})
    bench = res.get("benchmarks", {}).get("B2", {})
    k = bench.get("grid_kyle_lam", 1)
    styles = {"A": "-", "S": "--", "M": ":"}
    any_line = False
    for n, c in cells.items():
        imp = c["summary"].get("impulse")
        if not imp or not n.startswith("B2") or c["update_rule"] == "A":   # rule A is not an equilibrium
            continue
        rule, level = c["update_rule"], c["history"]
        t = np.arange(len(imp["lam2"]))
        lam2 = np.array(imp["lam2"])
        ax.plot(t, 100 * (lam2 - lam2[0]) / k, linestyle=styles[rule], color=LEVEL_COLOR[level],
                linewidth=1.8, label=f"rule {rule}, {LEVEL_LABEL[level]}")
        any_line = True
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Rounds after market maker 1 undercuts once (round 0)", color=INK_2, fontsize=9)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_ylabel("Change in market maker 2's λ from before the undercut\n(percentage points of grid-Kyle λ)",
                  color=INK_2, fontsize=9)
    if any_line:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="lower right")
    style(ax, "e  Impulse response, synchronous market makers: is an undercut punished?")


def panel_continuation(ax, res):
    cont = res.get("continuation", {})
    names = list(cont)
    variants = [("before", MUTED, "o", "main run"), ("mms_reexplore", SERIES[0], "o", "insider frozen, market makers explore again"),
                ("mm1_alone_reexplores", SERIES[1], "D", "market maker 1 alone explores again")]
    ax.axhline(0, color=MUTED, linewidth=1)
    for xi, n in enumerate(names):
        for vi, (key, color, mk, label) in enumerate(variants):
            st = _stat(cont[n]["summary"].get(key), "lam_error")
            if st:
                ax.errorbar(xi + (vi - 1) * 0.22, st[0], yerr=[[st[0] - st[1]], [st[2] - st[0]]], fmt=mk,
                            markersize=5.5, color=color, elinewidth=1.5, capsize=0, label=label if xi == 0 else None)
    ax.set_xticks(range(len(names)), [n.replace("B2,upd=", "").replace(",hist=", " · ") for n in names], fontsize=8)
    ax.set_ylabel("Winning λ vs. grid Kyle (%)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if names:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.1),
                  ncol=2)
    style(ax, "f  Continuation test (B2 cells with an asynchronous agent)")


def main():
    if not RESULTS.exists():
        raise SystemExit("experimentB_results.json not found: run `python expB.py --stage B1` first.")
    res = json.loads(RESULTS.read_text())
    b = res["benchmarks"]["B2"]
    band = (0, 100 * (b["competitive_lam"][-1] / b["grid_kyle_lam"] - 1))
    fig, axes = plt.subplots(3, 2, figsize=(13, 15.5), facecolor=SURFACE)
    panel_by_cell(axes[0, 0], res, "lam_error", "a", "Winning λ vs. grid Kyle", "Winning λ vs. grid Kyle (%)",
                  band=band, legend=True)
    panel_by_cell(axes[0, 1], res, "delta_mm", "b", "Market makers' collusion index Δ_MM",
                  "Δ_MM (0 = competitive, 1 = top of the λ menu)", pct=False)
    panel_by_cell(axes[1, 0], res, "rent", "c", "Insider rent", "Insider profit vs. grid Kyle (%)")
    panel_eps(axes[1, 1], res)
    panel_impulse(axes[2, 0], res)
    panel_continuation(axes[2, 1], res)
    fig.suptitle(f"Version B: two competing market makers  ·  {len(res.get('cells', {}))} cells run", x=0.03,
                 ha="left", fontsize=15, color=INK, y=0.997)
    fig.text(0.03, 0.972, "Asynchronous α 0.003, synchronous α 0.001, K = 3  ·  means and 95% CIs over converged "
             "seeds  ·  panels a–c share the legend in a; hollow diamonds: B1 (insider fixed at grid-Kyle orders)",
             fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=3, w_pad=3)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"Saved {OUT.name}")


if __name__ == "__main__":
    main()
