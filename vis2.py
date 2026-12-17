"""
Plots for experiment 2. Reads experiment2_results.json (written by exp2.py)
and saves one figure, experiment2.png, next to this file.

Run:   python exp2.py     # first, to produce the results
       python vis2.py

Panels
  a  learned lambda in each main run, as % error vs. the grid-Kyle target, with the
     10% pass band and the 5% bias-rule band
  b  calibration: lambda error by learning rate, one line per exploration length K,
     plus the synchronous sweep; share of seeds passing labelled when below 100%
  c  how often the greedy lambda switches over time, asynchronous vs. synchronous
  d  how many menu steps each main run's most-played lambda sits from the target
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "experiment2_results.json"
OUT = HERE / "experiment2.png"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#a3a29c"
GRID = "#e6e5e0"
BAND = "#f0efec"

# Fixed colour per main cell, the same in every panel; the calibration panel's K lines reuse
# the first three colours, so the synchronous learner always keeps its own (purple)
CELL_COLOR = {"sigma_u=1": SERIES[0], "sigma_u=2": SERIES[1], "sync,sigma_u=1": SERIES[3]}
LABELS = {"sigma_u=1": "Asynchronous, σᵤ = 1", "sigma_u=2": "Asynchronous, σᵤ = 2",
          "sync,sigma_u=1": "Synchronous, σᵤ = 1"}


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


def bands(ax, res, horizontal=True):
    tol, bias = 100 * res["settings"]["pass_tol"], 100 * res["settings"]["bias_max"]
    (ax.axhspan if horizontal else ax.axvspan)(-tol, tol, color=BAND, zorder=0)
    for y in (-bias, bias):
        (ax.axhline if horizontal else ax.axvline)(y, color=INK_2, linewidth=1, linestyle="--")
    (ax.axhline if horizontal else ax.axvline)(0, color=MUTED, linewidth=1)


def panel_learned(ax, res):
    main = res["main"]
    bands(ax, res)
    for i, (key, cell) in enumerate(main.items()):
        runs = cell["runs"]
        err = np.array([100 * r["lam_error"] for r in runs])
        conv = np.array([r["converged"] for r in runs])
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(runs))
        ax.scatter(i + jit[conv], err[conv], s=34, color=CELL_COLOR.get(key, MUTED), edgecolor=SURFACE,
                   linewidth=1, zorder=3)
        if (~conv).any():
            ax.scatter(i + jit[~conv], err[~conv], s=34, marker="x", color=INK_2, zorder=3,
                       label="did not converge" if i == 0 or not ax.get_legend_handles_labels()[1] else None)
        s = cell["summary"]
        ax.text(i, ax.get_ylim()[1] if False else 13.5,
                f"pass {s['pass_share']:.0%}\nexact λ {s.get('exact_hit_share', 0):.0%}",
                ha="center", va="top", fontsize=8.5, color=INK_2)
    ax.set_xticks(range(len(main)), [LABELS.get(k, k).replace(", ", "\n") for k in main])
    ax.set_xlim(-0.6, len(main) - 0.4)
    ax.set_ylim(-15, 15)
    ax.set_ylabel("Learned λ vs. grid-Kyle target (%)", color=INK_2, fontsize=9)
    ax.text(-0.55, -10.8, "pass band ±10%", ha="left", va="top", fontsize=8, color=INK_2)
    ax.text(-0.55, -5.3, "bias rule ±5%", ha="left", va="top", fontsize=8, color=INK_2)
    ax.grid(axis="x", visible=False)
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="lower left")
    style(ax, "a  Learned λ, main runs (one dot per seed)")


def _sweep(ax, cells, color_for, label_for, chosen):
    groups = {}
    for c in cells.values():
        groups.setdefault(c["K"], []).append(c)
    ks = sorted(groups)
    offs = np.linspace(-0.05, 0.05, max(len(ks), 1))
    for (K, off) in zip(ks, offs):
        pts = sorted(groups[K], key=lambda c: c["alpha"])
        xs, ys, lo, hi, sh = [], [], [], [], []
        for c in pts:
            s = c["summary"]
            if "lam_error_mean" not in s:
                continue
            xs.append(c["alpha"] * 10 ** off)
            ys.append(100 * s["lam_error_mean"])
            lo.append(100 * (s["lam_error_mean"] - s["lam_error_ci95"][0]))
            hi.append(100 * (s["lam_error_ci95"][1] - s["lam_error_mean"]))
            sh.append(s["pass_share"])
        if not xs:
            continue
        ax.errorbar(xs, ys, yerr=[lo, hi], color=color_for(K), marker="o", markersize=6, linewidth=2,
                    capsize=0, label=label_for(K))
        for x, y, p in zip(xs, ys, sh):
            if p < 1:
                ax.annotate(f"{p:.0%}", (x, y), xytext=(14, 0), textcoords="offset points", ha="left",
                            va="center", fontsize=8, color=INK_2)
        if chosen and chosen["K"] == K:
            c = next((c for c in pts if c["alpha"] == chosen["alpha"]), None)
            if c and "lam_error_mean" in c["summary"]:
                ax.annotate("chosen", (chosen["alpha"] * 10 ** off, 100 * c["summary"]["lam_error_mean"]),
                            xytext=(8, 12), textcoords="offset points", fontsize=8.5, color=INK,
                            arrowprops=dict(arrowstyle="-", color=INK_2, linewidth=1))


def panel_calibration(ax, res):
    bands(ax, res)
    cal, scal = res.get("calibration", {}), res.get("sync_calibration", {})
    ks = sorted({c["K"] for c in cal.values()})
    _sweep(ax, cal, lambda K: SERIES[ks.index(K)], lambda K: f"async, K = {K}", res.get("chosen"))
    _sweep(ax, scal, lambda K: SERIES[3], lambda K: f"sync, K = {K}", res.get("chosen_sync"))
    alphas = sorted({c["alpha"] for c in list(cal.values()) + list(scal.values())})
    ax.set_xscale("log")
    ax.set_xticks(alphas, [f"{a:g}" for a in alphas])
    ax.minorticks_off()
    ax.set_ylim(-15, 15)
    ax.set_xlabel("Learning rate α (labels under points: share of seeds passing, if below 100%)",
                  color=INK_2, fontsize=9)
    ax.set_ylabel("Mean λ error vs. target (%), 95% CI", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper right", ncol=2)
    style(ax, "b  Calibration: asynchronous and synchronous sweeps")


def panel_switching(ax, res):
    for i, (key, cell) in enumerate(res["main"].items()):
        if key == "sigma_u=2":
            continue
        paths = [r for r in cell["runs"] if "switch_path" in r]
        if not paths:
            continue
        L = max(len(r["switch_path"]) for r in paths)
        f = paths[0]["switch_path_bin_factor"]
        M = np.full((len(paths), L), np.nan)
        for j, r in enumerate(paths):
            M[j, : len(r["switch_path"])] = r["switch_path"]
        med = np.nanmedian(M, axis=0)
        x = (np.arange(L) + 0.5) * f * res["settings"]["switch_bin"] / 1e6
        color = CELL_COLOR.get(key, MUTED)
        ax.plot(x, np.maximum(med, 0.1), color=color, linewidth=2, label=LABELS.get(key, key))
        t_exp = paths[0]["t_explore"] / 1e6
        ax.axvline(t_exp, color=color, linewidth=1, linestyle=":")
    ax.set_yscale("log")
    ax.set_xlabel("Rounds (millions); dotted lines: exploration below 1%", color=INK_2, fontsize=9)
    ax.set_ylabel("Greedy-λ switches per 100,000 rounds (median over seeds)", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper right")
    style(ax, "c  How often the greedy λ changes")


def panel_steps(ax, res):
    main = res["main"]
    steps = np.arange(-6, 7)
    w = 0.8 / len(main)
    for i, (key, cell) in enumerate(main.items()):
        hist = np.array(cell["summary"].get("steps_from_target", [0] * 31))
        counts = hist[steps + 15]
        ax.bar(steps + (i - (len(main) - 1) / 2) * w, counts, width=w * 0.92, color=CELL_COLOR.get(key, MUTED),
               label=LABELS.get(key, key), zorder=2)
    ax.set_xticks(steps)
    ax.set_xlabel("Most-played λ minus target, in menu steps (one step ≈ 5% of λ)", color=INK_2, fontsize=9)
    ax.set_ylabel("Converged seeds", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK_2, loc="upper left")
    style(ax, "d  Distance from the target on the λ menu")


def main():
    if not RESULTS.exists():
        raise SystemExit("experiment2_results.json not found: run `python exp2.py` first.")
    res = json.loads(RESULTS.read_text())
    if "main" not in res:
        raise SystemExit("No main runs yet: run `python exp2.py --stage main`.")
    ch, chs, chk = res["chosen"], res.get("chosen_sync"), res["checks"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), facecolor=SURFACE)
    panel_learned(axes[0, 0], res)
    panel_calibration(axes[0, 1], res)
    panel_switching(axes[1, 0], res)
    panel_steps(axes[1, 1], res)
    fig.suptitle(f"Experiment 2: the market maker learns alone  ·  {'PASS' if chk['pass'] else 'FAIL'}",
                 x=0.03, ha="left", fontsize=15, color=INK, y=0.995)
    sync_txt = "none passed" if not chs else f"α = {chs['alpha']:g}, K = {chs['K']}"
    fig.text(0.03, 0.955,
             f"Insider fixed at grid-Kyle orders  ·  chosen asynchronous α = {ch['alpha']:g}, K = {ch['K']}  ·  "
             f"synchronous: {sync_txt}  ·  λ ratio σᵤ=2 / σᵤ=1: {chk['lam_ratio_learned']:.3f} "
             f"(target {chk['lam_ratio_target']:.3f})", fontsize=9.5, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=3, w_pad=3)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"Saved {OUT.name}")


if __name__ == "__main__":
    main()
