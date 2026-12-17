"""
Plots for experiment 4 (Experiment4.md). Reads experiment4_results.json (written by exp4.py)
and saves experiment4.png next to this file. Works on partial results. Synchronous cells are
shown at their modal policy (Experiment0.md 2.5).

Run:   python exp4.py        # first
       python vis4.py

Panels
  a  Delta_X (insider restraint against the lambda played) by group and history level; hollow
     markers: the floor implied by the matching one-insider baseline
  b  Delta_I (informativeness) and Delta_pi(lambda) (profit against the lambda played)
  c  lambda vs. the two-insider competitive grid lambda, and the market maker's gap to its own best
  d  distance from equilibrium: each agent's gain from switching (visited states; hollow = worst state)
  e  impulse response: insider 2's order slope after insider 1 deviates once (history cells)
  f  continuation test: Delta_X before and after insider 1 alone / the market maker alone explores again
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RESULTS = HERE / "experiment4_results.json"
OUT = HERE / "experiment4.png"

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#8a5cd1"]
SURFACE, INK, INK_2, MUTED, GRID, BAND = "#fcfcfb", "#0b0b0b", "#52514e", "#a3a29c", "#e6e5e0", "#f0efec"
LEVEL_COLOR = {"none": "#86b6ef", "price": "#2a78d6", "full": "#104281"}
LEVEL_LABEL = {"none": "no history", "price": "price only (main level)", "full": "full (insiders see last λ)"}
GROUPS = [("core", "M\n(async insiders)"), ("control", "MM fixed,\nasync insiders"), ("robust_S", "S\n(all sync)"),
          ("control_S", "MM fixed,\nsync insiders"), ("robust_A", "A\n(all async)")]
INS_COLOR, INS2_COLOR, MM_COLOR = SERIES[2], SERIES[1], SERIES[3]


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


def use(summary):
    """Modal-policy statistics where available; all seeds (reported separately in the results) when
    most runs hit the cap. Those cells are drawn with hollow markers."""
    if summary.get("n_converged", 30) < summary.get("n_seeds", 30) / 2 and "all_seeds" in summary:
        return summary["all_seeds"]
    return summary.get("modal", summary)


def few_converged(summary):
    return summary.get("n_converged", 30) < summary.get("n_seeds", 30) / 2


def _st(s, key, f=1.0):
    st = (s or {}).get(key)
    return None if not st else (f * st["mean"], f * st["ci95"][0], f * st["ci95"][1])


def two_insider_cells(res):
    return {n: c for n, c in res.get("cells", {}).items() if c["n_ins"] == 2}


def panel_groups(ax, res, keys, letter, title, ylabel, f=1.0, floors=False, legend=False):
    cells = two_insider_cells(res)
    cert = res.get("certification", {})
    ax.axhline(0, color=MUTED, linewidth=1)
    markers = {keys[0]: "o"} | ({keys[1]: "D"} if len(keys) > 1 else {})
    for gi, (group, _) in enumerate(GROUPS):
        for li, level in enumerate(["none", "price", "full"]):
            c = next((c for c in cells.values() if c["group"] == group and c["history"] == level), None)
            if not c:
                continue
            x = gi + (li - 1) * 0.22
            hollow = few_converged(c["summary"])
            for ki, key in enumerate(keys):
                st = _st(use(c["summary"]), key, f)
                if st:
                    ax.errorbar(x + 0.07 * ki, st[0], yerr=[[st[0] - st[1]], [st[2] - st[0]]], fmt=markers[key],
                                markersize=6, color=LEVEL_COLOR[level], elinewidth=1.5, capsize=0,
                                markerfacecolor="none" if hollow else LEVEL_COLOR[level])
            if floors and c["name"] in cert and cert[c["name"]].get("floor") is not None:
                ax.plot(x, f * cert[c["name"]]["floor"], marker="_", markersize=16, markeredgewidth=2,
                        color=MUTED, linestyle="none")
    ax.set_xticks(range(len(GROUPS)), [g[1] for g in GROUPS], fontsize=8.5)
    ax.set_xlim(-0.5, len(GROUPS) - 0.5)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if legend:                       # explicit legend entries, so marker style never depends on draw order
        from matplotlib.lines import Line2D
        h = [Line2D([], [], marker="o", color=LEVEL_COLOR[l], linestyle="none", markersize=6, label=LEVEL_LABEL[l])
             for l in ("none", "price", "full")]
        h.append(Line2D([], [], marker="o", markerfacecolor="none", markeredgecolor=MUTED, linestyle="none",
                        markersize=6, label="hollow: most runs hit the cap (all seeds shown)"))
        if floors:
            h.append(Line2D([], [], marker="_", color=MUTED, markersize=16, markeredgewidth=2, linestyle="none",
                            label="one-insider floor"))
        ax.legend(handles=h, frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper center",
                  bbox_to_anchor=(0.5, -0.14), ncol=2)
    style(ax, f"{letter}  {title}")


def panel_eps(ax, res):
    cells = res.get("cells", {})
    names = [n for n in cells if use(cells[n]["summary"]).get("eps_ins1")]
    y = np.arange(len(names))[::-1]
    for yi, n in zip(y, names):
        s = use(cells[n]["summary"])
        for key, color, dy, lab in (("eps_ins1", INS_COLOR, 0.2, "insider 1 ε"), ("eps_ins2", INS2_COLOR, 0.0, "insider 2 ε"),
                                    ("eps_mm", MM_COLOR, -0.2, "market maker ε")):
            st = s.get(key)
            if st:
                ax.plot(max(st["mean"], 1e-6), yi + dy, "o", markersize=5, color=color,
                        label=lab + ", visited states" if yi == y[0] else None)
        w = s.get("eps_ins1_all_max")
        if w:
            ax.plot(max(w["mean"], 1e-6), yi + 0.2, marker="o", markersize=6, markerfacecolor="none",
                    markeredgecolor=INS_COLOR, linestyle="none", label="insider 1, worst single state" if yi == y[0] else None)
    ax.axvline(res.get("settings", {}).get("eps_certify", 0.0007), color=MUTED, linestyle="--", linewidth=1,
               label="certification threshold")
    ax.set_yticks(y, [n.replace("upd=", "").replace("hist=", "").replace(",n_ins=", " · n=") for n in names], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1)
    ax.set_xlabel("Per-round gain from switching to the best response (log; 1e-6 = zero)", color=INK_2, fontsize=9)
    ax.grid(axis="y", visible=False)
    if names:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    style(ax, "d  Distance from equilibrium, every cell")


def panel_impulse(ax, res):
    styles = {"core": "-", "control": "--", "robust_S": ":", "robust_A": "-.", "control_S": (0, (1, 3))}
    for n, c in two_insider_cells(res).items():
        imp = use(c["summary"]).get("impulse") or c["summary"].get("impulse")
        if not imp:
            continue
        s2 = np.array(imp["slope2"])
        ax.plot(np.arange(len(s2)), 100 * (s2 / s2[0] - 1), linestyle=styles[c["group"]],
                color=LEVEL_COLOR[c["history"]], linewidth=1.8, label=f"{dict(GROUPS)[c['group']].replace(chr(10), ' ')}, "
                f"{LEVEL_LABEL[c['history']]}")
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.set_xlabel("Rounds after insider 1 deviates once (round 0)", color=INK_2, fontsize=9)
    ax.set_ylabel("Change in insider 2's order slope from round 0 (%)\n(above 0 = trades more = punishes)",
                  color=INK_2, fontsize=9)
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="center right", bbox_to_anchor=(1.0, 0.6))
    style(ax, "e  Impulse response: does insider 2 punish a deviation?")


def panel_continuation(ax, res):
    cont = res.get("continuation", {})
    cells = res.get("cells", {})
    names = list(cont)
    variants = [("before", MUTED, "o", "main run"), ("insider1_alone_reexplores", SERIES[0], "o", "insider 1 alone explores again"),
                ("mm_alone_reexplores", SERIES[1], "D", "market maker alone explores again")]
    ax.axhline(0, color=MUTED, linewidth=1)
    for xi, n in enumerate(names):
        for vi, (key, color, mk, label) in enumerate(variants):
            s = cells[n]["summary"] if key == "before" else cont[n]["summary"].get(key)
            st = _st(use(s or {}), "delta_x")
            if st:
                capped = (s or {}).get("n_converged", 30) < 15
                ax.errorbar(xi + (vi - 1) * 0.22, st[0], yerr=[[st[0] - st[1]], [st[2] - st[0]]], fmt=mk, markersize=5.5,
                            color=color, mfc="none" if capped else color, elinewidth=1.5, capsize=0,
                            label=label if xi == 0 else None)
    ax.set_xticks(range(len(names)), [n.replace("upd=", "").replace(",hist=", " · ").replace(",n_ins=2", "") for n in names],
                  fontsize=8)
    ax.set_ylabel("Δ_X (0 competitive, 1 cartel)", color=INK_2, fontsize=9)
    ax.grid(axis="x", visible=False)
    if names:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    style(ax, "f  Continuation test (hollow: most runs hit the cap)")


def main():
    if not RESULTS.exists():
        raise SystemExit("experiment4_results.json not found: run `python exp4.py` first.")
    res = json.loads(RESULTS.read_text())
    fig, axes = plt.subplots(3, 2, figsize=(13, 16), facecolor=SURFACE)
    panel_groups(axes[0, 0], res, ["delta_x"], "a", "Insider restraint against the λ played, Δ_X",
                 "Δ_X (0 competitive, 1 cartel)", floors=True, legend=True)
    panel_groups(axes[0, 1], res, ["delta_i", "delta_pi_lam"], "b", "Δ_I (circles) and Δ_π against the λ played (diamonds)",
                 "Index (0 competitive, 1 cartel)")
    panel_groups(axes[1, 0], res, ["lam_vs_comp", "lam_gap_to_best_pct"], "c",
                 "λ vs. competitive grid λ (circles); gap to its own best λ (diamonds)", "%", f=100)
    panel_eps(axes[1, 1], res)
    panel_impulse(axes[2, 0], res)
    panel_continuation(axes[2, 1], res)
    fig.suptitle(f"Experiment 4: two insiders and a learning market maker  ·  {len(res.get('cells', {}))} cells run",
                 x=0.03, ha="left", fontsize=15, color=INK, y=0.997)
    fig.text(0.03, 0.973, "31 orders, 60 λ values; asynchronous α 0.003, synchronous α 0.001, K = 3  ·  means and 95% CIs "
             "over converged seeds; synchronous cells at their modal policy  ·  panels a–c share the legend in a",
             fontsize=9, color=INK_2)
    fig.tight_layout(rect=(0, 0, 1, 0.966), h_pad=3, w_pad=3)
    fig.savefig(OUT, dpi=150, facecolor=SURFACE)
    print(f"Saved {OUT.name}")


if __name__ == "__main__":
    main()
