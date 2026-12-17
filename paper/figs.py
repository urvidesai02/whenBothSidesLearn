"""Paper figures for the final report (values from Experiment3/B/4/5 results)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "Liberation Serif", "font.size": 9.5, "axes.edgecolor": "#555555",
    "axes.linewidth": 0.8, "xtick.color": "#333333", "ytick.color": "#333333",
    "savefig.dpi": 300, "mathtext.fontset": "stix", "savefig.bbox": "tight", "savefig.pad_inches": 0.04,
})
ACC, MID, LIGHT, EDGE, INK, QUIET = "#1A1A1A", "#8F8F8F", "#FFFFFF", "#1A1A1A", "#000000", "#333333"
plt.rcParams["hatch.linewidth"] = 0.6
W = 6.5


def pct(v):
    s = "+" if v > 0 else ("−" if v < 0 else "")
    return f"{s}{abs(v):.1f}%"


# Figure 1: experiment plan
def fig_plan():
    fig, ax = plt.subplots(figsize=(W, 3.2))
    ax.set_xlim(0, 760); ax.set_ylim(372, 0); ax.axis("off")
    bw, bh = 212, 78

    def box(x, y, w, name, l1, l2, main=False):
        ax.add_patch(FancyBboxPatch((x, y), w, bh, boxstyle="round,pad=0,rounding_size=8",
                                    fc="#E3E3E3" if main else "white", alpha=1, ec=EDGE,
                                    lw=1.6 if main else 0.9, zorder=2))
        cx = x + w / 2
        ax.text(cx, y + 22, name, ha="center", va="center", fontsize=9.2, weight="bold", color=INK, zorder=3)
        ax.text(cx, y + 44, l1, ha="center", va="center", fontsize=7.9, color=INK if main else QUIET, zorder=3)
        ax.text(cx, y + 62, l2, ha="center", va="center", fontsize=7.9, color=INK if main else QUIET, zorder=3)

    xs = [36, 274, 512]; cs = [x + bw / 2 for x in xs]
    rA, rB, rC = 8, 142, 276
    box(xs[0], rA, bw, "0 · Benchmarks", "Exact Kyle values on the grid,", "uniqueness, noise floor")
    box(xs[1], rA, bw, "1 · Insider alone", "Market maker fixed at Kyle;", "calibrates the insider")
    box(xs[2], rA, bw, "2 · Market maker alone", "Insider fixed at Kyle;", "calibrates the market maker")
    box(230, rB, 300, "3 · Both sides learn", "Update rule × memory × learning speed", "the core experiment", main=True)
    box(xs[0], rC, bw, "B · Two market makers", "Profit-seeking; lowest λ", "wins the order flow")
    box(xs[1], rC, bw, "4 · Two insiders", "Do informed traders collude?", r"$\Delta_X$ and certification")
    box(xs[2], rC, bw, "5 · Deep RL (DQN)", "Does the feedback loop", "survive a neural network?")
    lk = dict(color=EDGE, lw=0.9, zorder=1)
    bus1, bus2 = rA + bh + 20, rB + bh + 20
    for c in cs:
        ax.plot([c, c], [rA + bh, bus1], **lk)
    ax.plot([cs[0], cs[2]], [bus1, bus1], **lk)
    ax.annotate("", xy=(380, rB), xytext=(380, bus1), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.9, mutation_scale=9))
    ax.plot([380, 380], [rB + bh, bus2], **lk)
    ax.plot([cs[0], cs[2]], [bus2, bus2], **lk)
    for c in cs:
        ax.annotate("", xy=(c, rC), xytext=(c, bus2), arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=0.9, mutation_scale=9))
    fig.savefig("fig1_plan.png")


# Figure 2: lambda vs Kyle by update rule and memory
def fig_lambda():
    groups = ["A: both bandit", "M: MM full feedback", "S: both full feedback", "DQN, both sides"]
    data = {  # memory -> values per group (None = not run)
        "none": [-10.0, -1.2, 0.0, None],
        "price only": [-8.8, -4.5, -0.8, -2.0],
        "full": [-9.4, -8.4, -24.6, -30.4],
    }
    style = {"none": (LIGHT, 1.0), "price only": (MID, 1.0), "full": (ACC, 1.0)}
    fig, ax = plt.subplots(figsize=(W, 2.9))
    bw = 0.26
    for j, (m, vals) in enumerate(data.items()):
        col, _ = style[m]
        for i, v in enumerate(vals):
            if v is None:
                continue
            x = i + (j - 1) * (bw + 0.02)
            ax.bar(x, min(v, -0.15), bw, color=col, edgecolor=EDGE, linewidth=0.6, hatch="////" if m == "none" else None,
                   label=f"memory: {m}" if i == 0 or (m != "none" and i == 0) else None)
            ax.text(x, min(v, 0) - 0.9, pct(v), ha="center", va="top", fontsize=8.2,
                    weight="bold" if m == "full" else "normal", color=INK)
    ax.axhline(0, color="#444444", lw=0.9)
    ax.set_xticks(range(4)); ax.set_xticklabels(groups, fontsize=9.2)
    ax.xaxis.tick_top(); ax.tick_params(axis="x", length=0, pad=4)
    ax.set_ylim(-36, 1.5); ax.set_xlim(-0.55, 3.55)
    ax.set_ylabel("λ vs. grid Kyle (%)")
    for s in ["right", "bottom", "top"]:
        ax.spines[s].set_visible(False)
    ax.set_yticks([0, -10, -20, -30]); ax.set_yticklabels(["0", "−10", "−20", "−30"])
    ax.grid(axis="y", color="#E3E3E3", lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="lower left", frameon=False, fontsize=8.6, ncol=1)
    fig.savefig("fig2_lambda.png")


# Figure 3: objective flips the sign
def fig_flip():
    rules = ["A: both bandit", "M: MM full feedback", "S: both full feedback"]
    va = [-9.4, -8.4, -24.6]; vb = [78.0, 10.2, 10.2]
    fig, ax = plt.subplots(figsize=(W, 2.3))
    h = 0.34
    for i in range(3):
        y = 2 - i
        ax.barh(y + h / 2 + 0.02, va[i], h, color=MID, label="A: one squared-error market maker (vs. grid Kyle)" if i == 0 else None)
        ax.barh(y - h / 2 - 0.02, vb[i], h, color=ACC, label="B: two profit-seeking market makers (vs. competitive λ)" if i == 0 else None)
        ax.text(va[i] - 1.2, y + h / 2 + 0.02, pct(va[i]), ha="right", va="center", fontsize=8.4, color=INK)
        ax.text(vb[i] + 1.2, y - h / 2 - 0.02, pct(vb[i]), ha="left", va="center", fontsize=8.4, color=INK)
    ax.axvline(0, color="#444444", lw=0.9)
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels(rules, fontsize=9.2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-40, 95); ax.set_ylim(-0.6, 3.05)
    ax.set_xlabel("λ vs. its benchmark, full memory (%)")
    ax.set_xticks([-25, 0, 25, 50, 75]); ax.set_xticklabels(["−25", "0", "+25", "+50", "+75"])
    for s in ["right", "top", "left"]:
        ax.spines[s].set_visible(False)
    ax.grid(axis="x", color="#E3E3E3", lw=0.6); ax.set_axisbelow(True)
    ax.legend(loc="upper right", frameon=False, fontsize=8.4)
    fig.savefig("fig3_flip.png")


# Figure 4: two insiders
def fig_insiders():
    bandit = [("Learning MM (M) · none", 0.36, 0.011), ("Learning MM (M) · price only†", 2.00, 0.126),
              ("Learning MM (M) · full", 1.22, 0.106), ("Fixed MM · none", 0.44, 0.011),
              ("Fixed MM · price only", 2.00, 0.131), ("Learning MM (A) · price only†", 2.08, 0.140)]
    full = [("Learning MM (S) · none", 0.000, 0.0), ("Learning MM (S) · price only", 0.003, 0.0),
            ("Fixed MM · none", 0.000, 0.0), ("Fixed MM · price only", 0.000, 0.0)]
    fig, ax = plt.subplots(figsize=(W, 3.5))
    ys, labels = [], []
    y = 0
    rows = [("Bandit-feedback insiders", bandit, ACC), ("Full-feedback insiders", full, MID)]
    heads = []
    for name, items, col in rows:
        heads.append((y, name)); y -= 1
        for lab, dx, eps in items:
            ax.barh(y, max(dx, 0.012), 0.62, color=col)
            txt = (f"{dx:.2f}" if dx >= 0.05 else f"{dx:.3f}") + f"  ·  ε = {eps:.3f}"
            ax.text(max(dx, 0) + 0.04, y, txt, va="center", fontsize=8.4, color=INK)
            ys.append(y); labels.append(lab); y -= 1
        y -= 0.4
    for hy, name in heads:
        ax.text(-0.03, hy, name, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=9.4, weight="bold", color=INK)
    ax.set_yticks(ys); ax.set_yticklabels(labels, fontsize=8.8); ax.tick_params(axis="y", length=0)
    ax.plot([0, 0], [y + 0.6, 0.55], color="#444444", lw=0.9)
    ax.plot([1, 1], [y + 0.6, 0.55], color="#777777", lw=0.8, ls=(0, (4, 3)))
    ax.text(0.03, 0.85, "competitive (0)", ha="center", fontsize=8.4, color=QUIET)
    ax.text(1, 0.85, "cartel (1)", ha="center", fontsize=8.4, color=QUIET)
    ax.set_xlim(-0.02, 2.75); ax.set_ylim(y + 0.6, 1.5)
    ax.set_xlabel(r"$\Delta_X$ measured against the $\lambda$ actually played")
    for s in ["right", "top", "left"]:
        ax.spines[s].set_visible(False)
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    fig.savefig("fig4_insiders.png")


if __name__ == "__main__":
    fig_plan(); fig_lambda(); fig_flip(); fig_insiders()
