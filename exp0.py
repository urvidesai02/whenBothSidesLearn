"""
Experiment 0 (Experiment0.md): no agent learns. Both sides play fixed
strategies so we can
  A. check the simulator against Kyle's closed-form formulas,
  B. compute the best outcome reachable on our action grids (grid benchmark),
     and count every equilibrium on each grid to check the benchmark is unique,
  C. measure how much results move from seed to seed by luck alone.

Run:   python exp0.py
Writes experiment0_results.json next to this file. Later experiments read
their targets (and the price-bucket edges) from it. Plot with: python vis0.py
"""

import itertools
import json
from pathlib import Path

import numpy as np

from common import (BENCH_CONFIGS, DEFAULT, EXP4, LAM_SPAN, MARGIN, N_BINS, N_LAM, N_PRICE_BUCKETS, N_V, N_X,
                    PASS_SE, SD_RATIO, SEEDS, SIGMA_U, SIGMA_V, WINDOW, binned_informativeness, config_key,
                    expected_outcome, kyle, mark, menus, price_bucket_edges, value_grid)


def predicted_profit_sd(v, x, X, lam, sigma_u):
    """Per-round standard deviation of one insider's profit x(v - lam X) - lam x u."""
    a = x * (v - lam * X)
    return float(np.sqrt(a.var() + lam ** 2 * sigma_u ** 2 * np.mean(x ** 2)))


# ---------------------------------------------------------------------------
# Part B: grid equilibrium by alternating exact best responses
# ---------------------------------------------------------------------------
def mm_best(v, X, lam_menu, sigma_u):
    """Index of the lambda on the menu with the smallest expected squared pricing error."""
    mse = lam_menu ** 2 * (np.mean(X ** 2) + sigma_u ** 2) - 2 * lam_menu * np.mean(X * v)
    return int(np.argmin(mse))


def insider_best(v, others, lam, order_menu):
    """For each value of v, the menu order maximizing x (v - lam (x + others))."""
    profit = order_menu * (v[:, None] - lam * (order_menu + others[:, None]))
    return profit.argmax(axis=1)


def cartel_best(v, lam, order_menu, n_insiders):
    """Cartel: all insiders send the same menu order, chosen to maximize joint profit."""
    profit = n_insiders * order_menu * (v[:, None] - lam * n_insiders * order_menu)
    return profit.argmax(axis=1)


def solve_grid(v, sigma_v_d, sigma_u, lam_menu, mult, b_k, n_insiders=1, cartel=False, max_iter=500):
    """Grid equilibrium: insiders best-respond in turn, then the market maker; repeat until
    a full round changes nothing. Starts from the menu points nearest the Kyle benchmark."""
    order_menu = mult[None, :] * b_k * v[:, None]                       # (n_v, n_x)
    lam_k, b = kyle(sigma_v_d, sigma_u, n_insiders, cartel)
    lam_i = int(np.argmin(np.abs(lam_menu - lam_k)))
    start = np.argmin(np.abs(order_menu - (b * v)[:, None]), axis=1)
    choice = [start.copy() for _ in range(n_insiders)]
    rows = np.arange(len(v))
    seen = {}

    for it in range(max_iter):
        key = (lam_i,) + tuple(int(c) for ch in choice for c in ch)
        if key in seen:
            status = "converged" if seen[key] == it - 1 else "cycle"
            break
        seen[key] = it
        lam = lam_menu[lam_i]
        if cartel:
            common = cartel_best(v, lam, order_menu, n_insiders)
            choice = [common.copy() for _ in range(n_insiders)]
        else:
            for i in range(n_insiders):
                others = sum(order_menu[rows, choice[j]] for j in range(n_insiders) if j != i) \
                    if n_insiders > 1 else np.zeros_like(v)
                choice[i] = insider_best(v, others, lam, order_menu)
        X = sum(order_menu[rows, c] for c in choice)
        lam_i = mm_best(v, X, lam_menu, sigma_u)
    else:
        status = "max_iter"

    orders = [order_menu[rows, c] for c in choice]
    out = expected_outcome(v, orders, lam_menu[lam_i], sigma_u)
    out.update({
        "status": status,
        "iterations": it,
        "lam_index": lam_i,
        "order_index": [c.tolist() for c in choice],
        "order_multiplier": [mult[c].tolist() for c in choice],
        "orders": [o.tolist() for o in orders],
    })
    return out


def _near_max(a, axis=None):
    """True where a is within rounding error of its maximum (ties count as best)."""
    m = a.max(axis=axis, keepdims=axis is not None)
    return a >= m - 1e-12 * (1 + np.abs(m))


def per_v_equilibria(v, lam, order_menu, n_insiders, cartel):
    """With lambda fixed, each insider's profit adds up separately over the values of v,
    so the insiders' game splits into one small game per value. Returns, for each value,
    every equilibrium as a tuple of menu indices (one per insider)."""
    out = []
    for k in range(len(v)):
        m = order_menu[k]
        if n_insiders == 1 or cartel:
            I = n_insiders
            best = np.flatnonzero(_near_max(I * m * (v[k] - lam * I * m)))
            out.append([(int(b),) * I for b in best])
        else:  # two competing insiders: P[a, b] = profit from order a when the other sends b
            P = m[:, None] * (v[k] - lam * (m[:, None] + m[None, :]))
            br = _near_max(P, axis=0)                 # br[a, b]: a is a best response to b
            a_idx, b_idx = np.nonzero(br & br.T)      # each is a best response to the other
            out.append([(int(a), int(b)) for a, b in zip(a_idx, b_idx)])
    return out


def equilibrium_census(v, sigma_u, lam_menu, mult, b_k, n_insiders=1, cartel=False,
                       max_combos=2_000_000):
    """Every pure equilibrium on the grid, found by exhaustive search (not random starts).

    For each lambda on the menu: list the insiders' equilibria at each value of v, combine
    them across values, and keep the combinations to which that same lambda is the market
    maker's best response. The market maker only cares about the total order X, so
    combinations are enumerated over distinct totals.

    Returns the number of distinct outcomes (lambda and total order X) and the number of
    distinct strategy profiles (swapping the two insiders' labels counts as the same profile).
    """
    order_menu = mult[None, :] * b_k * v[:, None]
    outcomes = []
    for li, lam in enumerate(lam_menu):
        groups = []                                    # per value: total order -> equilibria
        for k, eqs in enumerate(per_v_equilibria(v, lam, order_menu, n_insiders, cartel)):
            g = {}
            for e in eqs:
                g.setdefault(round(float(sum(order_menu[k][i] for i in e)), 12), []).append(e)
            groups.append(g)
        totals = [list(g) for g in groups]
        n_comb = int(np.prod([len(t) for t in totals]))
        if n_comb > max_combos:
            raise RuntimeError(f"census too large ({n_comb:,} combinations) at lambda {lam:.4f}")
        for combo in itertools.product(*totals):
            X = np.array(combo)
            mse = lam_menu ** 2 * (np.mean(X ** 2) + sigma_u ** 2) - 2 * lam_menu * np.mean(X * v)
            if not _near_max(-mse)[li]:
                continue                               # market maker would move lambda
            eqs = [groups[k][t] for k, t in enumerate(combo)]
            ordered = int(np.prod([len(e) for e in eqs]))
            if n_insiders == 2 and not cartel:         # Burnside: count profiles up to relabeling
                fixed = int(np.prod([sum(1 for e_ in e if e_[0] == e_[1]) for e in eqs]))
                profiles = (ordered + fixed) // 2
            else:
                profiles = ordered
            out = expected_outcome(v, [X], lam, sigma_u)   # totals only depend on X
            outcomes.append({"lam": float(lam), "lam_index": li,
                             "insider_profit_total": out["insider_profit_total"],
                             "info_bayes": out["info_bayes"],
                             "total_orders": X.tolist(), "n_profiles": profiles})
    n_profiles = sum(o["n_profiles"] for o in outcomes)
    return {"n_outcomes": len(outcomes), "n_profiles": n_profiles,
            "unique": len(outcomes) == 1 and n_profiles == 1, "outcomes": outcomes}


# ---------------------------------------------------------------------------
# Simulation (Parts A and C)
# ---------------------------------------------------------------------------
def simulate(rng, T, sigma_u, lam, slopes=None, sigma_v=None, v_grid=None, orders=None):
    """One window of T rounds with fixed strategies.

    Continuous case: give sigma_v and slopes (x_i = b_i v).
    Grid case: give v_grid and orders (order of each insider for each grid value).
    """
    if v_grid is None:
        v = rng.normal(0, sigma_v, T)
        xs = [b * v for b in slopes]
    else:
        k = rng.integers(0, len(v_grid), T)
        v = v_grid[k]
        xs = [np.asarray(o)[k] for o in orders]
    u = rng.normal(0, sigma_u, T)
    X = np.sum(xs, axis=0)
    p = lam * (X + u)
    insider = [x * (v - p) for x in xs]
    noise = u * (v - p)
    mm = (X + u) * (p - v)
    return {
        "insider_each": [float(a.mean()) for a in insider],
        "insider_total": float(np.sum(insider, axis=0).mean()),
        "noise": float(noise.mean()),
        "mm": float(mm.mean()),
        "zero_sum_max_error": float(np.abs(np.sum(insider, axis=0) + noise + mm).max()),
        "info_linear": float(np.corrcoef(v, p)[0, 1] ** 2),
        "info_binned": float(binned_informativeness(v, p)),
    }


def run_seeds(case_id, **kwargs):
    """Run SEEDS windows, each with its own reproducible random stream."""
    runs = [simulate(np.random.default_rng([case_id, s]), WINDOW, **kwargs) for s in range(SEEDS)]
    keys = ["insider_total", "noise", "mm", "info_linear", "info_binned"]
    summary = {}
    for key in keys:
        vals = np.array([r[key] for r in runs])
        summary[key] = {"mean": float(vals.mean()), "sd_across_seeds": float(vals.std(ddof=1))}
    each = np.array([r["insider_each"] for r in runs])
    summary["insider_each"] = {"mean": each.mean(axis=0).tolist(),
                               "sd_across_seeds": each.std(axis=0, ddof=1).tolist()}
    summary["zero_sum_max_error"] = max(r["zero_sum_max_error"] for r in runs)
    return summary


# ---------------------------------------------------------------------------
# Experiment 0
# ---------------------------------------------------------------------------
def within_se(sim, key, target):
    se = sim[key]["sd_across_seeds"] / np.sqrt(SEEDS)
    gap = sim[key]["mean"] - target
    return {"target": float(target), "mean": sim[key]["mean"], "se": float(se),
            "gap_in_se": float(gap / se) if se > 0 else 0.0, "pass": bool(abs(gap) <= PASS_SE * se)}


def part_a():
    """Continuous Kyle vs. its formulas."""
    lam, b = kyle(SIGMA_V, SIGMA_U)
    kyle_profit = SIGMA_V * SIGMA_U / 2
    sim = run_seeds(0, sigma_u=SIGMA_U, lam=lam, slopes=[b], sigma_v=SIGMA_V)
    checks = {
        "insider_profit": within_se(sim, "insider_total", kyle_profit),
        "noise_profit": within_se(sim, "noise", -kyle_profit),
        "mm_profit": within_se(sim, "mm", 0.0),
        "info_linear": within_se(sim, "info_linear", 0.5),
        "zero_sum": {"max_error": sim["zero_sum_max_error"], "pass": sim["zero_sum_max_error"] < 1e-9},
    }
    # Noise-floor prediction for this case: Var = (B - lam B^2)^2 2 sv^4 + lam^2 B^2 sv^2 su^2
    var = (b - lam * b * b) ** 2 * 2 * SIGMA_V ** 4 + lam ** 2 * b ** 2 * SIGMA_V ** 2 * SIGMA_U ** 2
    predicted_sd = float(np.sqrt(var / WINDOW))
    ratio = sim["insider_total"]["sd_across_seeds"] / predicted_sd
    checks["noise_floor"] = {"predicted_sd": predicted_sd,
                             "measured_sd": sim["insider_total"]["sd_across_seeds"],
                             "ratio": float(ratio), "pass": SD_RATIO[0] <= ratio <= SD_RATIO[1]}
    checks["info_binned_bias"] = float(sim["info_binned"]["mean"] - 0.5)
    return {"lam": lam, "beta": b, "simulation": sim, "checks": checks}


def part_b():
    """Grid benchmarks for every configuration later experiments use."""
    v = value_grid()
    sigma_v_d = float(v.std())
    out = {"value_grid": v.tolist(), "sigma_v_discretized": sigma_v_d, "configs": {}}
    for c in BENCH_CONFIGS:
        su, n_x, n_lam = c["sigma_u"], c["n_x"], c["n_lam"]
        lam_menu, mult, b_k = menus(sigma_v_d, su, n_x=n_x, n_lam=n_lam)
        cfg = {**c, "lam_menu": lam_menu.tolist(), "lam_step": float(lam_menu[1] - lam_menu[0]),
               "order_multipliers": mult.tolist(), "kyle_slope": b_k, "cases": {}}
        for name, I, cartel in [("one_insider", 1, False),
                                ("two_competitive", 2, False),
                                ("two_cartel", 2, True)]:
            lam_k, b = kyle(sigma_v_d, su, I, cartel)
            theory = expected_outcome(v, [b * v] * I, lam_k, su)
            grid = solve_grid(v, sigma_v_d, su, lam_menu, mult, b_k, I, cartel)
            grid["gap_vs_theory"] = {
                "lam": grid["lam"] / theory["lam"] - 1,
                "slope": grid["slope_per_insider"][0] / theory["slope_per_insider"][0] - 1,
                "insider_profit_total": grid["insider_profit_total"] / theory["insider_profit_total"] - 1,
            }
            census = equilibrium_census(v, su, lam_menu, mult, b_k, I, cartel)
            census["reported_is_listed"] = any(
                o["lam_index"] == grid["lam_index"]
                and np.allclose(o["total_orders"], np.sum(grid["orders"], axis=0))
                for o in census["outcomes"])
            grid["price_bucket_edges"] = price_bucket_edges(
                v, np.sum(grid["orders"], axis=0), grid["lam"], su, N_PRICE_BUCKETS)
            cfg["cases"][name] = {"theory": theory, "grid": grid, "census": census}
        comp = cfg["cases"]["two_competitive"]["grid"]["lam"]
        cart = cfg["cases"]["two_cartel"]["grid"]["lam"]
        cfg["competitive_vs_cartel_lam_steps"] = round(abs(cart - comp) / cfg["lam_step"])
        out["configs"][config_key(su, n_x, n_lam)] = cfg
    return out


def part_c(bench):
    """Seed-to-seed spread with the grid strategies: one insider on the default grid,
    two insiders on the experiment 4 grid."""
    v = np.array(bench["value_grid"])
    out = {}
    for case_id, name in enumerate(["one_insider", "two_competitive", "two_cartel"], start=1):
        key = config_key(*(DEFAULT if name == "one_insider" else EXP4))
        g = bench["configs"][key]["cases"][name]["grid"]
        orders = [np.array(o) for o in g["orders"]]
        X = np.sum(orders, axis=0)
        sim = run_seeds(case_id, sigma_u=SIGMA_U, lam=g["lam"], v_grid=v, orders=orders)
        predicted = predicted_profit_sd(v, orders[0], X, g["lam"], SIGMA_U) / np.sqrt(WINDOW)
        measured = sim["insider_each"]["sd_across_seeds"][0]
        out[name] = {
            "config": key,
            "simulation": sim,
            "exact": {k: g[k] for k in ["insider_profit_total", "noise_profit", "mm_profit",
                                        "info_linear", "info_bayes"]},
            "noise_floor": {"predicted_sd_per_insider": float(predicted), "measured_sd": measured,
                            "ratio": float(measured / predicted),
                            "pass": SD_RATIO[0] <= measured / predicted <= SD_RATIO[1]},
            "insider_profit_check": within_se(sim, "insider_total", g["insider_profit_total"]),
            "info_binned_bias": float(sim["info_binned"]["mean"] - g["info_bayes"]),
            "zero_sum_pass": sim["zero_sum_max_error"] < 1e-9,
        }
    comp = out["two_competitive"]["simulation"]["insider_total"]
    cart = out["two_cartel"]["simulation"]["insider_total"]
    gap = cart["mean"] - comp["mean"]
    out["collusion_gap_vs_noise"] = {
        "profit_gap": float(gap),
        "gap_in_seed_sds": float(gap / max(comp["sd_across_seeds"], cart["sd_across_seeds"])),
    }
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def report(a, b, c):
    print("=" * 72)
    print("PART A  Continuous Kyle vs. formulas  (sigma_v = sigma_u = 1)")
    print("=" * 72)
    for k in ["insider_profit", "noise_profit", "mm_profit", "info_linear"]:
        r = a["checks"][k]
        print(f"  {k:16s} target {r['target']:+.4f}  mean {r['mean']:+.4f}  "
              f"gap {r['gap_in_se']:+.2f} SE   {mark(r['pass'])}")
    z = a["checks"]["zero_sum"]
    print(f"  zero-sum identity  max error {z['max_error']:.1e}   {mark(z['pass'])}")
    nf = a["checks"]["noise_floor"]
    print(f"  noise floor  predicted SD {nf['predicted_sd']:.4f}  measured {nf['measured_sd']:.4f}  "
          f"ratio {nf['ratio']:.2f}   {mark(nf['pass'])}")
    print(f"  binned informativeness bias ({N_BINS} buckets): {a['checks']['info_binned_bias']:+.4f}")

    print()
    print("=" * 72)
    print(f"PART B  Grid benchmarks  (v on {N_V} values, sigma_v = {b['sigma_v_discretized']:.4f})")
    print("=" * 72)
    for cname, cfg in b["configs"].items():
        print(f"  [{cname}]  used by {cfg['used_by']}")
        print(f"    lam menu {cfg['lam_menu'][0]:.3f}..{cfg['lam_menu'][-1]:.3f} (step {cfg['lam_step']:.4f})  "
              f"orders {cfg['order_multipliers'][0]:.2f}x..{cfg['order_multipliers'][-1]:.2f}x Kyle  "
              f"competitive vs cartel lambda: {cfg['competitive_vs_cartel_lam_steps']} steps apart")
        for name, case in cfg["cases"].items():
            t, g, cen = case["theory"], case["grid"], case["census"]
            gap = g["gap_vs_theory"]
            eq = ("unique" if cen["unique"] else
                  f"NOT unique: {cen['n_outcomes']} outcomes, {cen['n_profiles']} profiles")
            print(f"    {name:16s} "
                  f"lam {t['lam']:.4f} -> {g['lam']:.4f} ({gap['lam']:+.1%})  "
                  f"slope {t['slope_per_insider'][0]:.4f} -> {g['slope_per_insider'][0]:.4f} ({gap['slope']:+.1%})  "
                  f"profit {t['insider_profit_total']:.4f} -> {g['insider_profit_total']:.4f}  "
                  f"info {g['info_bayes']:.3f}   equilibrium: {eq}")
            if not cen["unique"]:
                for o in cen["outcomes"]:
                    print(f"        lam {o['lam']:.4f}  profit {o['insider_profit_total']:.4f}  "
                          f"info {o['info_bayes']:.3f}  ({o['n_profiles']} profiles)")
            if not cen["reported_is_listed"]:
                print("        WARNING: reported grid equilibrium not found by the census")

    print()
    print("=" * 72)
    print(f"PART C  Noise floor on the grid  ({SEEDS} seeds x {WINDOW:,} rounds)")
    print("=" * 72)
    for name in ["one_insider", "two_competitive", "two_cartel"]:
        r = c[name]
        nf, pc = r["noise_floor"], r["insider_profit_check"]
        print(f"  {name:16s} [{r['config']}]\n  {'':16s} profit {pc['mean']:.4f} (exact {pc['target']:.4f}, {pc['gap_in_se']:+.2f} SE, "
              f"{mark(pc['pass'])})  SD per insider {nf['measured_sd']:.4f} vs {nf['predicted_sd_per_insider']:.4f} "
              f"predicted ({mark(nf['pass'])})  binned info bias {r['info_binned_bias']:+.4f}  "
              f"zero-sum {mark(r['zero_sum_pass'])}")
    g = c["collusion_gap_vs_noise"]
    print(f"  cartel - competitive total profit: {g['profit_gap']:+.4f}  "
          f"= {g['gap_in_seed_sds']:.1f} seed-to-seed SDs")


def run_experiment0():
    a = part_a()
    b = part_b()
    c = part_c(b)
    report(a, b, c)
    results = {
        "settings": {"sigma_v": SIGMA_V, "sigma_u": SIGMA_U, "n_v": N_V, "n_x": N_X, "n_lam": N_LAM,
                     "margin": MARGIN, "lam_span": LAM_SPAN, "window": WINDOW, "seeds": SEEDS,
                     "n_bins": N_BINS, "pass_se": PASS_SE, "sd_ratio": SD_RATIO,
                     "bench_configs": BENCH_CONFIGS},
        "part_a": a, "part_b": b, "part_c": c,
    }
    path = Path(__file__).with_name("experiment0_results.json")
    path.write_text(json.dumps(results, indent=2, default=lambda o: o.item()))  # numpy -> Python
    print(f"\nSaved {path.name}")


if __name__ == "__main__":
    run_experiment0()
