"""
Experiment 1 (Experiment1.md): the insider learns by Q-learning against a
market maker fixed at the grid-Kyle lambda. Step 1 calibrates the learning
rate and exploration length; step 2 runs the main cells at the setting the
bias-first rule picks, on fresh seeds.

Run:
  python exp1.py                                  calibration sweep, then main runs
  python exp1.py --stage calibrate --alphas 0.03  part of the sweep (results merge into
                                                  experiment1_results.json, so it can run in pieces)
  python exp1.py --stage main                     pick the setting from a finished sweep, run main cells
  python exp1.py --stage sync                     step 3: synchronous insider sweep, then a "price only" check
  python exp1.py --quick                          smoke test (few seeds, short runs); writes
                                                  experiment1_quick.json, never the real results
Needs experiment0_results.json (python exp0.py). Plot with: python vis1.py
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from common import (CAP_MULT, CONV_WINDOW, DEFAULT, DELTA, EXPLORE_END, LOOSE_BAND, MAIN_SIGMA_U, N_LAM, N_LAM_BUCKETS,
                    N_PRICE_BUCKETS, N_V, N_X, PASS_SHARE, PASS_TOL, BIAS_MAX, SEEDS, WINDOW,
                    binned_informativeness, bias_first, config_key, exploration_times, fmt_ci, mark, njit)

EXP1_ALPHAS = [0.03, 0.01, 0.003, 0.001]   # calibration sweep (Experiment1.md, step 1)
EXP1_KS = [3, 10, 30]                       # exploratory visits per cell = K / alpha
SEED_CALIBRATE = 1_000   # calibration and main runs use different seeds, so the
SEED_MAIN = 2_000        # setting is never judged on the same draws that chose it
EXP1_SYNC_ALPHAS = [0.003, 0.001, 0.0003]   # synchronous insider (Experiment1.md, step 3)
EXP1_SYNC_K = 3
SEED_SYNC = 1_500        # synchronous sweep
SEED_SYNC_CHECK = 1_600  # check at the chosen alpha with "price only" history


@njit(cache=True)
def _insider_learns(seed, v_grid, order_menu, lam, sigma_u, edges, lam_bucket, n_lb, sync,
                    alpha, beta, delta, q0, t_explore, t_cap, conv_window, eval_T):
    """One run: an epsilon-greedy Q-learning insider against a fixed lambda.

    State = (value of v, last lambda bucket, last price bucket); n_lb = 1 drops the lambda
    bucket ("price only" history). Because lambda never changes, the lambda bucket is always
    lam_bucket. Asynchronous (sync False): only the order played is updated; strict convergence.
    Synchronous: after the round the insider recovers the noise u = p / lam - x and updates
    every order with the payoff it would have earned; loose convergence (every state's greedy
    order within LOOSE_BAND menu steps for conv_window rounds). Returns convergence
    information, the final greedy policy, the number of greedy-order changes after
    exploration, and a greedy evaluation window (no exploring, no learning)."""
    np.random.seed(seed)
    n_v, n_x = order_menu.shape
    n_pb = edges.shape[0] + 1
    n_s = n_v * n_lb * n_pb
    Q = np.empty((n_s, n_x))
    G = np.empty(n_s, np.int64)                 # greedy action in each state
    for s in range(n_s):
        vi = s // (n_lb * n_pb)
        for a in range(n_x):
            Q[s, a] = q0[vi, a]
        G[s] = np.argmax(Q[s])

    vi = np.random.randint(n_v)
    pb = n_pb // 2                              # start as if last price were middling
    eps, decay = 1.0, np.exp(-beta)
    t, last_change, converged = 0, 0, False
    g_lo, g_hi = G.copy(), G.copy()
    loose_start, loose_t, switches = t_explore, -1, 0
    while t < t_cap:
        s = (vi * n_lb + lam_bucket) * n_pb + pb
        a = np.random.randint(n_x) if np.random.random() < eps else G[s]
        x = order_menu[vi, a]
        p = lam * (x + np.random.normal(0.0, sigma_u))
        r = x * (v_grid[vi] - p)
        pbn = 0
        for e in edges:
            if p > e:
                pbn += 1
        vin = np.random.randint(n_v)
        g = G[s]
        if sync:
            u = p / lam - x                     # the noise, recovered after the round
            for j in range(n_x):
                xj = order_menu[vi, j]
                pj = lam * (xj + u)
                pbj = 0
                for e in edges:
                    if pj > e:
                        pbj += 1
                sn = (vin * n_lb + lam_bucket) * n_pb + pbj
                Q[s, j] += alpha * (xj * (v_grid[vi] - pj) + delta * Q[sn, G[sn]] - Q[s, j])
            best = np.argmax(Q[s])
            if best != g:
                G[s] = best
                last_change = t
        else:
            sn = (vin * n_lb + lam_bucket) * n_pb + pbn
            old = Q[s, a]
            Q[s, a] = old + alpha * (r + delta * Q[sn, G[sn]] - old)
            if a == g:
                if Q[s, a] < old:               # the greedy action got worse: rescan
                    best = np.argmax(Q[s])
                    if best != g:
                        G[s] = best
                        last_change = t
            elif Q[s, a] > Q[s, g]:             # another action overtook the greedy one
                G[s] = a
                last_change = t
        if t > t_explore and G[s] != g:
            switches += 1
        t += 1
        eps *= decay
        # converged only once exploration is over: with a small alpha the greedy policy
        # can sit still for 100,000 rounds early on simply because learning is slow
        if t == t_explore:
            for q in range(n_s):
                g_lo[q] = G[q]
                g_hi[q] = G[q]
            loose_start = t
        elif t > t_explore:
            if sync:
                g_lo[s] = min(g_lo[s], G[s])
                g_hi[s] = max(g_hi[s], G[s])
                if g_hi[s] - g_lo[s] > LOOSE_BAND:
                    for q in range(n_s):
                        g_lo[q] = G[q]
                        g_hi[q] = G[q]
                    loose_start = t
                if t - loose_start >= conv_window:
                    loose_t = t
                    break
            elif t - last_change >= conv_window:
                converged = True
                break
        vi, pb = vin, pbn

    ev_v = np.empty(eval_T)
    ev_p = np.empty(eval_T)
    ev_x = np.empty(eval_T)
    counts = np.zeros((n_v, n_x), np.int64)
    for k in range(eval_T):
        s = (vi * n_lb + lam_bucket) * n_pb + pb
        a = G[s]
        x = order_menu[vi, a]
        p = lam * (x + np.random.normal(0.0, sigma_u))
        ev_v[k], ev_p[k], ev_x[k] = v_grid[vi], p, x
        counts[vi, a] += 1
        pbn = 0
        for e in edges:
            if p > e:
                pbn += 1
        vi, pb = np.random.randint(n_v), pbn
    return converged, loose_t, t, last_change, switches, G, counts, ev_v, ev_p, ev_x


def exp1_setup(bench, sigma_u, n_lb=N_LAM_BUCKETS):
    """Everything a run needs for one sigma_u, read from experiment 0's results.
    n_lb = 1: the insider's state leaves out the lambda bucket ("price only" history)."""
    cfg = bench["part_b"]["configs"][config_key(sigma_u, N_X, N_LAM)]
    g = cfg["cases"]["one_insider"]["grid"]
    v = np.array(bench["part_b"]["value_grid"])
    lam_menu = np.array(cfg["lam_menu"])
    menu = np.array(cfg["order_multipliers"])[None, :] * cfg["kyle_slope"] * v[:, None]
    q0 = menu * (v[:, None] - lam_menu.mean() * menu) / (1 - DELTA)   # lambda uniform on its menu
    return {
        "sigma_u": sigma_u, "v": v, "menu": menu, "q0": q0,
        "lam": g["lam"], "n_lb": n_lb,
        "lam_bucket": g["lam_index"] * N_LAM_BUCKETS // len(lam_menu) if n_lb > 1 else 0,
        "edges": np.array(g["price_bucket_edges"]),
        "target_idx": np.array(g["order_index"][0]), "target_slope": g["slope_per_insider"][0],
        "target_profit": g["insider_profit_total"],
        "cells": N_V * n_lb * N_PRICE_BUCKETS * N_X,
    }


def exp1_one_run(task):
    """Run one seed and boil it down to the measures in Experiment1.md."""
    st, alpha, K, seed, eval_T, scale = (task[k] for k in ["setup", "alpha", "K", "seed", "eval_T", "scale"])
    sync = task.get("sync", False)
    beta, t_explore, t_cap = exploration_times(alpha, K, st["cells"])
    conv_window = CONV_WINDOW
    if scale < 1:   # --quick only: shorten everything, exploration included
        beta, t_explore, t_cap = beta / scale, int(t_explore * scale), int(t_cap * scale)
        conv_window = max(2_000, int(CONV_WINDOW * scale))
    start = time.time()
    strict, loose_t, t_end, last_change, switches, G, counts, ev_v, ev_p, ev_x = _insider_learns(
        seed, st["v"], st["menu"], st["lam"], st["sigma_u"], st["edges"], st["lam_bucket"], st["n_lb"], sync,
        alpha, beta, DELTA, st["q0"], t_explore, t_cap, conv_window, eval_T)
    converged = (loose_t >= 0) if sync else strict   # synchronous runs use the loose rule
    v, menu, lam = st["v"], st["menu"], st["lam"]
    slope = float((ev_x * ev_v).sum() / (ev_v ** 2).sum())
    modal = counts.argmax(axis=1)
    greedy = G.reshape(N_V, st["n_lb"], N_PRICE_BUCKETS)[:, st["lam_bucket"], :]
    profit_exact = float((counts * menu * (v[:, None] - lam * menu)).sum() / eval_T)
    return {
        "seed": seed, "converged": bool(converged), "converged_strict": bool(strict),
        "converged_loose": bool(loose_t >= 0), "rounds": int(t_end),
        "switches_per_100k": float(switches / max(t_end - t_explore, 1) * 100_000),
        "last_policy_change": int(last_change), "t_explore": t_explore, "t_cap": t_cap,
        "slope": slope, "slope_error": slope / st["target_slope"] - 1,
        "within_tol": bool(abs(slope / st["target_slope"] - 1) <= PASS_TOL),
        "exact_hits": int((modal == st["target_idx"]).sum()),
        "modal_orders": menu[np.arange(N_V), modal].tolist(),
        "profit_window": float((ev_x * (ev_v - ev_p)).mean()),
        "profit_exact": profit_exact, "profit_error": profit_exact / st["target_profit"] - 1,
        "history_ignored": int((greedy == greedy[:, :1]).all(axis=1).sum()),
        "history_spread_steps": float((greedy.max(axis=1) - greedy.min(axis=1)).mean()),
        "info_linear": float(np.corrcoef(ev_v, ev_p)[0, 1] ** 2),
        "info_binned": float(binned_informativeness(ev_v, ev_p)),
        "seconds": round(time.time() - start, 2),
    }


def exp1_summarize(runs):
    """Cell summary. Pass share counts every seed (a non-converged seed counts as a
    failure); averages use converged seeds only (Experiment0.md 2.5)."""
    conv = [r for r in runs if r["converged"]]
    err = np.array([r["slope_error"] for r in conv])
    out = {
        "n_seeds": len(runs), "n_converged": len(conv),
        "pass_share": float(np.mean([r["converged"] and r["within_tol"] for r in runs])),
        "median_rounds": float(np.median([r["rounds"] for r in runs])),
    }
    if "switches_per_100k" in runs[0]:
        out["switches_per_100k_median"] = float(np.median([r["switches_per_100k"] for r in runs]))
        out["n_converged_strict"] = int(sum(r.get("converged_strict", r["converged"]) for r in runs))
    if len(conv):
        half = 1.96 * err.std(ddof=1) / np.sqrt(len(err)) if len(err) > 1 else float("nan")
        out.update({
            "slope_error_mean": float(err.mean()), "slope_error_ci95": [float(err.mean() - half), float(err.mean() + half)],
            "slope_error_range": [float(err.min()), float(err.max())],
            "profit_error_mean": float(np.mean([r["profit_error"] for r in conv])),
            "exact_hits_mean": float(np.mean([r["exact_hits"] for r in conv])),
            "history_ignored_mean": float(np.mean([r["history_ignored"] for r in conv])),
            "history_spread_steps_mean": float(np.mean([r["history_spread_steps"] for r in conv])),
            "info_linear_mean": float(np.mean([r["info_linear"] for r in conv])),
            "info_binned_mean": float(np.mean([r["info_binned"] for r in conv])),
            "median_last_policy_change": float(np.median([r["last_policy_change"] for r in conv])),
        })
    return out


def _warm_up():
    """Compile the Numba kernel once in the parent so worker processes inherit it."""
    z = np.zeros(1)
    for sync in (False, True):
        _insider_learns(0, np.array([0.5, -0.5]), np.ones((2, 2)), 0.5, 1.0, np.array([0.0, 0.1, 0.2, 0.3]),
                        0, 5, sync, 0.1, 0.1, 0.95, np.zeros((2, 2)), 10, 20, 5, 5)
    return z


def exp1_run_cell(setup, alpha, K, seeds, eval_T=WINDOW, scale=1.0, workers=None, sync=False):
    tasks = [{"setup": setup, "alpha": alpha, "K": K, "seed": s, "eval_T": eval_T, "scale": scale, "sync": sync}
             for s in seeds]
    with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
        return pool.map(exp1_one_run, tasks, chunksize=1)


def run_experiment1(stage="all", alphas=None, ks=None, quick=False, workers=None):
    bench = json.loads(Path(__file__).with_name("experiment0_results.json").read_text())
    if "price_bucket_edges" not in bench["part_b"]["configs"][config_key(*DEFAULT)]["cases"]["one_insider"]["grid"]:
        raise SystemExit("experiment0_results.json predates the price buckets: run `python exp0.py` first.")
    path = Path(__file__).with_name("experiment1_quick.json" if quick else "experiment1_results.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["settings"] = {"delta": DELTA, "conv_window": CONV_WINDOW, "explore_end": EXPLORE_END,
                       "cap_mult": CAP_MULT, "pass_tol": PASS_TOL, "pass_share": PASS_SHARE,
                       "bias_max": BIAS_MAX, "selection_rule": "bias-first",
                       "alphas": EXP1_ALPHAS, "ks": EXP1_KS, "seeds": SEEDS, "window": WINDOW,
                       "grid": {"n_x": N_X, "n_lam": N_LAM, "n_lam_buckets": N_LAM_BUCKETS,
                                "n_price_buckets": N_PRICE_BUCKETS}}
    n_seeds, eval_T, scale = (4, 20_000, 0.02) if quick else (SEEDS, WINDOW, 1.0)
    _warm_up()
    setups = {su: exp1_setup(bench, su) for su in MAIN_SIGMA_U}
    cal = res.setdefault("calibration", {})

    if stage in ("all", "calibrate"):
        for alpha in alphas or EXP1_ALPHAS:
            for K in ks or EXP1_KS:
                t0 = time.time()
                runs = exp1_run_cell(setups[1.0], alpha, K, range(SEED_CALIBRATE, SEED_CALIBRATE + n_seeds),
                                     eval_T, scale, workers)
                summ = exp1_summarize(runs)
                cal[f"alpha={alpha:g},K={K}"] = {"alpha": alpha, "K": K, "summary": summ, "runs": runs}
                print(f"  calibrate alpha={alpha:<6g} K={K:<3d} pass {summ['pass_share']:5.0%}  "
                      f"converged {summ['n_converged']}/{summ['n_seeds']}  "
                      f"slope error {summ.get('slope_error_mean', float('nan')):+.1%}  "
                      f"({time.time() - t0:.0f} s)", flush=True)
                path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))

    if stage == "sync":   # step 3, added 2026-11-27; not part of "all", which reproduces steps 1 and 2
        scal = res.setdefault("sync_calibration", {})
        for alpha in alphas or EXP1_SYNC_ALPHAS:
            t0 = time.time()
            runs = exp1_run_cell(setups[1.0], alpha, EXP1_SYNC_K, range(SEED_SYNC, SEED_SYNC + n_seeds),
                                 eval_T, scale, workers, sync=True)
            summ = exp1_summarize(runs)
            scal[f"alpha={alpha:g},K={EXP1_SYNC_K}"] = {"alpha": alpha, "K": EXP1_SYNC_K, "summary": summ, "runs": runs}
            print(f"  sync alpha={alpha:<6g} pass {summ['pass_share']:5.0%}  converged (loose) {summ['n_converged']}/"
                  f"{summ['n_seeds']}, strict {summ['n_converged_strict']}  slope error "
                  f"{summ.get('slope_error_mean', float('nan')):+.1%} (95% CI {fmt_ci(summ.get('slope_error_ci95'))})  "
                  f"exact hits {summ.get('exact_hits_mean', float('nan')):.1f}/10  switches/100k "
                  f"{summ['switches_per_100k_median']:.0f}  median rounds {summ['median_rounds']:,.0f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
            path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))
        if all(f"alpha={a:g},K={EXP1_SYNC_K}" in scal for a in EXP1_SYNC_ALPHAS):
            chosen = bias_first(scal, EXP1_SYNC_ALPHAS, [EXP1_SYNC_K], "slope_error")
            res["chosen_sync"] = chosen
            if chosen is None:
                print("  No synchronous alpha passed.")
            else:
                st_po = exp1_setup(bench, 1.0, n_lb=1)
                runs = exp1_run_cell(st_po, chosen["alpha"], chosen["K"],
                                     range(SEED_SYNC_CHECK, SEED_SYNC_CHECK + n_seeds), eval_T, scale, workers, sync=True)
                summ = exp1_summarize(runs)
                res["sync_price_only_check"] = {"alpha": chosen["alpha"], "K": chosen["K"], "summary": summ, "runs": runs}
                print(f"  chosen sync alpha={chosen['alpha']:g}; price-only check: pass {summ['pass_share']:.0%}, "
                      f"converged {summ['n_converged']}/{summ['n_seeds']}, slope error "
                      f"{summ.get('slope_error_mean', float('nan')):+.1%} (95% CI {fmt_ci(summ.get('slope_error_ci95'))})")
            path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))

    if stage in ("all", "main"):
        missing = [f"alpha={a:g},K={K}" for a in EXP1_ALPHAS for K in EXP1_KS if f"alpha={a:g},K={K}" not in cal]
        if missing:
            raise SystemExit(f"Calibration incomplete, missing: {', '.join(missing)}")
        chosen = bias_first(cal, EXP1_ALPHAS, EXP1_KS, "slope_error")
        res["chosen"] = chosen
        if chosen is None:
            res["checks"] = {"pass": False, "note": "No alpha in the sweep passed: stop (Experiment1.md)."}
            path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))
            print("  No setting passed calibration. Stop rule: do not run experiment 3.")
            return res
        beta, t_explore, t_cap = exploration_times(chosen["alpha"], chosen["K"], setups[1.0]["cells"])
        chosen.update({"beta": beta, "t_explore": t_explore, "t_cap": t_cap})
        print(f"  chosen: alpha={chosen['alpha']:g}, K={chosen['K']} (beta={beta:.3g}, "
              f"exploration below 1% after {t_explore:,} rounds)")
        main = res["main"] = {}
        for i, su in enumerate(MAIN_SIGMA_U):
            # Menus, buckets and exploration are all defined relative to Kyle, so sigma_u = 2 is
            # an exact rescaling of sigma_u = 1: with the same seeds it would repeat the same
            # run. Different seeds make it an independent replicate as well as a code check.
            first = SEED_MAIN + 100 * i
            runs = exp1_run_cell(setups[su], chosen["alpha"], chosen["K"],
                                 range(first, first + n_seeds), eval_T, scale, workers)
            main[f"sigma_u={su:g}"] = {"sigma_u": su, "target_slope": setups[su]["target_slope"],
                                       "target_profit": setups[su]["target_profit"],
                                       "target_orders": (setups[su]["menu"][np.arange(N_V), setups[su]["target_idx"]]).tolist(),
                                       "summary": exp1_summarize(runs), "runs": runs}
        s1, s2 = (main[f"sigma_u={su:g}"]["summary"] for su in MAIN_SIGMA_U)
        learned = [np.mean([r["slope"] for r in main[f"sigma_u={su:g}"]["runs"] if r["converged"]])
                   for su in MAIN_SIGMA_U]
        target_ratio = setups[2.0]["target_slope"] / setups[1.0]["target_slope"]
        res["checks"] = {
            "pass_sigma_u_1": s1["pass_share"] >= PASS_SHARE,
            "pass_sigma_u_2": s2["pass_share"] >= PASS_SHARE,
            "slope_ratio_learned": float(learned[1] / learned[0]), "slope_ratio_target": float(target_ratio),
            "scaling_ok": bool(abs(learned[1] / learned[0] / target_ratio - 1) <= PASS_TOL),
            "leftover_bias": {"sigma_u=1": s1.get("slope_error_ci95"), "sigma_u=2": s2.get("slope_error_ci95")},
        }
        res["checks"]["pass"] = bool(res["checks"]["pass_sigma_u_1"] and res["checks"]["pass_sigma_u_2"]
                                     and res["checks"]["scaling_ok"])
        for su, sm in zip(MAIN_SIGMA_U, (s1, s2)):
            print(f"  main sigma_u={su:g}: pass {sm['pass_share']:.0%}, converged {sm['n_converged']}/{sm['n_seeds']}, "
                  f"slope error {sm.get('slope_error_mean', float('nan')):+.1%} "
                  f"(95% CI {fmt_ci(sm.get('slope_error_ci95'))}), history ignored {sm.get('history_ignored_mean', 0):.1f}/10 "
                  f"(spread {sm.get('history_spread_steps_mean', 0):.2f} menu steps)")
        c = res["checks"]
        print(f"  scaling: learned slope ratio {c['slope_ratio_learned']:.3f} vs target {c['slope_ratio_target']:.3f}  "
              f"{mark(c['scaling_ok'])}")
        print(f"  EXPERIMENT 1: {mark(c['pass'])}")
        path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))
    print(f"Saved {path.name}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "calibrate", "main", "sync"])
    ap.add_argument("--alphas", type=float, nargs="+")
    ap.add_argument("--ks", type=int, nargs="+")
    ap.add_argument("--quick", action="store_true", help="smoke test: few seeds, short runs")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    run_experiment1(args.stage, args.alphas, args.ks, args.quick, args.workers)


if __name__ == "__main__":
    main()
