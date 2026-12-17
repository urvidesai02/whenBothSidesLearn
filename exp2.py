"""
Experiment 2 (Experiment2.md): the market maker learns lambda by Q-learning
against an insider fixed at the grid-Kyle orders, asynchronously and
synchronously. Calibration sweeps first, then main runs on fresh seeds.

Run:
  python exp2.py                                       everything
  python exp2.py --stage calibrate [--alphas ...] [--ks ...]   asynchronous sweep (results merge)
  python exp2.py --stage sync [--alphas ...]           synchronous sweep
  python exp2.py --stage main                          pick settings, run main cells
Needs experiment0_results.json (python exp0.py). Plot with: python vis2.py
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from common import (BIAS_MAX, CAP_MULT, CONV_WINDOW, DELTA, EXPLORE_END, LOOSE_BAND, MAIN_SIGMA_U, N_LAM,
                    N_LAM_BUCKETS, N_PRICE_BUCKETS, N_X, PASS_SHARE, PASS_TOL, SEEDS, WINDOW,
                    binned_informativeness, bias_first, config_key, exploration_times, fmt_ci, mark, njit)

EXP2_ALPHAS = [0.03, 0.01, 0.003, 0.001]       # asynchronous calibration sweep
EXP2_KS = [3, 10, 30]
EXP2_SYNC_ALPHAS = [0.003, 0.001, 0.0003]      # synchronous sweep (Experiment2.md, step 2)
EXP2_SYNC_K = 3                                # synchronous runs: exploration length fixed at K = 3
SWITCH_BIN = 100_000                           # greedy-lambda switches counted per 100,000 rounds
SEED2_CALIBRATE, SEED2_SYNC, SEED2_MAIN, SEED2_SYNC_MAIN = 3_000, 5_000, 4_000, 6_000


@njit(cache=True)
def _mm_learns(seed, v_grid, x_fixed, lam_menu, sigma_u, edges, alpha, beta, delta, q0,
               sync, t_explore, t_cap, conv_window, eval_T, bin_size):
    """One run: an epsilon-greedy Q-learning market maker against a fixed insider.

    State = (last lambda bucket, last price bucket); action = lambda on the menu.
    Asynchronous: only the lambda played is updated. Synchronous: after the round the
    market maker knows y and v, so it updates every lambda' with its own payoff
    -(lambda' y - v)^2 and its own next state (lambda' bucket, bucket of lambda' y).

    Strict convergence (Calvano): once exploration is below 1%, the greedy policy is
    unchanged for conv_window rounds. Loose convergence (synchronous runs only, Experiment2.md):
    each state's greedy lambda stays within a band of LOOSE_BAND menu steps for conv_window rounds.
    Asynchronous runs stop at strict convergence, synchronous runs at loose convergence."""
    np.random.seed(seed)
    n_lam, n_v = lam_menu.shape[0], v_grid.shape[0]
    n_pb, n_lb = edges.shape[0] + 1, 5
    per_lb = n_lam // n_lb
    n_s = n_lb * n_pb
    Q = np.empty((n_s, n_lam))
    G = np.empty(n_s, np.int64)
    for s in range(n_s):
        for a in range(n_lam):
            Q[s, a] = q0[a]
        G[s] = np.argmax(Q[s])
    gmin, gmax = G.copy(), G.copy()
    loose_start, loose_t = t_explore, -1
    switches = np.zeros(t_cap // bin_size + 1, np.int64)

    lb, pb = n_lb // 2, n_pb // 2
    eps, decay = 1.0, np.exp(-beta)
    t, last_change, converged = 0, 0, False
    while t < t_cap:
        s = lb * n_pb + pb
        a = np.random.randint(n_lam) if np.random.random() < eps else G[s]
        vi = np.random.randint(n_v)
        v = v_grid[vi]
        y = x_fixed[vi] + np.random.normal(0.0, sigma_u)
        p = lam_menu[a] * y
        if sync:
            for j in range(n_lam):
                pj = lam_menu[j] * y
                pbj = 0
                for e in edges:
                    if pj > e:
                        pbj += 1
                sj = (j // per_lb) * n_pb + pbj
                Q[s, j] += alpha * (-(pj - v) ** 2 + delta * Q[sj, G[sj]] - Q[s, j])
            best = np.argmax(Q[s])
            if best != G[s]:
                G[s] = best
                last_change = t
                switches[t // bin_size] += 1
        else:
            pbn = 0
            for e in edges:
                if p > e:
                    pbn += 1
            sn = (a // per_lb) * n_pb + pbn
            old = Q[s, a]
            Q[s, a] = old + alpha * (-(p - v) ** 2 + delta * Q[sn, G[sn]] - old)
            g = G[s]
            changed = False
            if a == g:
                if Q[s, a] < old:
                    best = np.argmax(Q[s])
                    if best != g:
                        G[s] = best
                        changed = True
            elif Q[s, a] > Q[s, g]:
                G[s] = a
                changed = True
            if changed:
                last_change = t
                switches[t // bin_size] += 1
        pbn = 0
        for e in edges:
            if p > e:
                pbn += 1
        lb, pb = a // per_lb, pbn
        t += 1
        eps *= decay
        if t == t_explore:                       # start the loose-convergence window
            for k in range(n_s):
                gmin[k] = G[k]
                gmax[k] = G[k]
            loose_start = t
        elif t > t_explore:
            g = G[s]
            if g < gmin[s]:
                gmin[s] = g
            if g > gmax[s]:
                gmax[s] = g
            if gmax[s] - gmin[s] > LOOSE_BAND:   # band broken: restart the window
                for k in range(n_s):
                    gmin[k] = G[k]
                    gmax[k] = G[k]
                loose_start = t
            if loose_t < 0 and t - loose_start >= conv_window:
                loose_t = t
            if t - last_change >= conv_window:
                converged = True
                break
            if sync and loose_t >= 0:
                break

    ev_v = np.empty(eval_T)
    ev_p = np.empty(eval_T)
    ev_y = np.empty(eval_T)
    ev_a = np.empty(eval_T, np.int64)
    visits = np.zeros(n_s, np.int64)
    for k in range(eval_T):
        s = lb * n_pb + pb
        a = G[s]
        vi = np.random.randint(n_v)
        y = x_fixed[vi] + np.random.normal(0.0, sigma_u)
        p = lam_menu[a] * y
        ev_v[k], ev_p[k], ev_y[k], ev_a[k] = v_grid[vi], p, y, a
        visits[s] += 1
        pbn = 0
        for e in edges:
            if p > e:
                pbn += 1
        lb, pb = a // per_lb, pbn
    return converged, t, last_change, loose_t, G, visits, ev_v, ev_p, ev_y, ev_a, switches


def exp2_setup(bench, sigma_u):
    """Everything a market-maker run needs for one sigma_u, read from experiment 0's results."""
    cfg = bench["part_b"]["configs"][config_key(sigma_u, N_X, N_LAM)]
    g = cfg["cases"]["one_insider"]["grid"]
    v = np.array(bench["part_b"]["value_grid"])
    lam_menu = np.array(cfg["lam_menu"])
    menu = np.array(cfg["order_multipliers"])[None, :] * cfg["kyle_slope"] * v[:, None]
    # starting Q: each lambda's discounted payoff if the insider picked orders uniformly at random
    Ex2, Exv = (menu ** 2).mean(), (menu * v[:, None]).mean()
    q0 = -(lam_menu ** 2 * (Ex2 + sigma_u ** 2) - 2 * lam_menu * Exv + (v ** 2).mean()) / (1 - DELTA)
    return {
        "sigma_u": sigma_u, "v": v, "x_fixed": np.array(g["orders"][0]), "lam_menu": lam_menu, "q0": q0,
        "edges": np.array(g["price_bucket_edges"]), "target_idx": g["lam_index"], "target_lam": g["lam"],
        "target_mse": g["mm_squared_error"], "target_mm_profit": g["mm_profit"],
        "cells": N_LAM_BUCKETS * N_PRICE_BUCKETS * N_LAM,
    }


def _rebin(counts, n=200):
    """Downsample a switch-count series to at most n bins (switches per SWITCH_BIN rounds)."""
    counts = np.asarray(counts, float)
    if len(counts) <= n:
        return counts.tolist(), 1
    f = int(np.ceil(len(counts) / n))
    pad = np.pad(counts, (0, f * n - len(counts)))
    return (pad.reshape(n, f).mean(axis=1)).tolist(), f


def exp2_one_run(task):
    st, alpha, K, seed, sync, keep_path = (task[k] for k in ["setup", "alpha", "K", "seed", "sync", "keep_path"])
    beta, t_explore, t_cap = exploration_times(alpha, K, st["cells"])
    start = time.time()
    converged, t_end, last_change, loose_t, G, visits, ev_v, ev_p, ev_y, ev_a, switches = _mm_learns(
        seed, st["v"], st["x_fixed"], st["lam_menu"], st["sigma_u"], st["edges"], alpha, beta, DELTA,
        st["q0"], sync, t_explore, t_cap, CONV_WINDOW, WINDOW, SWITCH_BIN)
    lam_played = st["lam_menu"][ev_a]
    err = float(lam_played.mean() / st["target_lam"] - 1)
    modal = int(np.bincount(ev_a, minlength=len(st["lam_menu"])).argmax())
    visited = visits > 0
    gv = G[visited]
    conv = bool(loose_t >= 0) if sync else bool(converged)
    out = {
        "seed": seed, "sync": bool(sync), "converged": conv, "converged_strict": bool(converged),
        "converged_loose": bool(loose_t >= 0), "rounds": int(t_end), "loose_at": int(loose_t),
        "last_policy_change": int(last_change), "t_explore": t_explore, "t_cap": t_cap,
        "lam_mean": float(lam_played.mean()), "modal_lam": float(st["lam_menu"][modal]),
        "lam_error": err, "within_tol": bool(abs(err) <= PASS_TOL),
        "exact_hit": bool(modal == st["target_idx"]),
        "steps_from_target": int(modal - st["target_idx"]),
        "mm_profit": float((ev_y * (ev_p - ev_v)).mean()),
        "mse": float(((ev_p - ev_v) ** 2).mean()),
        "history_same": float((gv == modal).mean()),
        "history_spread_steps": int(gv.max() - gv.min()),
        "info_linear": float(np.corrcoef(ev_v, ev_p)[0, 1] ** 2),
        "info_binned": float(binned_informativeness(ev_v, ev_p)),
        "switches_total": int(switches[: t_end // SWITCH_BIN + 1].sum()),
        "seconds": round(time.time() - start, 2),
    }
    if keep_path:
        out["switch_path"], out["switch_path_bin_factor"] = _rebin(switches[: t_end // SWITCH_BIN + 1])
    return out


def exp2_summarize(runs):
    conv = [r for r in runs if r["converged"]]
    err = np.array([r["lam_error"] for r in conv])
    out = {"n_seeds": len(runs), "n_converged": len(conv),
           "pass_share": float(np.mean([r["converged"] and r["within_tol"] for r in runs])),
           "median_rounds": float(np.median([r["rounds"] for r in runs]))}
    if len(conv):
        half = 1.96 * err.std(ddof=1) / np.sqrt(len(err)) if len(err) > 1 else float("nan")
        out.update({
            "lam_error_mean": float(err.mean()),
            "lam_error_ci95": [float(err.mean() - half), float(err.mean() + half)],
            "lam_error_range": [float(err.min()), float(err.max())],
            "exact_hit_share": float(np.mean([r["exact_hit"] for r in conv])),
            "steps_from_target": [int(x) for x in np.bincount(
                np.array([r["steps_from_target"] for r in conv]) + 15, minlength=31)],
            "mm_profit_mean": float(np.mean([r["mm_profit"] for r in conv])),
            "mse_mean": float(np.mean([r["mse"] for r in conv])),
            "history_same_mean": float(np.mean([r["history_same"] for r in conv])),
            "history_spread_steps_mean": float(np.mean([r["history_spread_steps"] for r in conv])),
            "info_linear_mean": float(np.mean([r["info_linear"] for r in conv])),
            "switches_total_median": float(np.median([r["switches_total"] for r in conv])),
        })
    return out


def exp2_run_cell(setup, alpha, K, seeds, sync=False, keep_path=False, workers=None):
    tasks = [{"setup": setup, "alpha": alpha, "K": K, "seed": s, "sync": sync, "keep_path": keep_path}
             for s in seeds]
    with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
        return pool.map(exp2_one_run, tasks, chunksize=1)


def _warm_up_mm():
    _mm_learns(0, np.array([0.5, -0.5]), np.array([0.5, -0.5]), np.linspace(0.1, 1.0, 10), 1.0,
               np.array([-0.3, -0.1, 0.1, 0.3]), 0.1, 0.1, 0.95, np.zeros(10), True, 10, 20, 5, 5, 5)
    _mm_learns(0, np.array([0.5, -0.5]), np.array([0.5, -0.5]), np.linspace(0.1, 1.0, 10), 1.0,
               np.array([-0.3, -0.1, 0.1, 0.3]), 0.1, 0.1, 0.95, np.zeros(10), False, 10, 20, 5, 5, 5)


def _cal_line(tag, alpha, K, summ, secs):
    print(f"  {tag} alpha={alpha:<6g} K={K:<3d} pass {summ['pass_share']:5.0%}  "
          f"converged {summ['n_converged']}/{summ['n_seeds']}  "
          f"lambda error {summ.get('lam_error_mean', float('nan')):+.1%}  "
          f"exact {summ.get('exact_hit_share', float('nan')):.0%}  ({secs:.0f} s)", flush=True)


def run_experiment2(stage="all", alphas=None, ks=None, workers=None):
    bench = json.loads(Path(__file__).with_name("experiment0_results.json").read_text())
    path = Path(__file__).with_name("experiment2_results.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["settings"] = {"delta": DELTA, "conv_window": CONV_WINDOW, "explore_end": EXPLORE_END,
                       "cap_mult": CAP_MULT, "pass_tol": PASS_TOL, "pass_share": PASS_SHARE,
                       "bias_max": BIAS_MAX, "selection_rule": "bias-first", "alphas": EXP2_ALPHAS,
                       "ks": EXP2_KS, "sync_alphas": EXP2_SYNC_ALPHAS, "sync_k": EXP2_SYNC_K,
                       "loose_band": LOOSE_BAND, "switch_bin": SWITCH_BIN, "seeds": SEEDS, "window": WINDOW,
                       "grid": {"n_x": N_X, "n_lam": N_LAM, "n_lam_buckets": N_LAM_BUCKETS,
                                "n_price_buckets": N_PRICE_BUCKETS}}
    _warm_up_mm()
    setups = {su: exp2_setup(bench, su) for su in MAIN_SIGMA_U}
    save = lambda: path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))

    if stage in ("all", "calibrate"):
        cal = res.setdefault("calibration", {})
        for alpha in alphas or EXP2_ALPHAS:
            for K in ks or EXP2_KS:
                t0 = time.time()
                runs = exp2_run_cell(setups[1.0], alpha, K, range(SEED2_CALIBRATE, SEED2_CALIBRATE + SEEDS),
                                     workers=workers)
                cal[f"alpha={alpha:g},K={K}"] = {"alpha": alpha, "K": K, "summary": exp2_summarize(runs), "runs": runs}
                _cal_line("async", alpha, K, cal[f"alpha={alpha:g},K={K}"]["summary"], time.time() - t0)
                save()

    if stage in ("all", "sync"):
        scal = res.setdefault("sync_calibration", {})
        for alpha in alphas or EXP2_SYNC_ALPHAS:
            t0 = time.time()
            runs = exp2_run_cell(setups[1.0], alpha, EXP2_SYNC_K, range(SEED2_SYNC, SEED2_SYNC + SEEDS),
                                 sync=True, workers=workers)
            scal[f"alpha={alpha:g},K={EXP2_SYNC_K}"] = {"alpha": alpha, "K": EXP2_SYNC_K,
                                                        "summary": exp2_summarize(runs), "runs": runs}
            _cal_line("sync ", alpha, EXP2_SYNC_K, scal[f"alpha={alpha:g},K={EXP2_SYNC_K}"]["summary"], time.time() - t0)
            save()

    if stage in ("all", "main"):
        cal, scal = res.get("calibration", {}), res.get("sync_calibration", {})
        missing = [f"alpha={a:g},K={K}" for a in EXP2_ALPHAS for K in EXP2_KS if f"alpha={a:g},K={K}" not in cal]
        missing += [f"sync alpha={a:g}" for a in EXP2_SYNC_ALPHAS if f"alpha={a:g},K={EXP2_SYNC_K}" not in scal]
        if missing:
            raise SystemExit(f"Calibration incomplete, missing: {', '.join(missing)}")
        chosen = bias_first(cal, EXP2_ALPHAS, EXP2_KS, "lam_error")
        chosen_sync = bias_first(scal, EXP2_SYNC_ALPHAS, [EXP2_SYNC_K], "lam_error")
        res["chosen"], res["chosen_sync"] = chosen, chosen_sync
        if chosen is None:
            res["checks"] = {"pass": False, "note": "No asynchronous alpha passed: stop (Experiment2.md)."}
            save()
            print("  No asynchronous setting passed calibration. Stop rule: do not run experiment 3.")
            return res
        for ch in [c for c in (chosen, chosen_sync) if c]:
            ch["beta"], ch["t_explore"], ch["t_cap"] = exploration_times(ch["alpha"], ch["K"], setups[1.0]["cells"])
        print(f"  chosen (async): alpha={chosen['alpha']:g}, K={chosen['K']}; "
              f"chosen (sync): {'none passed' if chosen_sync is None else 'alpha=%g' % chosen_sync['alpha']}")
        main = res["main"] = {}
        for i, su in enumerate(MAIN_SIGMA_U):
            first = SEED2_MAIN + 100 * i
            runs = exp2_run_cell(setups[su], chosen["alpha"], chosen["K"], range(first, first + SEEDS),
                                 keep_path=True, workers=workers)
            main[f"sigma_u={su:g}"] = {"sigma_u": su, "sync": False, "target_lam": setups[su]["target_lam"],
                                       "target_idx": setups[su]["target_idx"],
                                       "lam_menu": setups[su]["lam_menu"].tolist(),
                                       "summary": exp2_summarize(runs), "runs": runs}
        if chosen_sync:
            runs = exp2_run_cell(setups[1.0], chosen_sync["alpha"], chosen_sync["K"],
                                 range(SEED2_SYNC_MAIN, SEED2_SYNC_MAIN + SEEDS), sync=True, keep_path=True,
                                 workers=workers)
            main["sync,sigma_u=1"] = {"sigma_u": 1.0, "sync": True, "target_lam": setups[1.0]["target_lam"],
                                      "target_idx": setups[1.0]["target_idx"],
                                      "lam_menu": setups[1.0]["lam_menu"].tolist(),
                                      "summary": exp2_summarize(runs), "runs": runs}
        s1, s2 = main["sigma_u=1"]["summary"], main["sigma_u=2"]["summary"]
        learned = [np.mean([r["lam_mean"] for r in main[k]["runs"] if r["converged"]]) for k in ("sigma_u=1", "sigma_u=2")]
        target_ratio = setups[2.0]["target_lam"] / setups[1.0]["target_lam"]
        res["checks"] = {
            "pass_sigma_u_1": s1["pass_share"] >= PASS_SHARE, "pass_sigma_u_2": s2["pass_share"] >= PASS_SHARE,
            "lam_ratio_learned": float(learned[1] / learned[0]), "lam_ratio_target": float(target_ratio),
            "scaling_ok": bool(abs(learned[1] / learned[0] / target_ratio - 1) <= PASS_TOL),
            "leftover_bias": {"sigma_u=1": s1.get("lam_error_ci95"), "sigma_u=2": s2.get("lam_error_ci95")},
        }
        res["checks"]["pass"] = bool(res["checks"]["pass_sigma_u_1"] and res["checks"]["pass_sigma_u_2"]
                                     and res["checks"]["scaling_ok"])
        for key, cell in main.items():
            sm = cell["summary"]
            print(f"  main {key}: pass {sm['pass_share']:.0%}, converged {sm['n_converged']}/{sm['n_seeds']}, "
                  f"lambda error {sm.get('lam_error_mean', float('nan')):+.1%} (95% CI {fmt_ci(sm.get('lam_error_ci95'))}), "
                  f"exact {sm.get('exact_hit_share', float('nan')):.0%}, median rounds {sm['median_rounds'] / 1e6:.1f}M")
        c = res["checks"]
        print(f"  scaling: learned lambda ratio {c['lam_ratio_learned']:.3f} vs target {c['lam_ratio_target']:.3f}  "
              f"{mark(c['scaling_ok'])}")
        print(f"  EXPERIMENT 2: {mark(c['pass'])}")
        save()
    print(f"Saved {path.name}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all", choices=["all", "calibrate", "sync", "main"])
    ap.add_argument("--alphas", type=float, nargs="+")
    ap.add_argument("--ks", type=int, nargs="+")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    run_experiment2(args.stage, args.alphas, args.ks, args.workers)


if __name__ == "__main__":
    main()
