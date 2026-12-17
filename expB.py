"""
Version B (ExperimentB.md): two market makers compete for the order flow and keep their
profit. The lower lambda fills the whole order at p = lambda_min * y; on a tie each fills half.

Stages
  B1  the insider is fixed at the grid-Kyle orders; the two market makers learn (validation)
  B2  all three learn: update rule (A, S, M) x history (none, price only, full)

Run:
  python expB.py --list                    cells, learning rates and run lengths
  python expB.py --stage B1                validation (must pass before B2)
  python expB.py --stage B2 [--cells ...]  all three learn
  python expB.py --continuation [--cells ...] [--variants ...]   continuation test (default: B2 cells with an
                                           asynchronous agent, all four variants); also refreshes the main cells
Synchronous runs are also evaluated at their modal policy: each state's most frequent greedy action over
the final window (Experiment0.md 2.5), reported under "modal" with the flip rate.
Needs experiment0_results.json. Writes experimentB_results.json; plot with python visB.py.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from common import (CAP_MULT, CONV_WINDOW, DELTA, EXPLORE_END, LOOSE_BAND, N_LAM, N_LAM_BUCKETS,
                    N_PRICE_BUCKETS, N_V, N_X, SEEDS, SIGMA_U, WINDOW, binned_informativeness, config_key,
                    exploration_times, njit)
from exp3 import _bucket_probs, _value_iteration

K_EXPLORE = 3
ALPHA_ASYNC, ALPHA_SYNC = 0.003, 0.001        # experiment 3's values, checked on the profit reward by B1
MIN_CAP = 10_000_000
SEED_B1, SEED_B2 = 20_000, 21_000
IMPULSE_ROUNDS, IMPULSE_REPS = 25, 200
UPDATE_RULES = {"A": (False, False), "S": (True, True), "M": (False, True)}           # (insider, market makers)
HISTORY_LEVELS = {"none": (False, True), "price": (True, False), "full": (True, True)}   # (hist, insider sees lambda)


def cells_B():
    cells, k = [], 0
    for upd in "AS":                                   # B1: insider fixed at the grid-Kyle orders
        for hl in ("none", "full"):
            si, sm = UPDATE_RULES[upd]
            cells.append({"name": f"B1,upd={upd},hist={'none' if hl == 'none' else 'yes'}", "stage": "B1",
                          "update_rule": upd, "history": hl, "hist": hl != "none", "ins_lam": True,
                          "sync_i": False, "sync_m": sm, "insider_learns": False, "seed_base": SEED_B1 + 100 * k})
            k += 1
    k = 0
    for upd in "ASM":                                  # B2: all three learn
        for hl in ("none", "price", "full"):
            si, sm = UPDATE_RULES[upd]
            hist, ins_lam = HISTORY_LEVELS[hl]
            cells.append({"name": f"B2,upd={upd},hist={hl}", "stage": "B2", "update_rule": upd, "history": hl,
                          "hist": hist, "ins_lam": ins_lam, "sync_i": si, "sync_m": sm, "insider_learns": True,
                          "seed_base": SEED_B2 + 100 * k})
            k += 1
    return cells


# ---------------------------------------------------------------------------
# Kernel
# ---------------------------------------------------------------------------
@njit(cache=True)
def _three_learn(seed, v_grid, menu, lam_menu, sigma_u, edges, hist, ins_lam, sync_i, sync_m,
                 learn_i, learn_1, learn_2, a_i, a_m, b_i, b_m, delta, Qi, Q1, Q2, Gi, G1, G2,
                 state0, eps0, t_explore, t_cap, conv_window, eval_T, block):
    """One run with an insider and two competing market makers (ExperimentB.md).

    Market maker k's state: (own last lambda bucket, rival's last lambda bucket, last price bucket);
    insider's state: (v, last winning lambda bucket, last price bucket), the bucket left out when
    ins_lam is False; without history every state collapses to one (insider: v only).
    Q-tables and greedy policies are passed in and updated in place (a frozen agent, learn_* False,
    plays greedily). state0 = (v index, lambda-1 bucket, lambda-2 bucket, price bucket), v index -1
    for a fresh start; eps0 = starting exploration rates (insider, MM 1, MM 2).
    Strict convergence when everyone is asynchronous; loose otherwise (Experiment0.md 2.5).
    After exploration it also counts, for each state, how often each action is greedy when the state
    is visited, since the last loose-band reset (the final window), and how often greedy actions change
    there; the modal policy (most frequent greedy action) is returned for evaluation (Experiment0.md 2.5)."""
    np.random.seed(seed)
    n_v, n_x = menu.shape
    n_lam = lam_menu.shape[0]
    nL = 5 if hist else 1
    nP = edges.shape[0] + 1 if hist else 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1
    n_si, n_sm = n_v * nLi * nP, nL * nL * nP
    lo_i, hi_i, lo_1, hi_1, lo_2, hi_2 = Gi.copy(), Gi.copy(), G1.copy(), G1.copy(), G2.copy(), G2.copy()
    loose_start, loose_t = t_explore, -1
    # modal-policy tally, reset lazily: a cell counts only if its epoch tag matches the current epoch
    cnt_i = np.zeros((n_si, n_x), np.int64)
    tag_i = np.full((n_si, n_x), -1, np.int64)
    cnt_1 = np.zeros((n_sm, n_lam), np.int64)
    tag_1 = np.full((n_sm, n_lam), -1, np.int64)
    cnt_2 = np.zeros((n_sm, n_lam), np.int64)
    tag_2 = np.full((n_sm, n_lam), -1, np.int64)
    epoch, win_start, flips_i, flips_1, flips_2 = 0, t_explore, 0, 0, 0
    n_blocks = t_cap // block + 1
    blk_lam = np.zeros(n_blocks)
    blk_xv = np.zeros(n_blocks)
    blk_vv = np.zeros(n_blocks)
    lb1, lb2, pb = nL // 2, nL // 2, nP // 2
    if state0[0] >= 0:
        vi, lb1, lb2, pb = state0[0], state0[1], state0[2], state0[3]
    else:
        vi = np.random.randint(n_v)
    eps_i, eps_1, eps_2 = eps0[0], eps0[1], eps0[2]
    dec_i, dec_m = np.exp(-b_i), np.exp(-b_m)
    t, lc_i, lc_1, lc_2, converged = 0, 0, 0, 0, False
    any_sync = (sync_i and learn_i) or (sync_m and (learn_1 or learn_2))
    while t < t_cap:
        lbw = min(lb1, lb2) if ins_lam else 0
        si = (vi * nLi + lbw) * nP + pb
        s1 = (lb1 * nL + lb2) * nP + pb
        s2 = (lb2 * nL + lb1) * nP + pb
        ai = np.random.randint(n_x) if np.random.random() < eps_i else Gi[si]
        a1 = np.random.randint(n_lam) if np.random.random() < eps_1 else G1[s1]
        a2 = np.random.randint(n_lam) if np.random.random() < eps_2 else G2[s2]
        v, x = v_grid[vi], menu[vi, ai]
        lmin = lam_menu[min(a1, a2)]
        sh1 = 1.0 if a1 < a2 else (0.5 if a1 == a2 else 0.0)
        u = np.random.normal(0.0, sigma_u)
        y = x + u
        p = lmin * y
        vin = np.random.randint(n_v)
        lb1n = a1 // per_lb if hist else 0
        lb2n = a2 // per_lb if hist else 0
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        lbwn = min(lb1n, lb2n) if ins_lam else 0
        g_i0, g_10, g_20 = Gi[si], G1[s1], G2[s2]
        # ---- insider
        if learn_i:
            g = Gi[si]
            if sync_i:
                for j in range(n_x):
                    xj = menu[vi, j]
                    pj = lmin * (xj + u)
                    pbj = 0
                    if hist:
                        for e in edges:
                            if pj > e:
                                pbj += 1
                    sn = (vin * nLi + lbwn) * nP + pbj
                    Qi[si, j] += a_i * (xj * (v - pj) + delta * Qi[sn, Gi[sn]] - Qi[si, j])
                best = np.argmax(Qi[si])
                if best != g:
                    Gi[si] = best
                    lc_i = t
            else:
                sn = (vin * nLi + lbwn) * nP + pbn
                old = Qi[si, ai]
                Qi[si, ai] = old + a_i * (x * (v - p) + delta * Qi[sn, Gi[sn]] - old)
                if ai == g:
                    if Qi[si, ai] < old:
                        best = np.argmax(Qi[si])
                        if best != g:
                            Gi[si] = best
                            lc_i = t
                elif Qi[si, ai] > Qi[si, g]:
                    Gi[si] = ai
                    lc_i = t
        # ---- market makers (k = 1, 2), each against the rival's actual lambda
        for k in range(2):
            if (k == 0 and not learn_1) or (k == 1 and not learn_2):
                continue
            Q = Q1 if k == 0 else Q2
            G = G1 if k == 0 else G2
            s = s1 if k == 0 else s2
            a = a1 if k == 0 else a2
            ar = a2 if k == 0 else a1
            lbrn = lb2n if k == 0 else lb1n
            sh = sh1 if k == 0 else 1.0 - sh1
            g = G[s]
            changed = False
            if sync_m:
                for j in range(n_lam):
                    shj = 1.0 if j < ar else (0.5 if j == ar else 0.0)
                    pj = lam_menu[min(j, ar)] * y
                    pbj = 0
                    if hist:
                        for e in edges:
                            if pj > e:
                                pbj += 1
                    sn = (((j // per_lb) if hist else 0) * nL + lbrn) * nP + pbj
                    Q[s, j] += a_m * (shj * y * (pj - v) + delta * Q[sn, G[sn]] - Q[s, j])
                best = np.argmax(Q[s])
                if best != g:
                    G[s] = best
                    changed = True
            else:
                sn = ((lb1n if k == 0 else lb2n) * nL + lbrn) * nP + pbn
                old = Q[s, a]
                Q[s, a] = old + a_m * (sh * y * (p - v) + delta * Q[sn, G[sn]] - old)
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
                if k == 0:
                    lc_1 = t
                else:
                    lc_2 = t
        if t >= t_explore:                     # tally the final window (lazy reset by epoch)
            if Gi[si] != g_i0:
                flips_i += 1
            if G1[s1] != g_10:
                flips_1 += 1
            if G2[s2] != g_20:
                flips_2 += 1
            q = Gi[si]
            if tag_i[si, q] != epoch:
                tag_i[si, q] = epoch
                cnt_i[si, q] = 0
            cnt_i[si, q] += 1
            q = G1[s1]
            if tag_1[s1, q] != epoch:
                tag_1[s1, q] = epoch
                cnt_1[s1, q] = 0
            cnt_1[s1, q] += 1
            q = G2[s2]
            if tag_2[s2, q] != epoch:
                tag_2[s2, q] = epoch
                cnt_2[s2, q] = 0
            cnt_2[s2, q] += 1
        kb = t // block
        blk_lam[kb] += lmin
        blk_xv[kb] += x * v
        blk_vv[kb] += v * v
        t += 1
        if learn_i:
            eps_i *= dec_i
        if learn_1:
            eps_1 *= dec_m
        if learn_2:
            eps_2 *= dec_m
        if t == t_explore:
            for q in range(n_si):
                lo_i[q] = Gi[q]
                hi_i[q] = Gi[q]
            for q in range(n_sm):
                lo_1[q] = G1[q]
                hi_1[q] = G1[q]
                lo_2[q] = G2[q]
                hi_2[q] = G2[q]
            loose_start = t
        elif t > t_explore:
            if any_sync:
                lo_i[si] = min(lo_i[si], Gi[si])
                hi_i[si] = max(hi_i[si], Gi[si])
                lo_1[s1] = min(lo_1[s1], G1[s1])
                hi_1[s1] = max(hi_1[s1], G1[s1])
                lo_2[s2] = min(lo_2[s2], G2[s2])
                hi_2[s2] = max(hi_2[s2], G2[s2])
                if (hi_i[si] - lo_i[si] > LOOSE_BAND or hi_1[s1] - lo_1[s1] > LOOSE_BAND
                        or hi_2[s2] - lo_2[s2] > LOOSE_BAND):
                    for q in range(n_si):
                        lo_i[q] = Gi[q]
                        hi_i[q] = Gi[q]
                    for q in range(n_sm):
                        lo_1[q] = G1[q]
                        hi_1[q] = G1[q]
                        lo_2[q] = G2[q]
                        hi_2[q] = G2[q]
                    loose_start = t
                    epoch += 1                  # the final window restarts with the band
                    win_start, flips_i, flips_1, flips_2 = t, 0, 0, 0
                if t - loose_start >= conv_window:
                    loose_t = t
                    break
            elif t - lc_i >= conv_window and t - lc_1 >= conv_window and t - lc_2 >= conv_window:
                converged = True
                break
        vi, lb1, lb2, pb = vin, lb1n, lb2n, pbn

    # modal policy over the final window (states not visited there keep their greedy action)
    Mi, M1, M2 = Gi.copy(), G1.copy(), G2.copy()
    for s in range(n_si):
        best, bc = -1, 0
        for a in range(n_x):
            if tag_i[s, a] == epoch and cnt_i[s, a] > bc:
                best, bc = a, cnt_i[s, a]
        if best >= 0:
            Mi[s] = best
    for s in range(n_sm):
        best, bc = -1, 0
        for a in range(n_lam):
            if tag_1[s, a] == epoch and cnt_1[s, a] > bc:
                best, bc = a, cnt_1[s, a]
        if best >= 0:
            M1[s] = best
        best, bc = -1, 0
        for a in range(n_lam):
            if tag_2[s, a] == epoch and cnt_2[s, a] > bc:
                best, bc = a, cnt_2[s, a]
        if best >= 0:
            M2[s] = best
    modal_info = np.array([t - win_start, flips_i, flips_1, flips_2], np.int64)
    ev_v = np.empty(eval_T)
    ev_x = np.empty(eval_T)
    ev_p = np.empty(eval_T)
    ev_a1 = np.empty(eval_T, np.int64)
    ev_a2 = np.empty(eval_T, np.int64)
    vis_i = np.zeros(n_v * nL * nL * nP, np.int64)       # insider visits on the joint state (v, l1, l2, p)
    vis_m = np.zeros(n_sm, np.int64)                    # joint state (l1, l2, p) = market maker 1's state
    end_state = np.array([vi, lb1, lb2, pb], np.int64)
    for kk in range(eval_T):
        lbw = min(lb1, lb2) if ins_lam else 0
        x = menu[vi, Gi[(vi * nLi + lbw) * nP + pb]]
        a1 = G1[(lb1 * nL + lb2) * nP + pb]
        a2 = G2[(lb2 * nL + lb1) * nP + pb]
        p = lam_menu[min(a1, a2)] * (x + np.random.normal(0.0, sigma_u))
        ev_v[kk], ev_x[kk], ev_p[kk], ev_a1[kk], ev_a2[kk] = v_grid[vi], x, p, a1, a2
        vis_i[((vi * nL + lb1) * nL + lb2) * nP + pb] += 1
        vis_m[(lb1 * nL + lb2) * nP + pb] += 1
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        vi, lb1, lb2, pb = np.random.randint(n_v), (a1 // per_lb if hist else 0), (a2 // per_lb if hist else 0), pbn
    return (converged, loose_t, t, lc_i, lc_1, lc_2, ev_v, ev_x, ev_p, ev_a1, ev_a2, vis_i, vis_m,
            blk_lam, blk_xv, blk_vv, end_state, Mi, M1, M2, modal_info)


@njit(cache=True)
def _eval_three(seed, v_grid, menu, lam_menu, sigma_u, edges, hist, ins_lam, Gi, G1, G2, state0, eval_T):
    """Greedy evaluation window for given policies (same loop as the end of _three_learn)."""
    np.random.seed(seed)
    n_v = menu.shape[0]
    n_lam = lam_menu.shape[0]
    nL = 5 if hist else 1
    nP = edges.shape[0] + 1 if hist else 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1
    vi, lb1, lb2, pb = state0[0], state0[1], state0[2], state0[3]
    ev_v = np.empty(eval_T)
    ev_x = np.empty(eval_T)
    ev_p = np.empty(eval_T)
    ev_a1 = np.empty(eval_T, np.int64)
    ev_a2 = np.empty(eval_T, np.int64)
    vis_i = np.zeros(n_v * nL * nL * nP, np.int64)
    vis_m = np.zeros(nL * nL * nP, np.int64)
    for kk in range(eval_T):
        lbw = min(lb1, lb2) if ins_lam else 0
        x = menu[vi, Gi[(vi * nLi + lbw) * nP + pb]]
        a1 = G1[(lb1 * nL + lb2) * nP + pb]
        a2 = G2[(lb2 * nL + lb1) * nP + pb]
        p = lam_menu[min(a1, a2)] * (x + np.random.normal(0.0, sigma_u))
        ev_v[kk], ev_x[kk], ev_p[kk], ev_a1[kk], ev_a2[kk] = v_grid[vi], x, p, a1, a2
        vis_i[((vi * nL + lb1) * nL + lb2) * nP + pb] += 1
        vis_m[(lb1 * nL + lb2) * nP + pb] += 1
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        vi, lb1, lb2, pb = np.random.randint(n_v), (a1 // per_lb if hist else 0), (a2 // per_lb if hist else 0), pbn
    return ev_v, ev_x, ev_p, ev_a1, ev_a2, vis_i, vis_m


@njit(cache=True)
def _impulse(seed, v_grid, menu, lam_menu, sigma_u, edges, ins_lam, Gi, G1, G2, start, n_rounds, n_reps):
    """Calvano-style impulse response with history: from the start state (l1, l2, p), market maker 1
    undercuts once (one menu step below the winning lambda), then everyone follows their greedy
    policies. Returns per-round means of lambda 1, lambda 2, sum x*v, sum v*v and both profits."""
    np.random.seed(seed)
    n_v = menu.shape[0]
    n_lam = lam_menu.shape[0]
    nL, nP = 5, edges.shape[0] + 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1
    out = np.zeros((n_rounds + 1, 6))
    for r in range(n_reps):
        lb1, lb2, pb = start[0], start[1], start[2]
        for t in range(n_rounds + 1):
            vi = np.random.randint(n_v)
            lbw = min(lb1, lb2) if ins_lam else 0
            x = menu[vi, Gi[(vi * nLi + lbw) * nP + pb]]
            a1 = G1[(lb1 * nL + lb2) * nP + pb]
            a2 = G2[(lb2 * nL + lb1) * nP + pb]
            if t == 0:
                a1 = max(min(a1, a2) - 1, 0)
            lmin = lam_menu[min(a1, a2)]
            sh1 = 1.0 if a1 < a2 else (0.5 if a1 == a2 else 0.0)
            v = v_grid[vi]
            prof = lmin * (x * x + sigma_u * sigma_u) - x * v              # expected over u
            p = lmin * (x + np.random.normal(0.0, sigma_u))
            out[t, 0] += lam_menu[a1]
            out[t, 1] += lam_menu[a2]
            out[t, 2] += x * v
            out[t, 3] += v * v
            out[t, 4] += sh1 * prof
            out[t, 5] += (1.0 - sh1) * prof
            pbn = 0
            for e in edges:
                if p > e:
                    pbn += 1
            lb1, lb2, pb = a1 // per_lb, a2 // per_lb, pbn
    return out / n_reps


# ---------------------------------------------------------------------------
# Setup and benchmarks
# ---------------------------------------------------------------------------
def load_inputs():
    here = Path(__file__)
    return json.loads(here.with_name("experiment0_results.json").read_text())


def benchmarks(bench, insider_responds):
    """Pure Nash equilibria of the market makers' one-round pricing game on the grid, and the
    joint-profit curve, with the insider fixed at the grid-Kyle orders or best-responding."""
    cfg = bench["part_b"]["configs"][config_key(SIGMA_U, N_X, N_LAM)]
    v = np.array(bench["part_b"]["value_grid"])
    lam = np.array(cfg["lam_menu"])
    menu = np.array(cfg["order_multipliers"])[None, :] * cfg["kyle_slope"] * v[:, None]
    g = cfg["cases"]["one_insider"]["grid"]
    xk = menu[np.arange(N_V), g["order_index"][0]]
    def orders(l):
        return menu[np.arange(N_V), (menu * (v[:, None] - l * menu)).argmax(1)] if insider_responds else xk
    prof = np.array([l * ((orders(l) ** 2).mean() + SIGMA_U ** 2) - (orders(l) * v).mean() for l in lam])
    n = len(lam)
    P = np.zeros((n, n, 2))
    for i in range(n):
        for j in range(n):
            pi = prof[min(i, j)]
            P[i, j] = (pi, 0.0) if i < j else ((0.0, pi) if i > j else (pi / 2, pi / 2))
    eqs = [(i, j) for i in range(n) for j in range(n)
           if P[i, j, 0] >= P[:, j, 0].max() - 1e-12 and P[i, j, 1] >= P[i, :, 1].max() - 1e-12]
    comp = sorted({i for i, j in eqs if i == j})
    return {"equilibria": [[int(i), int(j)] for i, j in eqs], "competitive_idx": comp,
            "competitive_lam": [float(lam[i]) for i in comp],
            "pi_comp": float(prof[comp[0]] / 2), "pi_top": float(prof[-1] / 2),
            "profit_common_lambda_per_mm": (prof / 2).tolist(), "grid_kyle_lam": g["lam"],
            "grid_kyle_idx": g["lam_index"], "insider_target_profit": g["insider_profit_total"],
            "insider_target_slope": g["slope_per_insider"][0]}


def setup(bench, cell):
    cfg = bench["part_b"]["configs"][config_key(SIGMA_U, N_X, N_LAM)]
    g = cfg["cases"]["one_insider"]["grid"]
    v = np.array(bench["part_b"]["value_grid"])
    lam = np.array(cfg["lam_menu"])
    menu = np.array(cfg["order_multipliers"])[None, :] * cfg["kyle_slope"] * v[:, None]
    hist, ins_lam = cell["hist"], cell["ins_lam"]
    delta = DELTA if hist else 0.0
    nL, nP = (N_LAM_BUCKETS, N_PRICE_BUCKETS) if hist else (1, 1)
    nLi = nL if ins_lam else 1
    a_i = ALPHA_SYNC if cell["sync_i"] else ALPHA_ASYNC
    a_m = ALPHA_SYNC if cell["sync_m"] else ALPHA_ASYNC
    b_i = exploration_times(a_i, K_EXPLORE, N_V * nLi * nP * N_X)[0]
    b_m = exploration_times(a_m, K_EXPLORE, nL * nL * nP * N_LAM)[0]
    rates = [b_m] + ([b_i] if cell["insider_learns"] else [])
    t_explore = int(np.ceil(np.log(1 / EXPLORE_END) / min(rates)))
    # starting Q-values: payoff if the other agents chose uniformly at random (Calvano et al.)
    lmin = np.minimum(lam[:, None], lam[None, :])                       # (own, rival)
    share = np.where(np.arange(N_LAM)[:, None] < np.arange(N_LAM)[None, :], 1.0,
                     np.where(np.arange(N_LAM)[:, None] == np.arange(N_LAM)[None, :], 0.5, 0.0))
    q0_m = (share * (lmin * ((menu ** 2).mean() + SIGMA_U ** 2) - (menu * v[:, None]).mean())).mean(1) / (1 - delta)
    elmin = lmin.mean()
    q0_i = menu * (v[:, None] - elmin * menu) / (1 - delta)
    target_idx = np.array(g["order_index"][0])
    return {"cell": cell, "v": v, "menu": menu, "lam_menu": lam, "edges": np.array(g["price_bucket_edges"]),
            "delta": delta, "nL": nL, "nP": nP, "nLi": nLi, "a_i": a_i, "a_m": a_m, "b_i": b_i, "b_m": b_m,
            "t_explore": t_explore, "t_cap": max(CAP_MULT * t_explore, MIN_CAP), "q0_i": q0_i, "q0_m": q0_m,
            "target_idx": target_idx, "bench": benchmarks(bench, cell["insider_learns"])}


def fresh_tables(st):
    nL, nP, nLi = st["nL"], st["nP"], st["nLi"]
    n_si, n_sm = N_V * nLi * nP, nL * nL * nP
    if st["cell"]["insider_learns"]:
        Qi = np.repeat(st["q0_i"], nLi * nP, axis=0).copy()
        Gi = Qi.argmax(1).astype(np.int64)
    else:                                   # fixed at the grid-Kyle orders in every state
        Qi = np.zeros((n_si, N_X))
        Gi = np.repeat(st["target_idx"], nLi * nP).astype(np.int64)
    Q1 = np.tile(st["q0_m"], (n_sm, 1))
    Q2 = Q1.copy()
    G1 = Q1.argmax(1).astype(np.int64)
    G2 = G1.copy()
    return Qi, Q1, Q2, Gi, G1, G2


def _learn(st, seed, tables, state0, eps0, learn, t_explore, t_cap):
    c = st["cell"]
    Qi, Q1, Q2, Gi, G1, G2 = tables
    return _three_learn(seed, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["hist"], c["ins_lam"],
                        c["sync_i"], c["sync_m"], learn[0], learn[1], learn[2], st["a_i"], st["a_m"], st["b_i"],
                        st["b_m"], st["delta"], Qi, Q1, Q2, Gi, G1, G2, state0, eps0, t_explore, t_cap,
                        CONV_WINDOW, WINDOW, 100_000)


# ---------------------------------------------------------------------------
# Exact NashConv for three agents
# ---------------------------------------------------------------------------
def nashconv(st, Gi, G1, G2, vis_i, vis_m):
    v, menu, lam, edges, delta = st["v"], st["menu"], st["lam_menu"], st["edges"], st["delta"]
    hist, ins_lam = st["cell"]["hist"], st["cell"]["ins_lam"]
    nL, nP, nLi = st["nL"], st["nP"], st["nLi"]
    per_lb = N_LAM // N_LAM_BUCKETS
    L1, L2, P_ = np.meshgrid(np.arange(nL), np.arange(nL), np.arange(nP), indexing="ij")
    a1 = G1[(L1 * nL + L2) * nP + P_]                           # (l1, l2, p): market maker 1's lambda
    a2 = G2[(L2 * nL + L1) * nP + P_]
    lbw = np.minimum(L1, L2) if ins_lam else np.zeros_like(L1)
    VI = np.arange(N_V)[:, None, None, None]
    xi = menu[VI, Gi[(VI * nLi + lbw[None]) * nP + P_[None]]]   # insider's order (v, l1, l2, p)
    scale = 1 - delta if delta > 0 else 1.0
    bk = (np.arange(N_LAM) // per_lb) if hist else np.zeros(N_LAM, int)
    out = {}
    # ---- market makers: own perspective (own bucket, rival bucket, price bucket)
    for k, (a_own, a_riv, G) in enumerate(((a1, a2, G1), (a2, a1, G2)), start=1):
        if k == 2:                       # market maker 2's own perspective: swap the bucket axes
            a_own, a_riv = a_own.transpose(1, 0, 2), a_riv.transpose(1, 0, 2)
            x_s = xi.transpose(0, 2, 1, 3)
        else:
            x_s = xi
        j = np.arange(N_LAM)[None, None, None, :]
        lmin = lam[np.minimum(j, a_riv[..., None])]                               # (o, r, p, j)
        share = np.where(j < a_riv[..., None], 1.0, np.where(j == a_riv[..., None], 0.5, 0.0))
        X = x_s[..., None]                                                        # (v, o, r, p, 1)
        R = share * (lmin * ((x_s ** 2).mean(0)[..., None] + SIGMA_U ** 2) - (x_s * v[:, None, None, None]).mean(0)[..., None])
        if hist:
            Pb = _bucket_probs(X, lmin[None], SIGMA_U, edges).mean(0)            # (o, r, p, j, b)
            rb = bk[a_riv]                                                        # rival's next bucket (o, r, p)
            def cont(V, Pb=Pb, rb=rb):
                W = V[bk][:, rb]                                                  # (j, o, r, p, b)
                return (Pb * np.moveaxis(W, 0, 3)).sum(-1)
        else:
            def cont(V):
                return np.zeros_like(R)
        Vbr = _value_iteration(R, cont, delta)
        Vl = _value_iteration(R, cont, delta, policy=a_own)
        gain = scale * (Vbr - Vl)
        mu = vis_m.reshape(nL, nL, nP).astype(float)
        mu = mu if k == 1 else mu.transpose(1, 0, 2)
        mu /= mu.sum()
        unv = gain[mu == 0]
        out[f"eps_mm{k}"] = float((mu * gain).sum())
        out[f"eps_mm{k}_all_max"] = float(gain.max())
        out[f"eps_mm{k}_unvisited_max"] = float(unv.max()) if unv.size else 0.0
        out[f"model_profit_mm{k}"] = float((mu * np.take_along_axis(R, a_own[..., None], -1)[..., 0]).sum())
    # ---- insider on the joint state (v, l1, l2, p): an upper bound, it sees less than this
    lmin_s = lam[np.minimum(a1, a2)]                                               # (l1, l2, p)
    Xo = menu[:, None, None, None, :]                                              # (v, 1, 1, 1, x)
    R_i = Xo * (v[:, None, None, None, None] - lmin_s[None, ..., None] * Xo)
    if hist:
        Pb_i = _bucket_probs(Xo, lmin_s[None, ..., None], SIGMA_U, edges)          # (v, l1, l2, p, x, b)
        n1, n2 = bk[a1], bk[a2]
        def cont_i(V):
            W = V.mean(0)[n1, n2]                                                  # (l1, l2, p, b)
            return (Pb_i * W[None, :, :, :, None, :]).sum(-1)
    else:
        def cont_i(V):
            return np.zeros_like(R_i)
    pol_i = Gi[(VI * nLi + lbw[None]) * nP + P_[None]]
    Vbr_i = _value_iteration(R_i, cont_i, delta)
    Vl_i = _value_iteration(R_i, cont_i, delta, policy=pol_i)
    gain_i = scale * (Vbr_i - Vl_i)
    mu_i = vis_i.reshape(N_V, nL, nL, nP) / vis_i.sum()
    unv = gain_i[mu_i == 0]
    out["eps_insider"] = float((mu_i * gain_i).sum())
    out["eps_insider_all_max"] = float(gain_i.max())
    out["eps_insider_unvisited_max"] = float(unv.max()) if unv.size else 0.0
    out["nashconv"] = out["eps_insider"] + out["eps_mm1"] + out["eps_mm2"]
    return out


# ---------------------------------------------------------------------------
# Measures, one run, continuation, impulse response
# ---------------------------------------------------------------------------
def outcome(st, Gi, G1, G2, r):
    ev_v, ev_x, ev_p, ev_a1, ev_a2, vis_i, vis_m = r[6], r[7], r[8], r[9], r[10], r[11], r[12]
    b, lam, menu, v_grid = st["bench"], st["lam_menu"], st["menu"], st["v"]
    amin = np.minimum(ev_a1, ev_a2)
    lmin = lam[amin]
    sh1 = np.where(ev_a1 < ev_a2, 1.0, np.where(ev_a1 == ev_a2, 0.5, 0.0))
    prof = lmin * (ev_x ** 2 + SIGMA_U ** 2) - ev_x * ev_v                      # expected over u
    pi1, pi2 = float((sh1 * prof).mean()), float(((1 - sh1) * prof).mean())
    pi_mm = (pi1 + pi2) / 2
    modal = int(np.bincount(amin, minlength=N_LAM).argmax())
    slope = float((ev_x * ev_v).sum() / (ev_v ** 2).sum())
    ins_profit = float((ev_x * (ev_v - lmin * ev_x)).mean())
    # insider's own best order in each of its states (rebuilt from the previous round)
    hist, ins_lam = st["cell"]["hist"], st["cell"]["ins_lam"]
    vidx = np.abs(ev_v[:, None] - v_grid[None, :]).argmin(1)
    if hist:
        pb_prev = (ev_p[:-1, None] > st["edges"][None, :]).sum(1)
        lbw_prev = (amin[:-1] // (N_LAM // N_LAM_BUCKETS)) if ins_lam else 0 * pb_prev
        key = (vidx[1:] * N_LAM_BUCKETS + lbw_prev) * N_PRICE_BUCKETS + pb_prev
        vk = key // (N_LAM_BUCKETS * N_PRICE_BUCKETS)
    else:
        key = vk = vidx[1:]
    n_key = N_V * N_LAM_BUCKETS * N_PRICE_BUCKETS
    cnt = np.bincount(key, minlength=n_key)
    lam_bar = np.bincount(key, weights=lmin[1:], minlength=n_key) / np.maximum(cnt, 1)
    xm = menu[vk]
    v1, x1 = ev_v[1:], ev_x[1:]
    x_br = xm[np.arange(len(key)), (xm * (v1[:, None] - lam_bar[key][:, None] * xm)).argmax(1)]
    nc = nashconv(st, Gi, G1, G2, vis_i, vis_m)
    if not st["cell"]["insider_learns"]:       # B1: the insider is fixed by design, not a player
        nc["nashconv"] = nc["eps_mm1"] + nc["eps_mm2"]
    return {
        "lam_min_mean": float(lmin.mean()), "lam_error": float(lmin.mean() / b["grid_kyle_lam"] - 1),
        "lam1_mean": float(lam[ev_a1].mean()), "lam2_mean": float(lam[ev_a2].mean()),
        "modal_win_idx": modal, "modal_win_steps": modal - b["grid_kyle_idx"],
        "in_competitive_range": bool(modal in b["competitive_idx"]),
        "above_competitive": bool(modal > max(b["competitive_idx"])),
        "below_competitive": bool(modal < min(b["competitive_idx"])),
        "tie_share": float((ev_a1 == ev_a2).mean()), "win_share_mm1": float(sh1.mean()),
        "profit_mm1": pi1, "profit_mm2": pi2, "profit_mm_mean": pi_mm,
        "delta_mm": float((pi_mm - b["pi_comp"]) / (b["pi_top"] - b["pi_comp"])),
        "slope": slope, "slope_error": slope / b["insider_target_slope"] - 1,
        "rent": ins_profit / b["insider_target_profit"] - 1,
        "insider_gap_to_best_pct": float((x1 * v1).sum() / (x_br * v1).sum() - 1),
        "info_linear": float(np.corrcoef(ev_v, ev_p)[0, 1] ** 2),
        "info_binned": float(binned_informativeness(ev_v, ev_p)),
        **nc,
        "model_check_mm": nc["model_profit_mm1"] - pi1,
    }


def one_run(task):
    st, seed = task["setup"], task["seed"]
    c = st["cell"]
    start = time.time()
    tables = fresh_tables(st)
    eps0 = np.array([1.0 if c["insider_learns"] else 0.0, 1.0, 1.0])
    r = _learn(st, seed, tables, np.array([-1, 0, 0, 0], np.int64), eps0,
               (c["insider_learns"], True, True), st["t_explore"], st["t_cap"])
    any_sync = (c["sync_i"] and c["insider_learns"]) or c["sync_m"]
    conv = bool(r[1] >= 0) if any_sync else bool(r[0])
    Qi, Q1, Q2, Gi, G1, G2 = tables
    out = {"seed": seed, "converged": conv, "rounds": int(r[2]), **outcome(st, Gi, G1, G2, r),
           "policy_insider": Gi.tolist(), "policy_mm1": G1.tolist(), "policy_mm2": G2.tolist()}
    Mi, M1, M2, info = r[17], r[18], r[19], r[20]
    if any_sync:     # evaluate the modal policy (Experiment0.md 2.5); asynchronous runs end on a policy
                     # unchanged for the whole convergence window, so for them it is the final one
        win = max(int(info[0]), 1)
        out["modal_window_rounds"] = int(info[0])
        out["flips_per_100k"] = {k: float(f / win * 100_000) for k, f in zip(("insider", "mm1", "mm2"), info[1:])}
        out["modal_differs"] = {k: int((a != b).sum()) for k, a, b in
                                (("insider", Mi, Gi), ("mm1", M1, G1), ("mm2", M2, G2))}
        ev = _eval_three(seed + 555, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["hist"],
                         c["ins_lam"], Mi, M1, M2, r[16].copy(), WINDOW)
        out["modal"] = outcome(st, Mi, M1, M2, (None,) * 6 + ev)
        out["policy_modal_mm1"], out["policy_modal_mm2"] = M1.tolist(), M2.tolist()
        if c["hist"]:
            start_m = np.array(np.unravel_index(int(ev[6].argmax()), (st["nL"], st["nL"], st["nP"])), np.int64)
            irm = _impulse(seed + 7, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["ins_lam"],
                           Mi, M1, M2, start_m, IMPULSE_ROUNDS, IMPULSE_REPS)
            out["modal"]["impulse"] = {"lam1": irm[:, 0].tolist(), "lam2": irm[:, 1].tolist(),
                                       "slope": (irm[:, 2] / irm[:, 3]).tolist(), "profit1": irm[:, 4].tolist(),
                                       "profit2": irm[:, 5].tolist()}
    if c["hist"]:
        start_state = np.array(np.unravel_index(int(r[12].argmax()), (st["nL"], st["nL"], st["nP"])), np.int64)
        ir = _impulse(seed + 7, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["ins_lam"],
                      Gi, G1, G2, start_state, IMPULSE_ROUNDS, IMPULSE_REPS)
        out["impulse"] = {"lam1": ir[:, 0].tolist(), "lam2": ir[:, 1].tolist(),
                          "slope": (ir[:, 2] / ir[:, 3]).tolist(), "profit1": ir[:, 4].tolist(),
                          "profit2": ir[:, 5].tolist()}
    if task.get("tables_out"):
        out["_tables"] = (tables, r[16], r[2])
    out["seconds"] = round(time.time() - start, 1)
    return out


CONT_VARIANTS = [
    # name, (insider, MM 1, MM 2) learn, (insider, MM 1, MM 2) explore again
    ("control_no_reexplore", (True, True, True), (False, False, False)),
    ("mms_reexplore", (False, True, True), (False, True, True)),
    ("insider_reexplores", (True, False, False), (True, False, False)),
    ("mm1_alone_reexplores", (False, True, False), (False, True, False)),
]


def continuation_one(task):
    st = task["setup"]
    c = st["cell"]
    base = one_run({**task, "tables_out": True})
    tables, end_state, t_end = base.pop("_tables")
    out = {"seed": task["seed"], "converged": base["converged"], "base_run": base,
           "before": {k: base[k] for k in base if not k.startswith("policy") and k != "impulse"}}
    eps_end = [float(np.exp(-st["b_i"] * t_end)) if c["insider_learns"] else 0.0,
               float(np.exp(-st["b_m"] * t_end)), float(np.exp(-st["b_m"] * t_end))]
    for k, (name, learn, re) in enumerate(CONT_VARIANTS):
        if task.get("variants") and name not in task["variants"]:
            continue
        learn = (learn[0] and c["insider_learns"], learn[1], learn[2])
        rates = [b for b, rr in zip((st["b_i"], st["b_m"], st["b_m"]), re) if rr]
        t_min = int(np.ceil(np.log(1 / EXPLORE_END) / (min(rates) if rates else st["b_m"])))
        eps0 = np.array([1.0 if re[i] else (eps_end[i] if learn[i] else 0.0) for i in range(3)])
        tb = tuple(a.copy() for a in tables)
        r = _learn(st, task["seed"] * 10 + k + 1, tb, end_state.copy(), eps0, learn, t_min,
                   max(st["t_cap"], CAP_MULT * t_min))
        any_sync = (c["sync_i"] and learn[0]) or (c["sync_m"] and (learn[1] or learn[2]))
        ok = bool(r[1] >= 0) if any_sync else bool(r[0])
        out[name] = {"converged": ok, "rounds": int(r[2]), **outcome(st, tb[3], tb[4], tb[5], r)}
        if any_sync:                      # also at the modal policy of the continuation's final window
            ev = _eval_three(task["seed"] * 10 + k + 555, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"],
                             c["hist"], c["ins_lam"], r[17], r[18], r[19], r[16].copy(), WINDOW)
            out[name]["modal"] = outcome(st, r[17], r[18], r[19], (None,) * 6 + ev)
    return out


SUMMARY_KEYS = ["lam_error", "lam1_mean", "lam2_mean", "modal_win_steps", "in_competitive_range",
                "above_competitive", "below_competitive", "tie_share", "profit_mm_mean", "delta_mm", "slope_error",
                "rent", "insider_gap_to_best_pct", "info_linear", "eps_insider", "eps_mm1", "eps_mm2",
                "nashconv", "eps_insider_all_max", "eps_mm1_all_max", "eps_mm2_all_max",
                "eps_insider_unvisited_max", "eps_mm1_unvisited_max", "eps_mm2_unvisited_max", "model_check_mm"]


def summarize(runs):
    conv = [r for r in runs if r["converged"]]
    out = {"n_seeds": len(runs), "n_converged": len(conv), "median_rounds": float(np.median([r["rounds"] for r in runs]))}
    def stat(rows, key):
        a = np.array([float(r[key]) for r in rows if key in r])
        if not len(a):
            return None
        h = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
        return {"mean": float(a.mean()), "ci95": [float(a.mean() - h), float(a.mean() + h)]}
    for k in SUMMARY_KEYS:
        out[k] = stat(conv, k)
    out["all_seeds"] = {k: stat(runs, k) for k in ["lam_error", "delta_mm", "rent", "in_competitive_range"]}
    imp = [r["impulse"] for r in conv if "impulse" in r]
    if imp:
        out["impulse"] = {k: np.mean([i[k] for i in imp], axis=0).tolist() for k in imp[0]}
    mod = [r["modal"] for r in conv if "modal" in r]
    if mod:
        out["modal"] = {k: stat(mod, k) for k in SUMMARY_KEYS}
        mimp = [m["impulse"] for m in mod if "impulse" in m]
        if mimp:
            out["modal"]["impulse"] = {k: np.mean([i[k] for i in mimp], axis=0).tolist() for k in mimp[0]}
    fl = [r["flips_per_100k"] for r in runs if "flips_per_100k" in r]
    if fl:
        out["flips_per_100k"] = {k: float(np.median([f[k] for f in fl])) for k in fl[0]}
        out["modal_window_rounds_median"] = float(np.median([r["modal_window_rounds"] for r in runs]))
    return out


def _warm_up():
    bench = load_inputs()
    for cell in cells_B()[:1] + [c for c in cells_B() if c["name"] in ("B2,upd=S,hist=full", "B2,upd=M,hist=price")]:
        st = setup(bench, cell)
        tables = fresh_tables(st)
        _learn(st, 0, tables, np.array([-1, 0, 0, 0], np.int64), np.array([1.0, 1.0, 1.0]), (True, True, True), 10, 20)
    st = setup(bench, cells_B()[1])
    t = fresh_tables(st)
    _impulse(0, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], True, t[3], t[4], t[5],
             np.zeros(3, np.int64), 2, 2)


def run(stage=None, names=None, continuation=False, workers=None, list_only=False, variants=None):
    here = Path(__file__)
    bench = load_inputs()
    cells = cells_B()
    chosen = [c for c in cells if (names and c["name"] in names) or (not names and (stage is None or c["stage"] == stage))]
    if names and len(chosen) != len(set(names)):
        raise SystemExit(f"Unknown cells; use --list. Known: {', '.join(c['name'] for c in cells)}")
    if list_only:
        for c in cells:
            st = setup(bench, c)
            print(f"  {c['name']:24s} insider alpha {st['a_i']:<6g} MM alpha {st['a_m']:<6g} "
                  f"exploration {st['t_explore'] / 1e6:6.1f}M rounds, cap {st['t_cap'] / 1e6:6.1f}M")
        return
    path = here.with_name("experimentB_results.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["settings"] = {"alpha_async": ALPHA_ASYNC, "alpha_sync": ALPHA_SYNC, "K": K_EXPLORE, "seeds": SEEDS,
                       "window": WINDOW, "conv_window": CONV_WINDOW, "min_cap": MIN_CAP, "loose_band": LOOSE_BAND}
    res["benchmarks"] = {"B1": benchmarks(bench, False), "B2": benchmarks(bench, True)}
    _warm_up()
    for c in chosen:
        st = setup(bench, c)
        tasks = [{"setup": st, "seed": s, "variants": variants} for s in range(c["seed_base"], c["seed_base"] + SEEDS)]
        t0 = time.time()
        with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
            runs = pool.map(continuation_one if continuation else one_run, tasks, chunksize=1)
        if continuation:
            bases = [r.pop("base_run") for r in runs]      # the main run, re-run identically (now with modal)
            res.setdefault("cells", {})[c["name"]] = {**c, "insider_alpha": st["a_i"], "mm_alpha": st["a_m"],
                                                     "t_explore": st["t_explore"], "t_cap": st["t_cap"],
                                                     "summary": summarize(bases), "runs": bases}
            keys = ["before"] + [v[0] for v in CONT_VARIANTS if not variants or v[0] in variants]
            summ = {k: summarize([{**r[k], "converged": r["converged"] and r[k].get("converged", True)}
                                  for r in runs]) for k in keys}
            old = res.setdefault("continuation", {}).get(c["name"], {})
            merged_summary = {**old.get("summary", {}), **summ}
            res["continuation"][c["name"]] = {"summary": merged_summary, "runs": runs}
            print(f"\n{c['name']} continuation ({time.time() - t0:.0f} s)")
            for k in keys:
                s = summ[k]
                m = lambda q: (s.get(q) or {}).get("mean", float("nan"))
                print(f"  {k:24s} conv {s['n_converged']:>2d}/30  lambda {m('lam_error'):+.1%}  Δ_MM {m('delta_mm'):+.3f}  "
                      f"rent {m('rent'):+.1%}  eps MM {m('eps_mm1'):.4f}/{m('eps_mm2'):.4f}  eps ins {m('eps_insider'):.4f}",
                      flush=True)
                if s.get("modal"):
                    mm = lambda q: (s["modal"].get(q) or {}).get("mean", float("nan"))
                    print(f"  {'   at modal policy':24s}            lambda {mm('lam_error'):+.1%}  Δ_MM {mm('delta_mm'):+.3f}  "
                          f"rent {mm('rent'):+.1%}  eps MM {mm('eps_mm1'):.4f}/{mm('eps_mm2'):.4f}  "
                          f"eps ins {mm('eps_insider'):.4f}", flush=True)
        else:
            summ = summarize(runs)
            res.setdefault("cells", {})[c["name"]] = {**c, "insider_alpha": st["a_i"], "mm_alpha": st["a_m"],
                                                     "t_explore": st["t_explore"], "t_cap": st["t_cap"],
                                                     "summary": summ, "runs": runs}
            m = lambda q: (summ.get(q) or {}).get("mean", float("nan"))
            print(f"  {c['name']:24s} conv {summ['n_converged']}/30  lambda {m('lam_error'):+.1%}  "
                  f"in comp. range {m('in_competitive_range'):.0%} above {m('above_competitive'):.0%} "
                  f"below {m('below_competitive'):.0%}  ties {m('tie_share'):.0%}  Δ_MM {m('delta_mm'):+.3f}  "
                  f"rent {m('rent'):+.1%}  eps MM {m('eps_mm1'):.4f}/{m('eps_mm2'):.4f} ins {m('eps_insider'):.4f}  "
                  f"({time.time() - t0:.0f} s)", flush=True)
            if summ.get("modal"):
                mm = lambda q: (summ["modal"].get(q) or {}).get("mean", float("nan"))
                print(f"  {'   at modal policy':24s}            lambda {mm('lam_error'):+.1%}  above {mm('above_competitive'):.0%}  "
                      f"Δ_MM {mm('delta_mm'):+.3f}  eps MM {mm('eps_mm1'):.4f}/{mm('eps_mm2'):.4f} ins {mm('eps_insider'):.4f}  "
                      f"flips/100k {summ['flips_per_100k']}", flush=True)
            if c["name"] == "B1,upd=S,hist=none":
                within = np.mean([abs(r["lam_error"]) <= 0.10 for r in runs])
                res["B1_check"] = {"share_within_10pct": float(within), "pass": bool(within >= 0.9)}
                print(f"  B1 check (S, no history): {within:.0%} of seeds within 10% of grid Kyle -> "
                      f"{'PASS' if within >= 0.9 else 'FAIL'}")
        path.write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    print(f"Saved {path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["B1", "B2"])
    ap.add_argument("--cells", nargs="+")
    ap.add_argument("--continuation", action="store_true")
    ap.add_argument("--variants", nargs="+", help="continuation variants to run (default: all four)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    names = a.cells
    if a.continuation and not names:
        names = [c["name"] for c in cells_B() if c["stage"] == "B2" and c["update_rule"] in "AM"]
    run(a.stage, names, a.continuation, a.workers, a.list, a.variants)


if __name__ == "__main__":
    main()
