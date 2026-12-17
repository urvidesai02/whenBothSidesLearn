"""
Experiment 3 (Experiment3.md): the insider and the market maker learn at the
same time, at learning-rate ratios 0.1, 1 and 10, with and without history,
on 15- and 31-order grids, plus robustness cells (slower exploration,
synchronous updating). NashConv is computed exactly by value iteration.

Run:
  python exp3.py --list               the 16 cells with learning rates and run lengths
  python exp3.py --cells NAME ...     only these cells (results merge, so it can run in pieces)
  python exp3.py --block 1            revised block 1 (update rule x history, fresh seeds); --block 2b likewise
  python exp3.py                      every cell: the 25 of the first runs plus the revised blocks 1 and 2b
  python exp3.py --quick              smoke test; writes experiment3_quick.json
  python exp3.py --continuation [--cells NAME ...]   continuation test (is the low lambda left over
                                      from exploration?); adds "continuation" to experiment3_results.json
Needs experiment0/1/2_results.json (learning rates come from experiments 1 and 2).
Plot with: python vis3.py (works on partial results).
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from common import (CAP_MULT, CONV_WINDOW, DELTA, EXPLORE_END, LOOSE_BAND, N_LAM, N_LAM_BUCKETS,
                    N_PRICE_BUCKETS, N_V, SEEDS, SIGMA_U, WINDOW, binned_informativeness, config_key,
                    exploration_times, njit)

EXP3_K = 3                 # exploration length for both agents: the K calibrated at the alphas used
EXP3_RATIOS = [0.1, 1.0, 10.0]
EXP3_BLOCK = 100_000       # paths: average lambda and insider slope per 100,000 rounds
EXP3_CYCLE_BLOCKS = 50     # cycles: read from the last 50 blocks (5 million rounds) after exploration
SEED3 = 7_000
SEED_BLOCK1 = 9_000        # confirmatory block 1 (fresh seeds, Experiment0.md rule 10)
SEED_BLOCK2B = 11_000      # block 2b
MIN_CAP = 10_000_000       # round cap at least this long in the revised cells (Experiment0.md 2.5)
UPDATE_RULES = {"A": (False, False), "S": (True, True), "M": (False, True), "I": (True, False)}
HISTORY_LEVELS = {"none": (False, True), "price": (True, False), "full": (True, True)}   # (hist, ins_lam)


def exp3_cells():
    """The 16 cells of Experiment3.md: 12 main + 4 robustness, in a fixed order (fixes their seeds)."""
    cells = []
    for r in EXP3_RATIOS:
        for n_x in (15, 31):
            for hist in (True, False):
                cells.append({"name": f"ratio={r:g},n_x={n_x},hist={'yes' if hist else 'no'}", "group": "main",
                              "ratio": r, "n_x": n_x, "hist": hist, "sync": False, "explore_mult": 1,
                              "sync_i": False, "sync_m": False})
    for hist in (True, False):
        cells.append({"name": f"slow_explore,hist={'yes' if hist else 'no'}", "group": "robustness",
                      "ratio": 1.0, "n_x": 15, "hist": hist, "sync": False, "explore_mult": 4,
                      "sync_i": False, "sync_m": False})
    for hist in (True, False):
        cells.append({"name": f"sync,hist={'yes' if hist else 'no'}", "group": "robustness",
                      "ratio": 1.0, "n_x": 15, "hist": hist, "sync": True, "explore_mult": 1,
                      "sync_i": True, "sync_m": True})
    # mixed updating (added 2026-11-27): which agent's asynchronous updating causes the low lambda?
    for side, si, sm in (("mm", False, True), ("insider", True, False)):
        for hist in (True, False):
            cells.append({"name": f"sync_{side}_only,hist={'yes' if hist else 'no'}", "group": "robustness",
                          "ratio": 1.0, "n_x": 15, "hist": hist, "sync": True, "explore_mult": 1,
                          "sync_i": si, "sync_m": sm})
    for hist in (True, False):   # control: asynchronous, market maker at the synchronous alpha (0.003 / 3)
        cells.append({"name": f"async_mm_alpha_sync,hist={'yes' if hist else 'no'}", "group": "robustness",
                      "ratio": 1 / 3, "n_x": 15, "hist": hist, "sync": False, "explore_mult": 1,
                      "sync_i": False, "sync_m": False})
    # the insider does not see last round's lambda (added 2026-11-27): is that the channel?
    for name, si, sm in (("ratio=1,n_x=15", False, False), ("sync", True, True), ("sync_mm_only", False, True)):
        cells.append({"name": f"{name},hist=yes,insider_no_lam", "group": "robustness", "ratio": 1.0, "n_x": 15,
                      "hist": True, "sync": si or sm, "explore_mult": 1, "sync_i": si, "sync_m": sm,
                      "ins_lam": False})
    # ---- revised design (Experiment3.md, 2026-11-27): named by factor, fresh seeds, 10-million-round cap
    def factor_cell(upd, hl, group, seed_base, **extra):
        si, sm = UPDATE_RULES[upd]
        hist, ins_lam = HISTORY_LEVELS[hl]
        c = {"group": group, "update_rule": upd, "history": hl, "ratio": 1.0, "n_x": 15, "hist": hist,
             "ins_lam": ins_lam, "sync": si or sm, "sync_i": si, "sync_m": sm, "explore_mult": 1,
             "every_i": 1, "every_m": 1, "seed_base": seed_base, "min_cap": MIN_CAP}
        c.update(extra)
        return c
    k = 0
    for upd in "ASMI":                          # block 1: update rule x history level
        for hl in ("none", "price", "full"):
            cells.append(factor_cell(upd, hl, "block1", SEED_BLOCK1 + 100 * k,
                                     name=f"upd={upd},hist={hl},ratio=1,n_x=15"))
            k += 1
    for hl in ("none", "full"):                 # learning-rate controls: rule A, market maker at the sync alpha
        cells.append(factor_cell("A", hl, "block1", SEED_BLOCK1 + 100 * k, ratio=1 / 3,
                                 name=f"upd=A,hist={hl},ratio=1,n_x=15,mm_alpha=sync"))
        k += 1
    k = 0
    for upd in "AM":                            # block 2b: the slower side updates on 1 round in 10
        for r in (0.1, 10.0):
            for hl in ("none", "full"):
                cells.append(factor_cell(upd, hl, "block2b", SEED_BLOCK2B + 100 * k, speed_ratio=r,
                                         every_i=10 if r > 1 else 1, every_m=10 if r < 1 else 1,
                                         name=f"upd={upd},hist={hl},ratio={r:g},n_x=15,slow=every10"))
                k += 1
    return cells


def cell_seed(cell, all_cells):
    """First seed of a cell: its own series in the revised blocks, else its position in the list."""
    return cell.get("seed_base", SEED3 + 100 * all_cells.index(cell))


@njit(cache=True)
def _both_learn(seed, v_grid, menu, lam_menu, sigma_u, edges, hist, sync_i, sync_m, ins_lam, every_i, every_m,
                a_i, a_m, b_i, b_m, delta, q0_i, q0_m, t_explore, t_cap, conv_window, eval_T, block,
                Qi0, Qm0, Gi0, Gm0, state0, eps0, learn_i, learn_m):
    """One run: an insider and a market maker learn at the same time (Experiment3.md).

    Insider state (v, last lambda bucket, last price bucket); market maker state (last lambda
    bucket, last price bucket). Without history both buckets collapse to one, so the insider
    sees only v and the market maker sees nothing. Asynchronous: each agent updates the action
    it took. Synchronous: each agent updates every action with the payoff and next state that
    action would have produced, holding the other agent's action and the noise u fixed.
    The two agents' modes are set separately (sync_i, sync_m). With ins_lam False the insider's
    state leaves out last round's lambda bucket (v and last price bucket only).

    every_i / every_m > 1: that agent updates only on a random 1 in every_* rounds, and its
    exploration decays per update (speed without precision, Experiment3.md block 2b).
    Continuation (Experiment0.md 2.7): non-empty Qi0/Qm0 (with Gi0/Gm0) start from those tables,
    state0 = (v index, lambda bucket, price bucket) with v index -1 for a fresh start, eps0 the
    starting exploration rates; an agent with learn_* False plays greedily and is never updated.

    Asynchronous runs stop at strict convergence (both greedy policies unchanged for conv_window
    rounds once both explorations are below 1%); runs where either agent is synchronous at loose convergence (every
    state's greedy action stays within +-1 menu step for conv_window rounds)."""
    np.random.seed(seed)
    n_v, n_x = menu.shape
    n_lam = lam_menu.shape[0]
    nL = 5 if hist else 1
    nP = edges.shape[0] + 1 if hist else 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1                       # lambda buckets the insider sees
    n_si, n_sm = n_v * nLi * nP, nL * nP
    Qi = np.empty((n_si, n_x))
    Gi = np.empty(n_si, np.int64)
    for s in range(n_si):
        for a in range(n_x):
            Qi[s, a] = Qi0[s, a] if Qi0.shape[0] > 0 else q0_i[s // (nLi * nP), a]
        Gi[s] = Gi0[s] if Qi0.shape[0] > 0 else np.argmax(Qi[s])
    Qm = np.empty((n_sm, n_lam))
    Gm = np.empty(n_sm, np.int64)
    for s in range(n_sm):
        for a in range(n_lam):
            Qm[s, a] = Qm0[s, a] if Qm0.shape[0] > 0 else q0_m[a]
        Gm[s] = Gm0[s] if Qm0.shape[0] > 0 else np.argmax(Qm[s])
    gi_lo, gi_hi, gm_lo, gm_hi = Gi.copy(), Gi.copy(), Gm.copy(), Gm.copy()
    loose_start, loose_t = t_explore, -1
    # modal-policy tally over the final window (Experiment0.md 2.5), reset lazily by epoch; no random draws
    cnt_i = np.zeros((n_si, n_x), np.int64)
    tag_i = np.full((n_si, n_x), -1, np.int64)
    cnt_m = np.zeros((n_sm, n_lam), np.int64)
    tag_m = np.full((n_sm, n_lam), -1, np.int64)
    epoch, win_start, flips_i, flips_m = 0, t_explore, 0, 0
    n_blocks = t_cap // block + 1
    blk_lam = np.zeros(n_blocks)
    blk_xv = np.zeros(n_blocks)
    blk_vv = np.zeros(n_blocks)

    lb, pb = nL // 2, nP // 2
    if state0[0] >= 0:
        vi, lb, pb = state0[0], state0[1], state0[2]
    else:
        vi = np.random.randint(n_v)
    eps_i, eps_m = eps0[0], eps0[1]
    dec_i, dec_m = np.exp(-b_i), np.exp(-b_m)
    t, lc_i, lc_m, converged = 0, 0, 0, False
    while t < t_cap:
        si = (vi * nLi + (lb if ins_lam else 0)) * nP + pb
        sm = lb * nP + pb
        ai = np.random.randint(n_x) if np.random.random() < eps_i else Gi[si]
        am = np.random.randint(n_lam) if np.random.random() < eps_m else Gm[sm]
        v, x, lam = v_grid[vi], menu[vi, ai], lam_menu[am]
        u = np.random.normal(0.0, sigma_u)
        y = x + u
        p = lam * y
        vin = np.random.randint(n_v)
        lbn = am // per_lb if hist else 0
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        g_i0, g_m0 = Gi[si], Gm[sm]
        do_i, do_m = learn_i, learn_m
        if every_i > 1:                                # extra draws only in the 1-in-N cells
            do_i = do_i and np.random.random() < 1.0 / every_i
        if every_m > 1:
            do_m = do_m and np.random.random() < 1.0 / every_m
        if do_i:
            if sync_i:
                for j in range(n_x):                       # insider: every order, same lambda and u
                    xj = menu[vi, j]
                    pj = lam * (xj + u)
                    pbj = 0
                    if hist:
                        for e in edges:
                            if pj > e:
                                pbj += 1
                    sn = (vin * nLi + (lbn if ins_lam else 0)) * nP + pbj
                    Qi[si, j] += a_i * (xj * (v - pj) + delta * Qi[sn, Gi[sn]] - Qi[si, j])
                best = np.argmax(Qi[si])
                if best != Gi[si]:
                    Gi[si] = best
                    lc_i = t
            else:
                sn = (vin * nLi + (lbn if ins_lam else 0)) * nP + pbn
                old = Qi[si, ai]
                Qi[si, ai] = old + a_i * (x * (v - p) + delta * Qi[sn, Gi[sn]] - old)
                g = Gi[si]
                if ai == g:
                    if Qi[si, ai] < old:
                        best = np.argmax(Qi[si])
                        if best != g:
                            Gi[si] = best
                            lc_i = t
                elif Qi[si, ai] > Qi[si, g]:
                    Gi[si] = ai
                    lc_i = t
        if do_m:
            if sync_m:
                for j in range(n_lam):                     # market maker: every lambda, same y
                    pj = lam_menu[j] * y
                    pbj = 0
                    if hist:
                        for e in edges:
                            if pj > e:
                                pbj += 1
                    sn = ((j // per_lb) if hist else 0) * nP + pbj
                    Qm[sm, j] += a_m * (-(pj - v) ** 2 + delta * Qm[sn, Gm[sn]] - Qm[sm, j])
                best = np.argmax(Qm[sm])
                if best != Gm[sm]:
                    Gm[sm] = best
                    lc_m = t
            else:
                sn = lbn * nP + pbn
                old = Qm[sm, am]
                Qm[sm, am] = old + a_m * (-(p - v) ** 2 + delta * Qm[sn, Gm[sn]] - old)
                g = Gm[sm]
                if am == g:
                    if Qm[sm, am] < old:
                        best = np.argmax(Qm[sm])
                        if best != g:
                            Gm[sm] = best
                            lc_m = t
                elif Qm[sm, am] > Qm[sm, g]:
                    Gm[sm] = am
                    lc_m = t
        if t >= t_explore:
            if Gi[si] != g_i0:
                flips_i += 1
            if Gm[sm] != g_m0:
                flips_m += 1
            q = Gi[si]
            if tag_i[si, q] != epoch:
                tag_i[si, q] = epoch
                cnt_i[si, q] = 0
            cnt_i[si, q] += 1
            q = Gm[sm]
            if tag_m[sm, q] != epoch:
                tag_m[sm, q] = epoch
                cnt_m[sm, q] = 0
            cnt_m[sm, q] += 1
        k = t // block
        blk_lam[k] += lam
        blk_xv[k] += x * v
        blk_vv[k] += v * v
        t += 1
        if do_i:
            eps_i *= dec_i
        if do_m:
            eps_m *= dec_m
        if t == t_explore:
            for q in range(n_si):
                gi_lo[q] = Gi[q]
                gi_hi[q] = Gi[q]
            for q in range(n_sm):
                gm_lo[q] = Gm[q]
                gm_hi[q] = Gm[q]
            loose_start = t
        elif t > t_explore:
            if sync_i or sync_m:
                gi_lo[si] = min(gi_lo[si], Gi[si])
                gi_hi[si] = max(gi_hi[si], Gi[si])
                gm_lo[sm] = min(gm_lo[sm], Gm[sm])
                gm_hi[sm] = max(gm_hi[sm], Gm[sm])
                if gi_hi[si] - gi_lo[si] > LOOSE_BAND or gm_hi[sm] - gm_lo[sm] > LOOSE_BAND:
                    for q in range(n_si):
                        gi_lo[q] = Gi[q]
                        gi_hi[q] = Gi[q]
                    for q in range(n_sm):
                        gm_lo[q] = Gm[q]
                        gm_hi[q] = Gm[q]
                    loose_start = t
                    epoch += 1
                    win_start, flips_i, flips_m = t, 0, 0
                if t - loose_start >= conv_window:
                    loose_t = t
                    break
            elif t - lc_i >= conv_window and t - lc_m >= conv_window:
                converged = True
                break
        vi, lb, pb = vin, lbn, pbn

    Mi, Mm = Gi.copy(), Gm.copy()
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
            if tag_m[s, a] == epoch and cnt_m[s, a] > bc:
                best, bc = a, cnt_m[s, a]
        if best >= 0:
            Mm[s] = best
    modal_info = np.array([t - win_start, flips_i, flips_m], np.int64)
    ev_v = np.empty(eval_T)
    ev_x = np.empty(eval_T)
    ev_p = np.empty(eval_T)
    ev_am = np.empty(eval_T, np.int64)
    vis_i = np.zeros(n_v * nL * nP, np.int64)     # visits by full state (for NashConv)
    vis_m = np.zeros(n_sm, np.int64)
    for k in range(eval_T):
        si = (vi * nLi + (lb if ins_lam else 0)) * nP + pb
        sm = lb * nP + pb
        x, am = menu[vi, Gi[si]], Gm[sm]
        p = lam_menu[am] * (x + np.random.normal(0.0, sigma_u))
        ev_v[k], ev_x[k], ev_p[k], ev_am[k] = v_grid[vi], x, p, am
        vis_i[(vi * nL + lb) * nP + pb] += 1
        vis_m[sm] += 1
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        vi, lb, pb = np.random.randint(n_v), (am // per_lb if hist else 0), pbn
    return (converged, loose_t, t, lc_i, lc_m, Gi, Gm, vis_i, vis_m,
            ev_v, ev_x, ev_p, ev_am, blk_lam, blk_xv, blk_vv, Qi, Qm, vi, lb, pb, Mi, Mm, modal_info)


@njit(cache=True)
def _eval_two(seed, v_grid, menu, lam_menu, sigma_u, edges, hist, ins_lam, Gi, Gm, vi, lb, pb, eval_T):
    """Greedy evaluation window for given policies (same loop as the end of _both_learn)."""
    np.random.seed(seed)
    n_v = menu.shape[0]
    n_lam = lam_menu.shape[0]
    nL = 5 if hist else 1
    nP = edges.shape[0] + 1 if hist else 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1
    ev_v = np.empty(eval_T)
    ev_x = np.empty(eval_T)
    ev_p = np.empty(eval_T)
    ev_am = np.empty(eval_T, np.int64)
    vis_i = np.zeros(n_v * nL * nP, np.int64)
    vis_m = np.zeros(nL * nP, np.int64)
    for k in range(eval_T):
        si = (vi * nLi + (lb if ins_lam else 0)) * nP + pb
        sm = lb * nP + pb
        x, am = menu[vi, Gi[si]], Gm[sm]
        p = lam_menu[am] * (x + np.random.normal(0.0, sigma_u))
        ev_v[k], ev_x[k], ev_p[k], ev_am[k] = v_grid[vi], x, p, am
        vis_i[(vi * nL + lb) * nP + pb] += 1
        vis_m[sm] += 1
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        vi, lb, pb = np.random.randint(n_v), (am // per_lb if hist else 0), pbn
    return vis_i, vis_m, ev_v, ev_x, ev_p, ev_am


def _bucket_probs(x, lam, sigma_u, edges):
    """P(price bucket) for p = lam (x + u), u ~ N(0, sigma_u^2). x and lam broadcast together;
    the bucket axis is added last."""
    x, lam = np.broadcast_arrays(np.asarray(x, float), np.asarray(lam, float))
    cdf = norm.cdf((np.asarray(edges)[(None,) * x.ndim] / lam[..., None] - x[..., None]) / sigma_u)
    lo = np.concatenate([np.zeros(x.shape + (1,)), cdf], axis=-1)
    hi = np.concatenate([cdf, np.ones(x.shape + (1,))], axis=-1)
    return hi - lo


def _value_iteration(R, cont_fn, delta, policy=None, tol=1e-11, max_iter=20_000):
    """V(s) = max_a [R(s,a) + delta * cont(V)(s,a)], or the value of a fixed policy if given."""
    V = np.zeros(R.shape[:-1])
    for _ in range(max_iter):
        Q = R + delta * cont_fn(V) if delta > 0 else R
        Vn = Q.max(axis=-1) if policy is None else np.take_along_axis(Q, policy[..., None], -1)[..., 0]
        if delta == 0 or np.abs(Vn - V).max() < tol:
            return Vn
        V = Vn
    return V


def exp3_nashconv(st, hist, delta, Gi, Gm, vis_i, vis_m):
    """Exact NashConv (Experiment3.md): each agent's best response to the other's frozen greedy
    policy, by value iteration on the known model, compared with its learned policy.
    Returns per-round gains (epsilons) and model checks."""
    v, menu, lam_menu, su, edges = st["v"], st["menu"], st["lam_menu"], st["sigma_u"], st["edges"]
    n_v, n_x = menu.shape
    nL, nP = (5, len(edges) + 1) if hist else (1, 1)
    per_lb = len(lam_menu) // 5
    Gi = Gi.reshape(n_v, nL, nP)
    Gm = Gm.reshape(nL, nP)
    lam_s = lam_menu[Gm]                                       # lambda the MM plays in each state
    lbn_s = Gm // per_lb if hist else np.zeros_like(Gm)        # next lambda bucket it causes

    # insider's problem with the market maker frozen
    X = menu[:, None, None, :]
    R_i = X * (v[:, None, None, None] - lam_s[None, :, :, None] * X)           # (v, L, P, x)
    P_i = _bucket_probs(X, lam_s[None, :, :, None], su, edges) if hist else np.ones(R_i.shape + (1,))
    def cont_i(V):
        W = V.mean(axis=0)                                     # next v is uniform
        return (P_i * W[lbn_s][None, :, :, None, :]).sum(-1)
    Vbr_i = _value_iteration(R_i, cont_i, delta)
    Vl_i = _value_iteration(R_i, cont_i, delta, policy=Gi)

    # market maker's problem with the insider frozen
    xs = np.take_along_axis(np.broadcast_to(menu[:, None, None, :], (n_v, nL, nP, n_x)), Gi[..., None], -1)[..., 0]
    lam = lam_menu[None, None, None, :]
    xv = xs[..., None]                                          # (v, L, P, 1)
    R_m = -(lam ** 2 * (xv ** 2 + su ** 2) - 2 * lam * xv * v[:, None, None, None] + v[:, None, None, None] ** 2).mean(0)
    lbn_j = np.arange(len(lam_menu)) // per_lb if hist else np.zeros(len(lam_menu), int)
    P_m = (_bucket_probs(xv, lam, su, edges).mean(0) if hist else np.ones(R_m.shape + (1,)))  # (L, P, lam, b)
    def cont_m(V):
        return (P_m * V[lbn_j][None, None, :, :]).sum(-1)
    Vbr_m = _value_iteration(R_m, cont_m, delta)
    Vl_m = _value_iteration(R_m, cont_m, delta, policy=Gm)

    mu_i = vis_i.reshape(n_v, nL, nP) / vis_i.sum()
    mu_m = vis_m.reshape(nL, nP) / vis_m.sum()
    scale = 1 - delta if delta > 0 else 1.0
    gain_i, gain_m = scale * (Vbr_i - Vl_i), scale * (Vbr_m - Vl_m)        # per-round gain in every state
    eps_i = float((mu_i * gain_i).sum())
    eps_m = float((mu_m * gain_m).sum())
    unv_i, unv_m = gain_i[mu_i == 0], gain_m[mu_m == 0]
    all_states = {"eps_insider_all_mean": float(gain_i.mean()), "eps_insider_all_max": float(gain_i.max()),
                  "eps_mm_all_mean": float(gain_m.mean()), "eps_mm_all_max": float(gain_m.max()),
                  "eps_insider_unvisited_max": float(unv_i.max()) if unv_i.size else 0.0,
                  "eps_mm_unvisited_max": float(unv_m.max()) if unv_m.size else 0.0,
                  "share_states_visited_insider": float((mu_i > 0).mean()),
                  "share_states_visited_mm": float((mu_m > 0).mean())}
    # model checks: expected one-round payoffs of the learned play, weighted by visited states
    r_i = float((mu_i * np.take_along_axis(R_i, Gi[..., None], -1)[..., 0]).sum())
    r_m = float((mu_m * np.take_along_axis(R_m, Gm[..., None], -1)[..., 0]).sum())
    return {"eps_insider": eps_i, "eps_mm": eps_m, "nashconv": eps_i + eps_m,
            "model_profit_insider": r_i, "model_payoff_mm": r_m, **all_states}


def _cycles(blk_lam, blk_xv, blk_vv, t_end, t_explore, block, n_last=EXP3_CYCLE_BLOCKS):
    """Period and size of swings in lambda and the insider's slope after exploration ends,
    from per-block averages. None if fewer than 8 full blocks are available."""
    first, last = int(np.ceil(t_explore / block)), t_end // block
    idx = np.arange(max(first, last - n_last), last)
    if len(idx) < 8:
        return None
    lam_b, slope_b = blk_lam[idx] / block, blk_xv[idx] / blk_vv[idx]
    out = {"n_blocks": int(len(idx))}
    for name, series in (("lam", lam_b), ("slope", slope_b)):
        dev = series - series.mean()
        spec = np.abs(np.fft.rfft(dev)) ** 2
        k = int(np.argmax(spec[1:]) + 1) if len(spec) > 1 else 0
        out[name] = {"amplitude_pct": float(100 * series.std() / abs(series.mean())),
                     "period_rounds": float(len(idx) / k * block) if k else None,
                     "peak_power_share": float(spec[k] / spec[1:].sum()) if spec[1:].sum() > 0 else 0.0}
    return out


def _downsample(a, n=300):
    a = np.asarray(a, float)
    if len(a) <= n:
        return a.tolist(), 1
    f = int(np.ceil(len(a) / n))
    pad = np.pad(a, (0, f * n - len(a)), constant_values=np.nan).reshape(n, f)
    keep = ~np.isnan(pad).all(axis=1)            # drop all-padding bins at the end
    return np.nanmean(pad[keep], axis=1).tolist(), f


def exp3_setup(bench, cell, exp1, exp2):
    """Menus, benchmarks and learning settings for one cell."""
    cfg = bench["part_b"]["configs"][config_key(1.0, cell["n_x"], N_LAM)]
    g = cfg["cases"]["one_insider"]["grid"]
    v = np.array(bench["part_b"]["value_grid"])
    lam_menu = np.array(cfg["lam_menu"])
    menu = np.array(cfg["order_multipliers"])[None, :] * cfg["kyle_slope"] * v[:, None]
    hist, delta = cell["hist"], (DELTA if cell["hist"] else 0.0)
    base = min(exp1["chosen"]["alpha"], exp2["chosen"]["alpha"])      # smaller calibrated alpha
    a_i, a_m = (base / cell["ratio"], base) if cell["ratio"] >= 1 else (base, base * cell["ratio"])
    sync_alpha = exp2["chosen_sync"]["alpha"]                          # synchronous alpha from experiment 2
    if cell.get("sync_i", cell["sync"]):
        a_i = sync_alpha
    if cell.get("sync_m", cell["sync"]):
        a_m = sync_alpha
    nL, nP = (N_LAM_BUCKETS, N_PRICE_BUCKETS) if hist else (1, 1)
    nLi = nL if cell.get("ins_lam", True) else 1
    cells_i, cells_m = N_V * nLi * nP * cell["n_x"], nL * nP * N_LAM
    b_i = exploration_times(a_i, EXP3_K, cells_i)[0] / cell["explore_mult"]
    b_m = exploration_times(a_m, EXP3_K, cells_m)[0] / cell["explore_mult"]
    every_i, every_m = cell.get("every_i", 1), cell.get("every_m", 1)
    # exploration decays per update, so a side updating 1 round in N explores N times as many rounds
    t_explore = int(np.ceil(np.log(1 / EXPLORE_END) / min(b_i / every_i, b_m / every_m)))
    lam_bar = lam_menu.mean()
    q0_i = menu * (v[:, None] - lam_bar * menu) / (1 - delta)
    q0_m = -(lam_menu ** 2 * ((menu ** 2).mean() + SIGMA_U ** 2) - 2 * lam_menu * (menu * v[:, None]).mean()
             + (v ** 2).mean()) / (1 - delta)
    return {"cell": cell, "v": v, "menu": menu, "lam_menu": lam_menu, "sigma_u": SIGMA_U,
            "edges": np.array(g["price_bucket_edges"]), "delta": delta, "q0_i": q0_i, "q0_m": q0_m,
            "a_i": a_i, "a_m": a_m, "b_i": b_i, "b_m": b_m, "every_i": every_i, "every_m": every_m,
            "t_explore": t_explore, "t_cap": max(CAP_MULT * t_explore, cell.get("min_cap", 0)), "target_lam": g["lam"], "target_lam_idx": g["lam_index"],
            "target_slope": g["slope_per_insider"][0], "target_profit": g["insider_profit_total"],
            "target_mse": g["mm_squared_error"], "target_info": g["info_linear"]}


def _no_init(st):
    """Empty starting tables for a fresh run (the kernel then uses the starting Q-values)."""
    n_x, n_lam = st["menu"].shape[1], len(st["lam_menu"])
    return (np.zeros((0, n_x)), np.zeros((0, n_lam)), np.zeros(0, np.int64), np.zeros(0, np.int64),
            np.array([-1, 0, 0], np.int64), np.array([1.0, 1.0]), True, True)


def _learn(st, seed, b_i, b_m, t_explore, t_cap, conv, eval_T, init=None):
    """Call the kernel with the cell's settings; init = (Qi0, Qm0, Gi0, Gm0, state0, eps0, learn_i, learn_m)."""
    cell = st["cell"]
    return _both_learn(
        seed, st["v"], st["menu"], st["lam_menu"], st["sigma_u"], st["edges"], cell["hist"],
        cell.get("sync_i", cell["sync"]), cell.get("sync_m", cell["sync"]), cell.get("ins_lam", True),
        st["every_i"], st["every_m"], st["a_i"], st["a_m"], b_i, b_m, st["delta"], st["q0_i"], st["q0_m"],
        t_explore, t_cap, conv, eval_T, EXP3_BLOCK, *(init or _no_init(st)))


def _full_policy(st, Gi):
    """The insider's policy on the full state (v, lambda bucket, price bucket). At "price only" it
    does not see the lambda bucket, so its order is copied across them."""
    cell = st["cell"]
    if cell["hist"] and not cell.get("ins_lam", True):
        return np.repeat(Gi.reshape(len(st["v"]), 1, N_PRICE_BUCKETS), N_LAM_BUCKETS, axis=1).reshape(-1)
    return Gi


def _outcome(st, Gi, Gm, vis_i, vis_m, ev_v, ev_x, ev_p, ev_am):
    """Measures from one greedy evaluation window (Experiment0.md 2.6 and 2.7). Gi on the full state."""
    cell, hist = st["cell"], st["cell"]["hist"]
    lam_menu, menu, v_grid = st["lam_menu"], st["menu"], st["v"]
    n_v = len(v_grid)
    lam_play = lam_menu[ev_am]
    ev_y = ev_p / lam_play
    slope = float((ev_x * ev_v).sum() / (ev_v ** 2).sum())
    profit_exact = float((ev_x * (ev_v - lam_play * ev_x)).mean())       # noise u removed
    # market maker's own best lambda against the insider's actual play
    mse_menu = ((lam_menu[:, None] * ev_y[None, :] - ev_v[None, :]) ** 2).mean(axis=1)
    best_idx = int(mse_menu.argmin())
    modal_idx = int(np.bincount(ev_am, minlength=len(lam_menu)).argmax())
    # insider's own best order: in each of its states, the order with the highest expected one-round
    # profit against the lambdas actually played there (state rebuilt from the previous round)
    vidx = np.abs(ev_v[:, None] - v_grid[None, :]).argmin(axis=1)
    if hist:
        pb_prev = (ev_p[:-1, None] > st["edges"][None, :]).sum(axis=1)
        lb_prev = ev_am[:-1] // (len(lam_menu) // N_LAM_BUCKETS) if cell.get("ins_lam", True) else 0 * pb_prev
        key = (vidx[1:] * N_LAM_BUCKETS + lb_prev) * N_PRICE_BUCKETS + pb_prev
    else:
        key = vidx[1:]
    lam1, v1, x1 = lam_play[1:], ev_v[1:], ev_x[1:]
    n_key = n_v * N_LAM_BUCKETS * N_PRICE_BUCKETS
    cnt = np.bincount(key, minlength=n_key)
    lam_bar = np.bincount(key, weights=lam1, minlength=n_key) / np.maximum(cnt, 1)
    vk = key // (N_LAM_BUCKETS * N_PRICE_BUCKETS) if hist else key
    xm = menu[vk]                                                         # (rounds, orders)
    x_br = xm[np.arange(len(key)), (xm * (v1[:, None] - lam_bar[key][:, None] * xm)).argmax(axis=1)]
    slope_br = float((x_br * v1).sum() / (v1 ** 2).sum())
    nL, nP = (N_LAM_BUCKETS, N_PRICE_BUCKETS) if hist else (1, 1)
    Gi3 = Gi.reshape(n_v, nL, nP)
    vi3 = vis_i.reshape(n_v, nL, nP) > 0
    spread_i = [int(Gi3[k][vi3[k]].max() - Gi3[k][vi3[k]].min()) for k in range(n_v) if vi3[k].any()]
    gm_vis = Gm[vis_m > 0]
    nc = exp3_nashconv(st, hist, st["delta"], Gi, Gm, vis_i, vis_m)
    return {
        "lam_mean": float(lam_play.mean()), "lam_error": float(lam_play.mean() / st["target_lam"] - 1),
        "modal_lam_steps": modal_idx - st["target_lam_idx"],
        "slope": slope, "slope_error": slope / st["target_slope"] - 1,
        "profit": profit_exact, "rent": profit_exact / st["target_profit"] - 1,
        "profit_window": float((ev_x * (ev_v - ev_p)).mean()),
        "mse": float(((ev_p - ev_v) ** 2).mean()), "mm_profit": float((ev_y * (ev_p - ev_v)).mean()),
        "info_linear": float(np.corrcoef(ev_v, ev_p)[0, 1] ** 2),
        "info_binned": float(binned_informativeness(ev_v, ev_p)),
        "linearity_r2": float(np.corrcoef(ev_v, ev_x)[0, 1] ** 2),
        "best_lam_for_play": float(lam_menu[best_idx]),
        "best_lam_error": float(lam_menu[best_idx] / st["target_lam"] - 1),
        "lam_gap_to_best_steps": modal_idx - best_idx,
        "lam_gap_to_best_pct": float(lam_play.mean() / lam_menu[best_idx] - 1),
        "insider_best_slope": slope_br,
        "insider_gap_to_best_pct": float((x1 * v1).sum() / (v1 ** 2).sum() / slope_br - 1),
        "insider_best_share": float((x1 == x_br).mean()),
        "history_spread_insider": float(np.mean(spread_i)) if spread_i else 0.0,
        "history_spread_mm": int(gm_vis.max() - gm_vis.min()) if len(gm_vis) else 0,
        **nc,
        "eps_insider_rel": nc["eps_insider"] / st["target_profit"],
        "eps_mm_rel": nc["eps_mm"] / st["target_mse"],
        "model_check_insider": nc["model_profit_insider"] - float((ev_x * (ev_v - ev_p)).mean()),
        "model_check_mm": nc["model_payoff_mm"] + float(((ev_p - ev_v) ** 2).mean()),
    }


def exp3_one_run(task):
    st, seed, scale, keep_path = task["setup"], task["seed"], task["scale"], task["keep_path"]
    cell = st["cell"]
    b_i, b_m, t_explore, t_cap, conv = st["b_i"], st["b_m"], st["t_explore"], st["t_cap"], CONV_WINDOW
    eval_T = WINDOW
    if scale < 1:   # --quick only
        b_i, b_m, t_explore, t_cap = b_i / scale, b_m / scale, int(t_explore * scale), int(t_cap * scale)
        conv, eval_T = max(2_000, int(CONV_WINDOW * scale)), 20_000
    start = time.time()
    res_k = _learn(st, seed, b_i, b_m, t_explore, t_cap, conv, eval_T)
    (converged, loose_t, t_end, lc_i, lc_m, Gi, Gm, vis_i, vis_m,
     ev_v, ev_x, ev_p, ev_am, blk_lam, blk_xv, blk_vv) = res_k[:16]
    Gi = _full_policy(st, Gi)
    conv_ok = bool(loose_t >= 0) if cell["sync"] else bool(converged)
    out = {
        "seed": seed, "converged": conv_ok, "converged_strict": bool(converged), "converged_loose": bool(loose_t >= 0),
        "rounds": int(t_end), "last_change_insider": int(lc_i), "last_change_mm": int(lc_m),
        **_outcome(st, Gi, Gm, vis_i, vis_m, ev_v, ev_x, ev_p, ev_am),
        "cycles": _cycles(blk_lam, blk_xv, blk_vv, t_end, t_explore, EXP3_BLOCK),
        "seconds": round(time.time() - start, 2),
    }
    if cell["sync"]:   # evaluate the modal policy over the final window too (Experiment0.md 2.5)
        Mi, Mm, info = res_k[21], res_k[22], res_k[23]
        win = max(int(info[0]), 1)
        out["modal_window_rounds"] = int(info[0])
        out["flips_per_100k"] = {"insider": float(info[1] / win * 100_000), "mm": float(info[2] / win * 100_000)}
        out["modal_differs"] = {"insider": int((Mi != res_k[5]).sum()), "mm": int((Mm != Gm).sum())}
        ev = _eval_two(seed + 555, st["v"], st["menu"], st["lam_menu"], st["sigma_u"], st["edges"], cell["hist"],
                       cell.get("ins_lam", True), Mi, Mm, res_k[18], res_k[19], res_k[20], eval_T)
        Mi_full = _full_policy(st, Mi)
        out["modal"] = _outcome(st, Mi_full, Mm, *ev)
        if cell.get("group") in ("block1", "block2b"):
            out["policy_modal_insider"], out["policy_modal_mm"] = Mi_full.tolist(), Mm.tolist()
    if cell.get("group") in ("block1", "block2b"):      # greedy policies, for later checks (Experiment0.md 2.10)
        out["policy_insider"] = Gi.tolist()
        out["policy_mm"] = Gm.tolist()
    if keep_path:
        n = t_end // EXP3_BLOCK
        out["path_lam"], f = _downsample(blk_lam[:n] / EXP3_BLOCK)
        out["path_slope"], _ = _downsample(blk_xv[:n] / np.maximum(blk_vv[:n], 1e-12))
        out["path_block_rounds"] = EXP3_BLOCK * f
    return out


def exp3_summarize(runs, base):
    """Cell summary: means and 95% CIs over converged seeds; cycles over the others."""
    conv = [r for r in runs if r["converged"]]
    out = {"n_seeds": len(runs), "n_converged": len(conv),
           "median_rounds": float(np.median([r["rounds"] for r in runs]))}
    def stat(key, rs):
        a = np.array([r[key] for r in rs if key in r], float)
        if not len(a):
            return None
        half = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else float("nan")
        return {"mean": float(a.mean()), "ci95": [float(a.mean() - half), float(a.mean() + half)],
                "min": float(a.min()), "max": float(a.max())}
    for key in ["lam_error", "slope_error", "rent", "mse", "mm_profit", "info_linear", "info_binned",
                "linearity_r2", "lam_gap_to_best_pct", "lam_gap_to_best_steps", "history_spread_insider",
                "history_spread_mm", "eps_insider", "eps_mm", "nashconv", "eps_insider_rel", "eps_mm_rel",
                "model_check_insider", "model_check_mm", "best_lam_error", "insider_gap_to_best_pct",
                "insider_best_share", "eps_insider_all_mean", "eps_insider_all_max", "eps_mm_all_mean",
                "eps_mm_all_max", "eps_insider_unvisited_max", "eps_mm_unvisited_max"]:
        out[key] = stat(key, conv)
    # net of the single-learner baselines at the same alpha (experiments 1 and 2; only for the
    # grid and state they were measured on: 15 orders, with history)
    if base and conv:
        out["net_of_single_learner"] = {
            "slope_error": out["slope_error"]["mean"] - base["slope_error"],
            "rent": out["rent"]["mean"] - base["profit_error"],
            "lam_error": out["lam_error"]["mean"] - base["lam_error"],
            "baseline": base}
    cyc = [r["cycles"] for r in runs if not r["converged"] and r["cycles"]]
    if cyc:
        out["cycles_nonconverged"] = {
            "n": len(cyc),
            "lam_amplitude_pct": float(np.median([c["lam"]["amplitude_pct"] for c in cyc])),
            "slope_amplitude_pct": float(np.median([c["slope"]["amplitude_pct"] for c in cyc])),
            "lam_period_rounds": float(np.median([c["lam"]["period_rounds"] for c in cyc])),
            "lam_peak_power_share": float(np.median([c["lam"]["peak_power_share"] for c in cyc]))}
    out["check_half_converged_or_cycles"] = bool(len(conv) >= len(runs) / 2 or "cycles_nonconverged" in out)
    mod = [r["modal"] for r in conv if "modal" in r]
    if mod:
        out["modal"] = {key: stat(key, mod) for key in ["lam_error", "lam_gap_to_best_pct", "slope_error",
                        "insider_gap_to_best_pct", "rent", "info_linear", "eps_insider", "eps_mm", "nashconv",
                        "eps_insider_all_max", "eps_mm_all_max", "eps_insider_unvisited_max"]}
        fl = [r["flips_per_100k"] for r in runs if "flips_per_100k" in r]
        out["flips_per_100k"] = {a: float(np.median([f[a] for f in fl])) for a in fl[0]}
        out["modal_window_rounds_median"] = float(np.median([r["modal_window_rounds"] for r in runs]))
    return out


def _warm_up_both():
    """Compile the kernel once in the parent so worker processes inherit it."""
    v, menu, lm = np.array([0.5, -0.5]), np.ones((2, 3)), np.linspace(0.1, 1.0, 10)
    st = {"menu": menu, "lam_menu": lm}
    for hist in (True, False):
        for sync in (True, False):
            for every in (1, 10):
                _both_learn(0, v, menu, lm, 1.0, np.array([-0.3, -0.1, 0.1, 0.3]), hist, sync, sync, True, every, 1,
                            0.1, 0.1, 0.1, 0.1, 0.9, np.zeros((2, 3)), np.zeros(10), 10, 20, 5, 5, 5, *_no_init(st))


# ---------------------------------------------------------------------------
# Continuation test (Experiment0.md 2.7): re-run a seed exactly, keep both learned Q-tables,
# then continue four ways. Uses the same kernel as the main runs.
# ---------------------------------------------------------------------------
CONT_VARIANTS = [
    # name, insider learns, MM learns, insider exploration restarts, MM exploration restarts
    ("control_no_reexplore", True, True, False, False),   # both keep learning, no new exploration
    ("mm_reexplores", False, True, False, True),           # insider frozen, MM explores again
    ("insider_reexplores", True, False, True, False),      # MM frozen, insider explores again
    ("both_learn_mm_reexplores", True, True, False, True),  # both learn, only the MM explores again
]
CONT_DEFAULT_CELLS = ["ratio=1,n_x=15,hist=yes", "ratio=1,n_x=15,hist=no"]
CONT_KEYS = ["lam_error", "lam_gap_to_best_pct", "lam_gap_to_best_steps", "best_lam_error", "slope_error",
             "insider_gap_to_best_pct", "rent", "mse", "mm_profit", "info_linear", "eps_insider", "eps_mm",
             "nashconv", "eps_insider_all_max", "eps_mm_all_max"]


def exp3_continuation_one(task):
    st, seed = task["setup"], task["seed"]
    start = time.time()
    r = _learn(st, seed, st["b_i"], st["b_m"], st["t_explore"], st["t_cap"], CONV_WINDOW, WINDOW)
    t_end, Gi, Gm = r[2], r[5], r[6]
    conv_ok = bool(r[1] >= 0) if st["cell"]["sync"] else bool(r[0])
    Qi, Qm, vi, lb, pb = r[16], r[17], r[18], r[19], r[20]
    out = {"seed": seed, "converged": conv_ok, "rounds": int(t_end),
           "before": _outcome(st, _full_policy(st, Gi), Gm, *r[7:13])}
    rate_i, rate_m = st["b_i"] / st["every_i"], st["b_m"] / st["every_m"]     # exploration decay per round
    eps_i_end, eps_m_end = float(np.exp(-rate_i * t_end)), float(np.exp(-rate_m * t_end))
    for k, (name, learn_i, learn_m, re_i, re_m) in enumerate(CONT_VARIANTS):
        # the restarted agent explores as in the original run; the length is set by whoever restarts
        rates = [rt for rt, re in ((rate_i, re_i), (rate_m, re_m)) if re]
        t_min = int(np.ceil(np.log(1 / EXPLORE_END) / (min(rates) if rates else rate_m)))
        eps0 = np.array([1.0 if re_i else (eps_i_end if learn_i else 0.0),
                         1.0 if re_m else (eps_m_end if learn_m else 0.0)])
        init = (Qi.copy(), Qm.copy(), Gi.copy(), Gm.copy(), np.array([vi, lb, pb], np.int64), eps0, learn_i, learn_m)
        c = _learn(st, seed * 10 + k + 1, st["b_i"], st["b_m"], t_min, max(st["t_cap"], CAP_MULT * t_min),
                   CONV_WINDOW, WINDOW, init)
        ok = bool(c[1] >= 0) if st["cell"]["sync"] else bool(c[0])
        out[name] = {"converged": ok, "rounds": int(c[2]), **_outcome(st, _full_policy(st, c[5]), c[6], *c[7:13])}
    out["seconds"] = round(time.time() - start, 1)
    return out


def _cont_summary(runs, key):
    """Means over seeds that converged in the main run and in this continuation (the headline),
    plus "all_seeds" means that keep the runs that hit the cap, as a check on that selection."""
    def stats(rows):
        out = {}
        for m in CONT_KEYS:
            a = np.array([r[m] for r in rows], float)
            if len(a):
                h = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
                out[m] = {"mean": float(a.mean()), "ci95": [float(a.mean() - h), float(a.mean() + h)]}
        return out
    rows = [r[key] for r in runs if r["converged"] and r[key].get("converged", True)]
    out = {"n": len(rows), "n_seeds": len(runs), **stats(rows), "all_seeds": stats([r[key] for r in runs])}
    if key != "before":
        out["median_rounds"] = float(np.median([r[key]["rounds"] for r in runs]))
    return out


def run_continuation(cells=None, workers=None):
    """Continuation test for the chosen cells (each must have an asynchronous agent); results go
    under "continuation" in experiment3_results.json, next to the main cells."""
    here = Path(__file__)
    bench = json.loads(here.with_name("experiment0_results.json").read_text())
    exp1 = json.loads(here.with_name("experiment1_results.json").read_text())
    exp2 = json.loads(here.with_name("experiment2_results.json").read_text())
    path = here.with_name("experiment3_results.json")
    res = json.loads(path.read_text())
    all_cells = exp3_cells()
    names = cells or CONT_DEFAULT_CELLS
    chosen = [c for c in all_cells if c["name"] in names]
    bad = [c["name"] for c in chosen if c.get("sync_i", c["sync"]) and c.get("sync_m", c["sync"])] + \
        sorted(set(names) - {c["name"] for c in all_cells})
    if bad:
        raise SystemExit(f"Continuation test needs known cells with an asynchronous agent; not usable: {', '.join(bad)}")
    _warm_up_both()
    for c in chosen:
        st = exp3_setup(bench, c, exp1, exp2)
        first = cell_seed(c, all_cells)                        # the same seeds as the main run
        tasks = [{"setup": st, "seed": s} for s in range(first, first + SEEDS)]
        t0 = time.time()
        with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
            runs = pool.map(exp3_continuation_one, tasks, chunksize=1)
        main_runs = {r["seed"]: r for r in res["cells"].get(c["name"], {}).get("runs", [])}
        repro = [abs(r["before"]["lam_error"] - main_runs[r["seed"]]["lam_error"]) < 1e-12
                 for r in runs if r["seed"] in main_runs]
        summ = {k: _cont_summary(runs, k) for k in ["before"] + [v[0] for v in CONT_VARIANTS]}
        res.setdefault("continuation", {})[c["name"]] = {
            "variants": [dict(zip(["name", "insider_learns", "mm_learns", "insider_reexplores", "mm_reexplores"], v))
                         for v in CONT_VARIANTS],
            "reproduces_main_run": f"{sum(repro)}/{len(repro)} seeds", "summary": summ, "runs": runs}
        print(f"\n{c['name']}  (reproduces main run: {sum(repro)}/{len(repro)} seeds; {time.time() - t0:.0f} s)")
        print(f"  {'':26s} {'conv':>6s} {'lambda vs Kyle':>15s} {'(all seeds)':>12s} {'gap to own best':>16s} "
              f"{'slope':>7s} {'rent':>7s} {'eps MM':>7s} {'eps ins':>7s} {'NashConv':>8s}")
        for k, s in summ.items():
            m = lambda q: s.get(q, {}).get("mean", float("nan"))
            la = s["all_seeds"]["lam_error"]["mean"]
            print(f"  {k:26s} {s['n']:>3d}/{s['n_seeds']:<2d} {m('lam_error'):>+15.1%} {la:>+12.1%} "
                  f"{m('lam_gap_to_best_pct'):>+16.1%} {m('slope_error'):>+7.1%} {m('rent'):>+7.1%} "
                  f"{m('eps_mm'):>7.4f} {m('eps_insider'):>7.4f} {m('nashconv'):>8.4f}", flush=True)
        path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))
    print(f"Saved under 'continuation' in {path.name}")
    return res


def run_experiment3(cells=None, quick=False, workers=None, list_only=False, block=None):
    here = Path(__file__)
    bench = json.loads(here.with_name("experiment0_results.json").read_text())
    exp1 = json.loads(here.with_name("experiment1_results.json").read_text())
    exp2 = json.loads(here.with_name("experiment2_results.json").read_text())
    all_cells = exp3_cells()
    if list_only:
        for i, c in enumerate(all_cells):
            st = exp3_setup(bench, c, exp1, exp2)
            print(f"  {c['name']:44s} insider alpha {st['a_i']:<7g} MM alpha {st['a_m']:<7g} "
                  f"exploration {st['t_explore'] / 1e6:6.1f}M rounds, cap {st['t_cap'] / 1e6:7.1f}M")
        return
    if block:
        cells = [c["name"] for c in all_cells if c.get("group") == f"block{block}"] + list(cells or [])
    chosen = [c for c in all_cells if not cells or c["name"] in cells]
    unknown = set(cells or []) - {c["name"] for c in all_cells}
    if unknown:
        raise SystemExit(f"Unknown cells: {', '.join(sorted(unknown))}. Use --list to see them.")
    path = here.with_name("experiment3_quick.json" if quick else "experiment3_results.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["settings"] = {"K": EXP3_K, "delta_history": DELTA, "delta_no_history": 0.0, "conv_window": CONV_WINDOW,
                       "explore_end": EXPLORE_END, "cap_mult": CAP_MULT, "block": EXP3_BLOCK, "seeds": SEEDS,
                       "window": WINDOW, "loose_band": LOOSE_BAND,
                       "alphas_from": {"insider": exp1["chosen"], "mm": exp2["chosen"], "sync": exp2["chosen_sync"]}}
    out = res.setdefault("cells", {})
    n_seeds, scale = (4, 0.02) if quick else (SEEDS, 1.0)
    _warm_up_both()
    for c in chosen:
        st = exp3_setup(bench, c, exp1, exp2)
        base = None
        if c["n_x"] == 15 and c["hist"] and not c["sync"] and c["explore_mult"] == 1:
            ci, cm = (exp1["calibration"].get(f"alpha={st['a_i']:g},K={EXP3_K}"),
                      exp2["calibration"].get(f"alpha={st['a_m']:g},K={EXP3_K}"))
            if ci and cm:
                base = {"slope_error": ci["summary"]["slope_error_mean"], "profit_error": ci["summary"]["profit_error_mean"],
                        "lam_error": cm["summary"]["lam_error_mean"], "insider_alpha": st["a_i"], "mm_alpha": st["a_m"]}
        first = cell_seed(c, all_cells)
        tasks = [{"setup": st, "seed": s, "scale": scale, "keep_path": s < first + 3}
                 for s in range(first, first + n_seeds)]
        t0 = time.time()
        with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
            runs = pool.map(exp3_one_run, tasks, chunksize=1)
        summ = exp3_summarize(runs, base)
        out[c["name"]] = {**c, "insider_alpha": st["a_i"], "mm_alpha": st["a_m"], "beta_insider": st["b_i"],
                          "beta_mm": st["b_m"], "t_explore": st["t_explore"], "t_cap": st["t_cap"],
                          "targets": {k: st[k] for k in ["target_lam", "target_slope", "target_profit",
                                                         "target_mse", "target_info"]},
                          "summary": summ, "runs": runs}
        m = lambda k: (summ[k] or {}).get("mean", float("nan"))
        print(f"  {c['name']:44s} converged {summ['n_converged']}/{summ['n_seeds']}  "
              f"lambda {m('lam_error'):+.1%}  slope {m('slope_error'):+.1%}  rent {m('rent'):+.1%}  "
              f"gap to own best {m('lam_gap_to_best_pct'):+.1%}  NashConv {m('nashconv'):.4f} "
              f"(all states max {m('eps_insider_all_max'):.3f} / {m('eps_mm_all_max'):.3f})  ({time.time() - t0:.0f} s)",
              flush=True)
        if summ.get("modal"):
            mm = lambda k: (summ["modal"][k] or {}).get("mean", float("nan"))
            print(f"  {'   at modal policy':44s}                  lambda {mm('lam_error'):+.1%}  rent {mm('rent'):+.1%}  "
                  f"gap to own best {mm('lam_gap_to_best_pct'):+.1%}  NashConv {mm('nashconv'):.4f} "
                  f"(all states max {mm('eps_insider_all_max'):.3f} / {mm('eps_mm_all_max'):.3f})  "
                  f"flips/100k {summ['flips_per_100k']}", flush=True)
        path.write_text(json.dumps(res, indent=2, default=lambda o: o.item()))
    print(f"Saved {path.name}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="+", help="run only these cells (see --list)")
    ap.add_argument("--list", action="store_true", help="list cells with learning rates and run lengths")
    ap.add_argument("--quick", action="store_true", help="smoke test: few seeds, short runs")
    ap.add_argument("--continuation", action="store_true",
                    help="continuation test on --cells (default: ratio 1, 15 orders, with and without history)")
    ap.add_argument("--block", choices=["1", "2b"], help="run the cells of a revised block (Experiment3.md)")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()
    if args.continuation:
        names = list(args.cells or [])
        if args.block:   # cells of the block with at least one asynchronous agent
            names += [c["name"] for c in exp3_cells() if c.get("group") == f"block{args.block}"
                      and not (c["sync_i"] and c["sync_m"])]
        run_continuation(names or None, args.workers)
    else:
        run_experiment3(args.cells, args.quick, args.workers, args.list, args.block)


if __name__ == "__main__":
    main()
