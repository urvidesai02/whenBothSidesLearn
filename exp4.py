"""
Experiment 4 (Experiment4.md): two insiders with the same information and one market maker
(version A: minimises squared pricing error) learn together on the 31-order, 60-lambda grid.
Insider collusion is scored against the lambda the market maker actually plays (Delta_X), with
matching one-insider cells as the baseline, and certified with exact NashConv, the continuation
test (one insider alone re-explores) and an impulse response.

Cells (14): core rule M x history (none, price only, full) with two insiders, and the same with one
insider (baselines); market maker fixed at the competitive lambda (H3 control; none, price only);
rule S x (none, price only), two and one insider; rule A x price only, two and one insider.

Run:
  python exp4.py --list
  python exp4.py [--cells NAME ...]          all cells, or some (results merge)
  python exp4.py --continuation [--cells ...]   insider 1 alone / market maker alone re-explore
                                              (default: two-insider cells with a learning market maker)
Needs experiment0/1/2_results.json. Writes experiment4_results.json; plot with python vis4.py.
"""

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

from common import (CAP_MULT, CONV_WINDOW, DELTA, EXPLORE_END, LOOSE_BAND, N_LAM_BUCKETS, N_PRICE_BUCKETS, N_V,
                    SEEDS, SIGMA_U, WINDOW, config_key, exploration_times, njit)
from exp0 import per_v_equilibria
from exp3 import _bucket_probs, _value_iteration

N_X4, N_LAM4 = 31, 60
K_EXPLORE = 3
ALPHA_ASYNC, ALPHA_SYNC = 0.003, 0.001
MIN_CAP = 10_000_000
SEED4 = 30_000
IMPULSE_ROUNDS, IMPULSE_REPS = 25, 200
EPS_CERT = 0.0007          # certification: insider epsilon below 10% of the per-insider cartel gain
BAND4 = 2 * LOOSE_BAND     # loose rule: +-2 menu steps here = the same width as +-1 on experiment 3's grids
                           # (31 orders and 60 lambdas have half the step size of 15 and 30)
UPDATE_RULES = {"A": (False, False), "S": (True, True), "M": (False, True)}           # (insiders, market maker)
HISTORY_LEVELS = {"none": (False, True), "price": (True, False), "full": (True, True)}   # (hist, insider sees lambda)


def cells4():
    cells, k = [], 0
    def add(name, group, upd, hl, n_ins, fixed_mm=False, sync_insiders=None):
        nonlocal k
        si, sm = UPDATE_RULES[upd]
        if sync_insiders is not None:
            si = sync_insiders
        hist, ins_lam = HISTORY_LEVELS[hl]
        cells.append({"name": name, "group": group, "update_rule": upd, "history": hl, "n_ins": n_ins,
                      "hist": hist, "ins_lam": ins_lam, "sync_i": si, "sync_m": sm and not fixed_mm,
                      "fixed_mm": fixed_mm, "seed_base": SEED4 + 100 * k})
        k += 1
    for hl in ("none", "price", "full"):
        add(f"upd=M,hist={hl},n_ins=2", "core", "M", hl, 2)
    for hl in ("none", "price", "full"):
        add(f"upd=M,hist={hl},n_ins=1", "baseline", "M", hl, 1)
    for hl in ("none", "price"):
        add(f"fixed_mm,hist={hl},n_ins=2", "control", "A", hl, 2, fixed_mm=True)
    for n in (2, 1):
        for hl in ("none", "price"):
            add(f"upd=S,hist={hl},n_ins={n}", "robust_S", "S", hl, n)
    for n in (2, 1):
        add(f"upd=A,hist=price,n_ins={n}", "robust_A", "A", "price", n)
    # added 2026-11-28: with two asynchronous insiders the stale-value artifact is large (Experiment4.md,
    # "Asynchronous insiders"), so the H3 control is also run with synchronous insiders
    for hl in ("none", "price"):
        add(f"fixed_mm_sync,hist={hl},n_ins=2", "control_S", "S", hl, 2, fixed_mm=True, sync_insiders=True)
    return cells


# ---------------------------------------------------------------------------
# Kernel: one or two insiders and one market maker
# ---------------------------------------------------------------------------
@njit(cache=True)
def _tally(cnt, tag, s, a, epoch):
    if tag[s, a] != epoch:
        tag[s, a] = epoch
        cnt[s, a] = 0
    cnt[s, a] += 1


@njit(cache=True)
def _modal(G, cnt, tag, epoch):
    M = G.copy()
    for s in range(G.shape[0]):
        best, bc = -1, 0
        for a in range(cnt.shape[1]):
            if tag[s, a] == epoch and cnt[s, a] > bc:
                best, bc = a, cnt[s, a]
        if best >= 0:
            M[s] = best
    return M


@njit(cache=True)
def _insiders_learn(seed, v_grid, menu, lam_menu, sigma_u, edges, hist, ins_lam, n_ins, sync_i, sync_m,
                    learn_1, learn_2, learn_m, a_i, a_m, b_i, b_m, delta, Q1, Q2, Qm, G1, G2, Gm,
                    state0, eps0, t_explore, t_cap, conv_window, eval_T, band):
    """One run (Experiment4.md). Insiders share the state (v, last lambda bucket, last price bucket),
    the bucket left out when ins_lam is False; the market maker's state is (last lambda bucket, last
    price bucket); without history the insiders see v only and the market maker nothing. With
    n_ins = 1 the second insider is absent. Tables are updated in place; an agent with learn_* False
    plays greedily. Synchronous insider: it recovers the rest of the flow (other order + noise) as
    p / lambda - x and updates every order. Strict convergence if every learner is asynchronous,
    loose otherwise; the modal policy over the final window is returned (Experiment0.md 2.5)."""
    np.random.seed(seed)
    n_v, n_x = menu.shape
    n_lam = lam_menu.shape[0]
    nL = 5 if hist else 1
    nP = edges.shape[0] + 1 if hist else 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1
    n_si, n_sm = n_v * nLi * nP, nL * nP
    lo1, hi1, lo2, hi2, lom, him = G1.copy(), G1.copy(), G2.copy(), G2.copy(), Gm.copy(), Gm.copy()
    c1 = np.zeros((n_si, n_x), np.int64)
    t1 = np.full((n_si, n_x), -1, np.int64)
    c2 = np.zeros((n_si, n_x), np.int64)
    t2 = np.full((n_si, n_x), -1, np.int64)
    cm = np.zeros((n_sm, n_lam), np.int64)
    tm = np.full((n_sm, n_lam), -1, np.int64)
    epoch, win_start, f1, f2, fm = 0, t_explore, 0, 0, 0
    loose_start, loose_t = t_explore, -1
    lb, pb = nL // 2, nP // 2
    if state0[0] >= 0:
        vi, lb, pb = state0[0], state0[1], state0[2]
    else:
        vi = np.random.randint(n_v)
    e1, e2, em = eps0[0], eps0[1], eps0[2]
    dec_i, dec_m = np.exp(-b_i), np.exp(-b_m)
    t, lc1, lc2, lcm, converged = 0, 0, 0, 0, False
    any_sync = (sync_i and (learn_1 or learn_2)) or (sync_m and learn_m)
    while t < t_cap:
        si = (vi * nLi + (lb if ins_lam else 0)) * nP + pb
        sm = lb * nP + pb
        a1 = np.random.randint(n_x) if np.random.random() < e1 else G1[si]
        a2 = 0
        if n_ins == 2:
            a2 = np.random.randint(n_x) if np.random.random() < e2 else G2[si]
        am = np.random.randint(n_lam) if np.random.random() < em else Gm[sm]
        v, lam = v_grid[vi], lam_menu[am]
        x1 = menu[vi, a1]
        x2 = menu[vi, a2] if n_ins == 2 else 0.0
        u = np.random.normal(0.0, sigma_u)
        y = x1 + x2 + u
        p = lam * y
        vin = np.random.randint(n_v)
        lbn = am // per_lb if hist else 0
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        g10, g20, gm0 = G1[si], G2[si], Gm[sm]
        # ---- insiders
        for k in range(n_ins):
            if (k == 0 and not learn_1) or (k == 1 and not learn_2):
                continue
            Q = Q1 if k == 0 else Q2
            G = G1 if k == 0 else G2
            a = a1 if k == 0 else a2
            x = x1 if k == 0 else x2
            g = G[si]
            changed = False
            if sync_i:
                rest = y - x                          # other insider's order + noise
                for j in range(n_x):
                    xj = menu[vi, j]
                    pj = lam * (xj + rest)
                    pbj = 0
                    if hist:
                        for e in edges:
                            if pj > e:
                                pbj += 1
                    sn = (vin * nLi + (lbn if ins_lam else 0)) * nP + pbj
                    Q[si, j] += a_i * (xj * (v - pj) + delta * Q[sn, G[sn]] - Q[si, j])
                best = np.argmax(Q[si])
                if best != g:
                    G[si] = best
                    changed = True
            else:
                sn = (vin * nLi + (lbn if ins_lam else 0)) * nP + pbn
                old = Q[si, a]
                Q[si, a] = old + a_i * (x * (v - p) + delta * Q[sn, G[sn]] - old)
                if a == g:
                    if Q[si, a] < old:
                        best = np.argmax(Q[si])
                        if best != g:
                            G[si] = best
                            changed = True
                elif Q[si, a] > Q[si, g]:
                    G[si] = a
                    changed = True
            if changed:
                if k == 0:
                    lc1 = t
                else:
                    lc2 = t
        # ---- market maker
        if learn_m:
            g = Gm[sm]
            if sync_m:
                for j in range(n_lam):
                    pj = lam_menu[j] * y
                    pbj = 0
                    if hist:
                        for e in edges:
                            if pj > e:
                                pbj += 1
                    sn = ((j // per_lb) if hist else 0) * nP + pbj
                    Qm[sm, j] += a_m * (-(pj - v) ** 2 + delta * Qm[sn, Gm[sn]] - Qm[sm, j])
                best = np.argmax(Qm[sm])
                if best != g:
                    Gm[sm] = best
                    lcm = t
            else:
                sn = lbn * nP + pbn
                old = Qm[sm, am]
                Qm[sm, am] = old + a_m * (-(p - v) ** 2 + delta * Qm[sn, Gm[sn]] - old)
                if am == g:
                    if Qm[sm, am] < old:
                        best = np.argmax(Qm[sm])
                        if best != g:
                            Gm[sm] = best
                            lcm = t
                elif Qm[sm, am] > Qm[sm, g]:
                    Gm[sm] = am
                    lcm = t
        if t >= t_explore:                     # modal-policy tally over the final window
            if G1[si] != g10:
                f1 += 1
            if G2[si] != g20:
                f2 += 1
            if Gm[sm] != gm0:
                fm += 1
            _tally(c1, t1, si, G1[si], epoch)
            _tally(c2, t2, si, G2[si], epoch)
            _tally(cm, tm, sm, Gm[sm], epoch)
        t += 1
        if learn_1:
            e1 *= dec_i
        if learn_2:
            e2 *= dec_i
        if learn_m:
            em *= dec_m
        if t == t_explore:
            for q in range(n_si):
                lo1[q] = G1[q]
                hi1[q] = G1[q]
                lo2[q] = G2[q]
                hi2[q] = G2[q]
            for q in range(n_sm):
                lom[q] = Gm[q]
                him[q] = Gm[q]
            loose_start = t
        elif t > t_explore:
            if any_sync:
                lo1[si] = min(lo1[si], G1[si])
                hi1[si] = max(hi1[si], G1[si])
                lo2[si] = min(lo2[si], G2[si])
                hi2[si] = max(hi2[si], G2[si])
                lom[sm] = min(lom[sm], Gm[sm])
                him[sm] = max(him[sm], Gm[sm])
                if hi1[si] - lo1[si] > band or hi2[si] - lo2[si] > band or him[sm] - lom[sm] > band:
                    for q in range(n_si):
                        lo1[q] = G1[q]
                        hi1[q] = G1[q]
                        lo2[q] = G2[q]
                        hi2[q] = G2[q]
                    for q in range(n_sm):
                        lom[q] = Gm[q]
                        him[q] = Gm[q]
                    loose_start = t
                    epoch += 1
                    win_start, f1, f2, fm = t, 0, 0, 0
                if t - loose_start >= conv_window:
                    loose_t = t
                    break
            elif t - lc1 >= conv_window and t - lc2 >= conv_window and t - lcm >= conv_window:
                converged = True
                break
        vi, lb, pb = vin, lbn, pbn
    M1 = _modal(G1, c1, t1, epoch)
    M2 = _modal(G2, c2, t2, epoch)
    Mm = _modal(Gm, cm, tm, epoch)
    info = np.array([t - win_start, f1, f2, fm], np.int64)
    end_state = np.array([vi, lb, pb], np.int64)
    ev = _eval4(seed + 1, v_grid, menu, lam_menu, sigma_u, edges, hist, ins_lam, n_ins, G1, G2, Gm, end_state, eval_T)
    return (converged, loose_t, t, lc1, lc2, lcm, M1, M2, Mm, info, end_state) + ev


@njit(cache=True)
def _eval4(seed, v_grid, menu, lam_menu, sigma_u, edges, hist, ins_lam, n_ins, G1, G2, Gm, state0, eval_T):
    """Greedy evaluation window. Visits are counted on the insiders' full state (v, lambda bucket,
    price bucket) for NashConv."""
    np.random.seed(seed)
    n_v = menu.shape[0]
    n_lam = lam_menu.shape[0]
    nL = 5 if hist else 1
    nP = edges.shape[0] + 1 if hist else 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1
    vi, lb, pb = state0[0], state0[1], state0[2]
    ev_v = np.empty(eval_T)
    ev_x1 = np.empty(eval_T)
    ev_x2 = np.empty(eval_T)
    ev_p = np.empty(eval_T)
    ev_am = np.empty(eval_T, np.int64)
    vis_i = np.zeros(n_v * nL * nP, np.int64)
    vis_m = np.zeros(nL * nP, np.int64)
    for k in range(eval_T):
        si = (vi * nLi + (lb if ins_lam else 0)) * nP + pb
        sm = lb * nP + pb
        x1 = menu[vi, G1[si]]
        x2 = menu[vi, G2[si]] if n_ins == 2 else 0.0
        am = Gm[sm]
        p = lam_menu[am] * (x1 + x2 + np.random.normal(0.0, sigma_u))
        ev_v[k], ev_x1[k], ev_x2[k], ev_p[k], ev_am[k] = v_grid[vi], x1, x2, p, am
        vis_i[(vi * nL + lb) * nP + pb] += 1
        vis_m[sm] += 1
        pbn = 0
        if hist:
            for e in edges:
                if p > e:
                    pbn += 1
        vi, lb, pb = np.random.randint(n_v), (am // per_lb if hist else 0), pbn
    return ev_v, ev_x1, ev_x2, ev_p, ev_am, vis_i, vis_m


@njit(cache=True)
def _impulse4(seed, v_grid, menu, lam_menu, sigma_u, edges, ins_lam, G1, G2, Gm, start, n_rounds, n_reps):
    """Impulse response: in round 0 insider 1 plays its best one-round order against the frozen
    others (instead of its learned order); then everyone follows their greedy policies.
    Per-round means of lambda, sum x1*v, sum x2*v, sum v*v and both insiders' expected profits."""
    np.random.seed(seed)
    n_v, n_x = menu.shape
    n_lam = lam_menu.shape[0]
    nL, nP = 5, edges.shape[0] + 1
    per_lb = n_lam // 5
    nLi = nL if ins_lam else 1
    out = np.zeros((n_rounds + 1, 6))
    for r in range(n_reps):
        lb, pb = start[0], start[1]
        for t in range(n_rounds + 1):
            vi = np.random.randint(n_v)
            si = (vi * nLi + (lb if ins_lam else 0)) * nP + pb
            am = Gm[lb * nP + pb]
            lam = lam_menu[am]
            v = v_grid[vi]
            x2 = menu[vi, G2[si]]
            if t == 0:
                best, bp = 0, -1e18
                for j in range(n_x):
                    pr = menu[vi, j] * (v - lam * (menu[vi, j] + x2))
                    if pr > bp:
                        best, bp = j, pr
                x1 = menu[vi, best]
            else:
                x1 = menu[vi, G1[si]]
            p = lam * (x1 + x2 + np.random.normal(0.0, sigma_u))
            out[t, 0] += lam
            out[t, 1] += x1 * v
            out[t, 2] += x2 * v
            out[t, 3] += v * v
            out[t, 4] += x1 * (v - lam * (x1 + x2))
            out[t, 5] += x2 * (v - lam * (x1 + x2))
            pbn = 0
            for e in edges:
                if p > e:
                    pbn += 1
            lb, pb = am // per_lb, pbn
    return out / n_reps


# ---------------------------------------------------------------------------
# Setup and benchmarks
# ---------------------------------------------------------------------------
def load_inputs():
    here = Path(__file__)
    return (json.loads(here.with_name("experiment0_results.json").read_text()),)


def lam_benchmarks(v, menu, lam_menu):
    """For every lambda on the menu and every v: the smallest and largest total order over the two
    insiders' static equilibria (competitive), and the cartel total (joint-profit maximum)."""
    n_lam = len(lam_menu)
    comp_lo, comp_hi, cart = np.zeros((n_lam, N_V)), np.zeros((n_lam, N_V)), np.zeros((n_lam, N_V))
    for i, lam in enumerate(lam_menu):
        comp = per_v_equilibria(v, lam, menu, 2, False)
        cartel = per_v_equilibria(v, lam, menu, 2, True)
        for k in range(N_V):
            tots = [menu[k][a] + menu[k][b] for a, b in comp[k]]
            comp_lo[i, k], comp_hi[i, k] = min(tots), max(tots)
            cart[i, k] = np.mean([2 * menu[k][a] for a, _ in cartel[k]])
    return comp_lo, comp_hi, cart


def setup(bench, cell):
    cfg = bench["part_b"]["configs"][config_key(SIGMA_U, N_X4, N_LAM4)]
    v = np.array(bench["part_b"]["value_grid"])
    lam = np.array(cfg["lam_menu"])
    menu = np.array(cfg["order_multipliers"])[None, :] * cfg["kyle_slope"] * v[:, None]
    case = "two_competitive" if cell["n_ins"] == 2 else "one_insider"
    g = cfg["cases"][case]["grid"]
    hist, ins_lam = cell["hist"], cell["ins_lam"]
    delta = DELTA if hist else 0.0
    nL, nP = (N_LAM_BUCKETS, N_PRICE_BUCKETS) if hist else (1, 1)
    nLi = nL if ins_lam else 1
    a_i = ALPHA_SYNC if cell["sync_i"] else ALPHA_ASYNC
    a_m = ALPHA_SYNC if cell["sync_m"] else ALPHA_ASYNC
    b_i = exploration_times(a_i, K_EXPLORE, N_V * nLi * nP * N_X4)[0]
    b_m = exploration_times(a_m, K_EXPLORE, nL * nP * N_LAM4)[0]
    rates = [b_i] + ([] if cell["fixed_mm"] else [b_m])
    t_explore = int(np.ceil(np.log(1 / EXPLORE_END) / min(rates)))
    # starting Q-values: payoff if the other agents chose uniformly at random
    lam_bar = lam.mean()
    other = menu.mean(1)[:, None] if cell["n_ins"] == 2 else 0.0
    q0_i = menu * (v[:, None] - lam_bar * (menu + other)) / (1 - delta)
    if cell["n_ins"] == 2:
        ex2 = (2 * (menu ** 2).mean(1) + 2 * menu.mean(1) ** 2).mean()
        exv = (2 * menu.mean(1) * v).mean()
    else:
        ex2, exv = (menu ** 2).mean(), (menu * v[:, None]).mean()
    q0_m = -(lam ** 2 * (ex2 + SIGMA_U ** 2) - 2 * lam * exv + (v ** 2).mean()) / (1 - delta)
    two = cfg["cases"]["two_competitive"]["grid"]
    cart = cfg["cases"]["two_cartel"]["grid"]
    one = cfg["cases"]["one_insider"]["grid"]
    return {"cell": cell, "v": v, "menu": menu, "lam_menu": lam, "edges": np.array(g["price_bucket_edges"]),
            "delta": delta, "nL": nL, "nP": nP, "nLi": nLi, "a_i": a_i, "a_m": a_m, "b_i": b_i, "b_m": b_m,
            "t_explore": t_explore, "t_cap": max(CAP_MULT * t_explore, MIN_CAP), "q0_i": q0_i, "q0_m": q0_m,
            "fixed_lam_idx": two["lam_index"],
            "bench": {"comp_lam": two["lam"], "comp_lam_idx": two["lam_index"],
                      "comp_slope_total": 2 * two["slope_per_insider"][0],
                      "comp_profit_total": two["insider_profit_total"], "cart_profit_total": cart["insider_profit_total"],
                      "comp_info": two["info_linear"], "cart_info": cart["info_linear"],
                      "one_lam": one["lam"], "one_slope": one["slope_per_insider"][0],
                      "one_profit": one["insider_profit_total"], "one_info": one["info_linear"]}}


def fresh_tables(st):
    c = st["cell"]
    n_sm = st["nL"] * st["nP"]
    Q1 = np.repeat(st["q0_i"], st["nLi"] * st["nP"], axis=0).copy()
    Q2 = Q1.copy()
    G1 = Q1.argmax(1).astype(np.int64)
    G2 = G1.copy()
    if c["fixed_mm"]:
        Qm = np.zeros((n_sm, N_LAM4))
        Gm = np.full(n_sm, st["fixed_lam_idx"], np.int64)
    else:
        Qm = np.tile(st["q0_m"], (n_sm, 1))
        Gm = Qm.argmax(1).astype(np.int64)
    return Q1, Q2, Qm, G1, G2, Gm


def _learn(st, seed, tables, state0, eps0, learn, t_explore, t_cap):
    c = st["cell"]
    Q1, Q2, Qm, G1, G2, Gm = tables
    return _insiders_learn(seed, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["hist"], c["ins_lam"],
                           c["n_ins"], c["sync_i"], c["sync_m"], learn[0], learn[1], learn[2], st["a_i"], st["a_m"],
                           st["b_i"], st["b_m"], st["delta"], Q1, Q2, Qm, G1, G2, Gm, state0, eps0, t_explore,
                           t_cap, CONV_WINDOW, WINDOW, BAND4)


# ---------------------------------------------------------------------------
# Exact NashConv: each insider and the market maker against the others, frozen
# ---------------------------------------------------------------------------
def full_policy(st, G):
    """An insider's policy on the full state (v, lambda bucket, price bucket)."""
    if st["cell"]["hist"] and not st["cell"]["ins_lam"]:
        return np.repeat(G.reshape(N_V, 1, N_PRICE_BUCKETS), N_LAM_BUCKETS, axis=1).reshape(-1)
    return G


def nashconv4(st, G1, G2, Gm, vis_i, vis_m):
    v, menu, lam_menu, edges, delta = st["v"], st["menu"], st["lam_menu"], st["edges"], st["delta"]
    hist, n_ins = st["cell"]["hist"], st["cell"]["n_ins"]
    nL, nP = st["nL"], st["nP"]
    per_lb = N_LAM4 // N_LAM_BUCKETS
    G1 = full_policy(st, G1).reshape(N_V, nL, nP)
    G2 = full_policy(st, G2).reshape(N_V, nL, nP)
    Gm = Gm.reshape(nL, nP)
    lam_s = lam_menu[Gm]
    lbn_s = Gm // per_lb if hist else np.zeros_like(Gm)
    rows = np.arange(N_V)[:, None, None]
    x1 = menu[rows, G1]
    x2 = menu[rows, G2] if n_ins == 2 else np.zeros_like(x1)
    scale = 1 - delta if delta > 0 else 1.0
    mu_i = vis_i.reshape(N_V, nL, nP) / vis_i.sum()
    out = {}
    X = menu[:, None, None, :]
    for k, (G, xo) in enumerate(((G1, x2), (G2, x1))[:n_ins], start=1):
        R = X * (v[:, None, None, None] - lam_s[None, :, :, None] * (X + xo[..., None]))
        if hist:
            P = _bucket_probs(X + xo[..., None], lam_s[None, :, :, None], SIGMA_U, edges)
            def cont(V, P=P):
                W = V.mean(axis=0)
                return (P * W[lbn_s][None, :, :, None, :]).sum(-1)
        else:
            def cont(V):
                return np.zeros_like(R)
        gain = scale * (_value_iteration(R, cont, delta) - _value_iteration(R, cont, delta, policy=G))
        unv = gain[mu_i == 0]
        out[f"eps_ins{k}"] = float((mu_i * gain).sum())
        out[f"eps_ins{k}_all_max"] = float(gain.max())
        out[f"eps_ins{k}_unvisited_max"] = float(unv.max()) if unv.size else 0.0
    if not st["cell"]["fixed_mm"]:
        Xs = (x1 + x2)[..., None]
        lam = lam_menu[None, None, None, :]
        R_m = -(lam ** 2 * (Xs ** 2 + SIGMA_U ** 2) - 2 * lam * Xs * v[:, None, None, None] + v[:, None, None, None] ** 2).mean(0)
        lbn_j = np.arange(N_LAM4) // per_lb if hist else np.zeros(N_LAM4, int)
        P_m = _bucket_probs(Xs, lam, SIGMA_U, edges).mean(0) if hist else None
        def cont_m(V):
            return (P_m * V[lbn_j][None, None, :, :]).sum(-1) if hist else np.zeros_like(R_m)
        gain_m = scale * (_value_iteration(R_m, cont_m, delta) - _value_iteration(R_m, cont_m, delta, policy=Gm))
        mu_m = vis_m.reshape(nL, nP) / vis_m.sum()
        out["eps_mm"] = float((mu_m * gain_m).sum())
        out["eps_mm_all_max"] = float(gain_m.max())
    else:
        out["eps_mm"] = 0.0
        out["eps_mm_all_max"] = 0.0
    out["nashconv"] = sum(out[f"eps_ins{k}"] for k in range(1, n_ins + 1)) + out["eps_mm"]
    return out


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------
def outcome(st, G1, G2, Gm, ev, comp_lo, comp_hi, cart):
    ev_v, ev_x1, ev_x2, ev_p, ev_am, vis_i, vis_m = ev
    c, b, lam_menu, menu, v_grid = st["cell"], st["bench"], st["lam_menu"], st["menu"], st["v"]
    lam = lam_menu[ev_am]
    X = ev_x1 + ev_x2
    vidx = np.abs(ev_v[:, None] - v_grid[None, :]).argmin(1)
    vv = (ev_v ** 2).sum()
    ev_y = ev_p / lam
    mse_menu = ((lam_menu[:, None] * ev_y[None, :] - ev_v[None, :]) ** 2).mean(1)
    best_idx = int(mse_menu.argmin())
    out = {"lam_mean": float(lam.mean()),
           "lam_vs_comp": float(lam.mean() / (b["comp_lam"] if c["n_ins"] == 2 else b["one_lam"]) - 1),
           "lam_gap_to_best_pct": float(lam.mean() / lam_menu[best_idx] - 1),
           "slope1": float((ev_x1 * ev_v).sum() / vv), "slope2": float((ev_x2 * ev_v).sum() / vv),
           "info_linear": float(np.corrcoef(ev_v, ev_p)[0, 1] ** 2),
           "profit1": float((ev_x1 * (ev_v - lam * X)).mean()), "profit2": float((ev_x2 * (ev_v - lam * X)).mean()),
           "mse": float(((ev_p - ev_v) ** 2).mean())}
    # insider 1's gap to its own best order against the lambda played and the other insider's order
    hist, ins_lam = c["hist"], c["ins_lam"]
    if hist:
        pb_prev = (ev_p[:-1, None] > st["edges"][None, :]).sum(1)
        lb_prev = (ev_am[:-1] // (N_LAM4 // N_LAM_BUCKETS)) if ins_lam else 0 * pb_prev
        key = (vidx[1:] * N_LAM_BUCKETS + lb_prev) * N_PRICE_BUCKETS + pb_prev
        vk = key // (N_LAM_BUCKETS * N_PRICE_BUCKETS)
    else:
        key = vk = vidx[1:]
    n_key = N_V * N_LAM_BUCKETS * N_PRICE_BUCKETS
    cnt = np.maximum(np.bincount(key, minlength=n_key), 1)
    lam_bar = np.bincount(key, weights=lam[1:], minlength=n_key) / cnt
    lx2_bar = np.bincount(key, weights=lam[1:] * ev_x2[1:], minlength=n_key) / cnt
    xm = menu[vk]
    v1 = ev_v[1:]
    x_br = xm[np.arange(len(key)), (xm * (v1[:, None] - lam_bar[key][:, None] * xm - lx2_bar[key][:, None])).argmax(1)]
    out["insider1_gap_to_best_pct"] = float((ev_x1[1:] * v1).sum() / (x_br * v1).sum() - 1)
    if c["n_ins"] == 2:
        out["slope_total_vs_comp"] = float((X * ev_v).sum() / vv / b["comp_slope_total"] - 1)
        out["profit_total"] = out["profit1"] + out["profit2"]
        # Delta_X: restraint against the lambda actually played (0 competitive, 1 cartel)
        lo, hi, ca = comp_lo[ev_am, vidx], comp_hi[ev_am, vidx], cart[ev_am, vidx]
        d_lo = float(((lo - X) * ev_v).sum() / ((lo - ca) * ev_v).sum())
        d_hi = float(((hi - X) * ev_v).sum() / ((hi - ca) * ev_v).sum())
        out["delta_x"] = (d_lo + d_hi) / 2
        out["delta_x_lo"], out["delta_x_hi"] = min(d_lo, d_hi), max(d_lo, d_hi)
        mid = (lo + hi) / 2
        out["delta_x_per_shortfall"] = float((mid * ev_v).sum() / ((mid - ca) * ev_v).sum())   # r -> r * this
        # profit version against the lambda actually played (meaningful in the fixed-market-maker control too)
        pc = mid * (ev_v - lam * mid)
        pk = ca * (ev_v - lam * ca)
        out["delta_pi_lam"] = float(((X * (ev_v - lam * X)) - pc).sum() / (pk - pc).sum())
        out["delta_i"] = float((b["comp_info"] - out["info_linear"]) / (b["comp_info"] - b["cart_info"]))
        out["delta_pi"] = float((out["profit_total"] - b["comp_profit_total"]) / (b["cart_profit_total"] - b["comp_profit_total"]))
    else:
        out["rent"] = out["profit1"] / b["one_profit"] - 1
        out["slope_vs_one"] = out["slope1"] / b["one_slope"] - 1
    out.update(nashconv4(st, G1, G2, Gm, vis_i, vis_m))
    return out


def one_run(task):
    st, seed, bm = task["setup"], task["seed"], task["lam_bench"]
    c = st["cell"]
    start = time.time()
    tables = fresh_tables(st)
    eps0 = np.array([1.0, 1.0 if c["n_ins"] == 2 else 0.0, 0.0 if c["fixed_mm"] else 1.0])
    learn = (True, c["n_ins"] == 2, not c["fixed_mm"])
    r = _learn(st, seed, tables, np.array([-1, 0, 0], np.int64), eps0, learn, st["t_explore"], st["t_cap"])
    any_sync = c["sync_i"] or c["sync_m"]
    conv = bool(r[1] >= 0) if any_sync else bool(r[0])
    Q1, Q2, Qm, G1, G2, Gm = tables
    out = {"seed": seed, "converged": conv, "rounds": int(r[2]), **outcome(st, G1, G2, Gm, r[11:], *bm),
           "policy_ins1": full_policy(st, G1).tolist(), "policy_ins2": full_policy(st, G2).tolist(),
           "policy_mm": Gm.tolist()}
    M1, M2, Mm, info = r[6], r[7], r[8], r[9]
    vis_m = r[17]
    if any_sync:
        win = max(int(info[0]), 1)
        out["flips_per_100k"] = {k: float(f / win * 100_000) for k, f in zip(("ins1", "ins2", "mm"), info[1:])}
        out["modal_window_rounds"] = int(info[0])
        ev = _eval4(seed + 555, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["hist"], c["ins_lam"],
                    c["n_ins"], M1, M2, Mm, r[10].copy(), WINDOW)
        out["modal"] = outcome(st, M1, M2, Mm, ev, *bm)
        vis_m = ev[6]
    if c["hist"] and c["n_ins"] == 2:
        P1, P2, Pm = (M1, M2, Mm) if any_sync else (G1, G2, Gm)
        start_state = np.array(np.unravel_index(int(vis_m.argmax()), (st["nL"], st["nP"])), np.int64)
        ir = _impulse4(seed + 7, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["ins_lam"],
                       P1, P2, Pm, start_state, IMPULSE_ROUNDS, IMPULSE_REPS)
        out["impulse"] = {"lam": ir[:, 0].tolist(), "slope1": (ir[:, 1] / ir[:, 3]).tolist(),
                          "slope2": (ir[:, 2] / ir[:, 3]).tolist(), "profit1": ir[:, 4].tolist(),
                          "profit2": ir[:, 5].tolist()}
    if task.get("tables_out"):
        out["_tables"] = (tables, r[10], r[2])
    out["seconds"] = round(time.time() - start, 1)
    return out


CONT_VARIANTS = [
    # name, (insider 1, insider 2, market maker) learn = explore again; the others frozen
    ("insider1_alone_reexplores", (True, False, False)),
    ("mm_alone_reexplores", (False, False, True)),
]


def continuation_one(task):
    st = task["setup"]
    c = st["cell"]
    base = one_run({**task, "tables_out": True})
    tables, end_state, t_end = base.pop("_tables")
    out = {"seed": task["seed"], "converged": base["converged"], "base_run": base}
    for k, (name, learn) in enumerate(CONT_VARIANTS):
        rates = [rt for rt, l in zip((st["b_i"], st["b_i"], st["b_m"]), learn) if l]
        t_min = int(np.ceil(np.log(1 / EXPLORE_END) / min(rates)))
        tb = tuple(a.copy() for a in tables)
        r = _learn(st, task["seed"] * 10 + k + 1, tb, end_state.copy(), np.array([1.0 if l else 0.0 for l in learn]),
                   learn, t_min, max(st["t_cap"], CAP_MULT * t_min))
        any_sync = (c["sync_i"] and (learn[0] or learn[1])) or (c["sync_m"] and learn[2])
        ok = bool(r[1] >= 0) if any_sync else bool(r[0])
        res = {"converged": ok, "rounds": int(r[2]), **outcome(st, tb[3], tb[4], tb[5], r[11:], *task["lam_bench"])}
        if any_sync:
            ev = _eval4(task["seed"] * 10 + k + 555, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"],
                        c["hist"], c["ins_lam"], c["n_ins"], r[6], r[7], r[8], r[10].copy(), WINDOW)
            res["modal"] = outcome(st, r[6], r[7], r[8], ev, *task["lam_bench"])
        out[name] = res
    return out


KEYS = ["lam_vs_comp", "lam_gap_to_best_pct", "slope1", "slope2", "slope_total_vs_comp", "slope_vs_one", "rent",
        "insider1_gap_to_best_pct", "info_linear", "profit_total", "delta_x", "delta_x_lo", "delta_x_hi",
        "delta_x_per_shortfall", "delta_i", "delta_pi", "delta_pi_lam", "eps_ins1", "eps_ins2", "eps_mm", "nashconv",
        "eps_ins1_all_max", "eps_ins1_unvisited_max", "eps_mm_all_max"]


def summarize(runs):
    conv = [r for r in runs if r["converged"]]
    out = {"n_seeds": len(runs), "n_converged": len(conv), "median_rounds": float(np.median([r["rounds"] for r in runs]))}
    def stat(rows, key):
        a = np.array([float(r[key]) for r in rows if key in r])
        if not len(a):
            return None
        h = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
        return {"mean": float(a.mean()), "ci95": [float(a.mean() - h), float(a.mean() + h)]}
    for k in KEYS:
        out[k] = stat(conv, k)
    out["all_seeds"] = {k: stat([r.get("modal", r) for r in runs], k) for k in KEYS}   # incl. non-converged, separately
    mod = [r["modal"] for r in conv if "modal" in r]
    if mod:
        out["modal"] = {k: stat(mod, k) for k in KEYS}
        fl = [r["flips_per_100k"] for r in runs if "flips_per_100k" in r]
        if fl:
            out["flips_per_100k"] = {k: float(np.median([f[k] for f in fl])) for k in fl[0]}
    imp = [r["impulse"] for r in conv if "impulse" in r]
    if imp:
        out["impulse"] = {k: np.mean([i[k] for i in imp], axis=0).tolist() for k in imp[0]}
    # share of seeds whose Delta_X is above zero (the floor is added when certifying)
    dx = [r.get("modal", r).get("delta_x") for r in conv if "delta_x" in r]
    if dx:
        out["delta_x_seeds"] = [float(d) for d in dx]
    return out


def certify(res):
    """Certification (Experiment4.md, section 5) for each two-insider cell with a matching baseline."""
    cells = res.get("cells", {})
    cont = res.get("continuation", {})
    out = {}
    for name, c in cells.items():
        if c["n_ins"] != 2:
            continue
        base = cells.get(name.replace("n_ins=2", "n_ins=1")) if not c["fixed_mm"] else None
        s = c["summary"]
        use = s.get("modal", s)
        if not use.get("delta_x"):                       # no converged run: certify nothing, report all seeds
            out[name] = {"certified": False, "conditions": {"0_most_runs_converged": False},
                         "delta_x": (s["all_seeds"].get("delta_x") or {}).get("mean"), "floor": None,
                         "max_insider_eps": max((s["all_seeds"].get("eps_ins1") or {}).get("mean", 0),
                                                (s["all_seeds"].get("eps_ins2") or {}).get("mean", 0))}
            continue
        bs = base["summary"] if base else None
        bu = (bs.get("modal", bs) if bs and bs.get("insider1_gap_to_best_pct") else (bs or {}).get("all_seeds", {})) if bs else {}
        r1 = -(bu["insider1_gap_to_best_pct"]["mean"]) if bs else 0.0
        factor = use["delta_x_per_shortfall"]["mean"]
        floor = max(r1, 0.0) * factor
        dx_ci = use["delta_x"]["ci95"]
        eps = max(use["eps_ins1"]["mean"], use["eps_ins2"]["mean"])
        seeds = s.get("delta_x_seeds", [])
        cond = {"0_most_runs_converged": bool(s["n_converged"] >= s["n_seeds"] / 2),
                "1_delta_x_above_floor": bool(dx_ci[0] > floor), "2_no_profitable_deviation": bool(eps < EPS_CERT),
                "4_most_seeds": bool(np.mean([d > floor for d in seeds]) > 0.5) if seeds else False}
        ct = cont.get(name, {}).get("summary", {}).get("insider1_alone_reexplores")
        if ct:
            after = ct.get("modal", ct).get("delta_x", {}) or {}
            cond["3_holds_when_insider_reexplores"] = bool(after and after["mean"] >= 0.5 * use["delta_x"]["mean"]
                                                           and after["mean"] > floor)
        out[name] = {"delta_x": use["delta_x"]["mean"], "delta_x_ci95": dx_ci, "floor": floor,
                     "one_insider_shortfall": r1, "factor": factor, "max_insider_eps": eps,
                     "worst_state_insider_eps": use["eps_ins1_all_max"]["mean"], "conditions": cond,
                     "certified": bool(all(cond.values()) and "3_holds_when_insider_reexplores" in cond)}
    return out


def _warm_up(bench):
    for c in cells4():
        if c["name"] in ("upd=M,hist=full,n_ins=2", "upd=S,hist=none,n_ins=1", "fixed_mm,hist=price,n_ins=2"):
            st = setup(bench, c)
            tb = fresh_tables(st)
            _learn(st, 0, tb, np.array([-1, 0, 0], np.int64), np.array([1.0, 1.0, 1.0]), (True, True, True), 10, 20)
            if c["hist"]:          # the impulse response assumes history (5 x 5 bucket states)
                _impulse4(0, st["v"], st["menu"], st["lam_menu"], SIGMA_U, st["edges"], c["ins_lam"], tb[3], tb[4], tb[5],
                          np.zeros(2, np.int64), 2, 2)


def run(names=None, continuation=False, workers=None, list_only=False):
    here = Path(__file__)
    (bench,) = load_inputs()
    cells = cells4()
    chosen = [c for c in cells if not names or c["name"] in names]
    if names and len(chosen) != len(set(names)):
        raise SystemExit("Unknown cells; use --list.")
    if list_only:
        for c in cells:
            st = setup(bench, c)
            print(f"  {c['name']:26s} {c['group']:9s} insider α {st['a_i']:<6g} MM α {st['a_m']:<6g} "
                  f"exploration {st['t_explore'] / 1e6:6.1f}M, cap {st['t_cap'] / 1e6:6.1f}M")
        return
    st0 = setup(bench, cells[0])
    lam_bench = lam_benchmarks(st0["v"], st0["menu"], st0["lam_menu"])
    path = here.with_name("experiment4_results.json")
    res = json.loads(path.read_text()) if path.exists() else {}
    res["settings"] = {"alpha_async": ALPHA_ASYNC, "alpha_sync": ALPHA_SYNC, "K": K_EXPLORE, "seeds": SEEDS, "loose_band": BAND4,
                       "window": WINDOW, "min_cap": MIN_CAP, "eps_certify": EPS_CERT, "n_x": N_X4, "n_lam": N_LAM4}
    res["benchmarks"] = st0["bench"]
    _warm_up(bench)
    for c in chosen:
        if continuation and (c["n_ins"] != 2 or c["fixed_mm"]):
            continue
        st = setup(bench, c)
        tasks = [{"setup": st, "seed": s, "lam_bench": lam_bench} for s in range(c["seed_base"], c["seed_base"] + SEEDS)]
        t0 = time.time()
        with mp.get_context("fork").Pool(workers or os.cpu_count()) as pool:
            runs = pool.map(continuation_one if continuation else one_run, tasks, chunksize=1)
        if continuation:
            bases = [r.pop("base_run") for r in runs]
            res.setdefault("cells", {})[c["name"]] = {**c, "t_explore": st["t_explore"], "t_cap": st["t_cap"],
                                                     "summary": summarize(bases), "runs": bases}
            summ = {k: summarize([{**r[k], "converged": r["converged"] and r[k]["converged"]} for r in runs])
                    for k, _ in CONT_VARIANTS}
            res.setdefault("continuation", {})[c["name"]] = {"summary": summ, "runs": runs}
            print(f"\n{c['name']} continuation ({time.time() - t0:.0f} s)")
            for k, s in [("before", res["cells"][c["name"]]["summary"])] + list(summ.items()):
                u = s.get("modal", s)
                m = lambda q: (u.get(q) or {}).get("mean", float("nan"))
                print(f"  {k:26s} conv {s['n_converged']:>2d}/30  Δ_X {m('delta_x'):+.3f}  λ vs comp {m('lam_vs_comp'):+.1%}  "
                      f"eps ins {m('eps_ins1'):.4f}/{m('eps_ins2'):.4f}  eps MM {m('eps_mm'):.4f}", flush=True)
        else:
            summ = summarize(runs)
            res.setdefault("cells", {})[c["name"]] = {**c, "t_explore": st["t_explore"], "t_cap": st["t_cap"],
                                                     "summary": summ, "runs": runs}
            u = summ.get("modal", summ) if summ["n_converged"] >= 15 else summ["all_seeds"]
            m = lambda q: (u.get(q) or {}).get("mean", float("nan"))
            extra = (f"Δ_X {m('delta_x'):+.3f} [{m('delta_x_lo'):+.3f}, {m('delta_x_hi'):+.3f}]  Δ_I {m('delta_i'):+.3f}  "
                     f"Δ_π {m('delta_pi'):+.3f}  Δ_π(λ) {m('delta_pi_lam'):+.3f}" if c["n_ins"] == 2 else
                     f"rent {m('rent'):+.1%}  insider gap to own best {m('insider1_gap_to_best_pct'):+.1%}")
            print(f"  {c['name']:26s} conv {summ['n_converged']:>2d}/30  λ vs comp {m('lam_vs_comp'):+.1%}  "
                  f"MM gap {m('lam_gap_to_best_pct'):+.1%}  {extra}  eps ins {m('eps_ins1'):.4f}/{m('eps_ins2'):.4f} "
                  f"MM {m('eps_mm'):.4f}{'  (modal)' if 'modal' in summ else ''}"
                  f"{'  [ALL SEEDS: most runs hit the cap]' if summ['n_converged'] < 15 else ''}  ({time.time() - t0:.0f} s)",
                  flush=True)
        res["certification"] = certify(res)
        path.write_text(json.dumps(res, indent=1, default=lambda o: o.item()))
    if res.get("certification"):
        print("\nCertification (Experiment4.md, section 5):")
        for n, cc in res["certification"].items():
            fmt = lambda x, f: format(x, f) if x is not None else "n/a"
            print(f"  {n:26s} Δ_X {fmt(cc['delta_x'], '+.3f')} (floor {fmt(cc['floor'], '.3f')})  "
                  f"max insider ε {fmt(cc['max_insider_eps'], '.4f')}  {cc['conditions']}  "
                  f"-> {'CERTIFIED' if cc['certified'] else 'not certified'}")
    print(f"Saved {path.name}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="+")
    ap.add_argument("--continuation", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--workers", type=int)
    a = ap.parse_args()
    run(a.cells, a.continuation, a.workers, a.list)


if __name__ == "__main__":
    main()
