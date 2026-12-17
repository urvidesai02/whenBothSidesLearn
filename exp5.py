"""Experiment 5 (stretch): DQN in place of tabular Q-learning (Experiment5.md).

Both the insider and the market maker are DQN agents with the same action menus as experiment 3
(15 orders per value of v, 30 lambda values), so experiment 0's grid benchmarks apply. Inputs are
numbers, not buckets: insider (v, last lambda, last price) at "full", (v, last price) at "price only";
market maker (last lambda, last price) at both levels.

All seeds of a cell train at once as independent networks (batched matrix products), so a cell's
seeds cost about as much wall time as one. Each seed has its own weights, replay buffer, optimizer
state and random draws; the seeds never share data.

Stages:
  pilot   single learner (experiment 1 and 2 set-ups): insider alone against the market maker fixed
          at grid Kyle; market maker alone against the insider fixed at grid Kyle. A few settings;
          the first that passes is frozen (Experiment5.md: stop if the insider pilot can't get
          within 10%).
  main    both learn: "full" and "price only" (ratio 1, 15 orders), compared with experiment 3's
          tabular cells (rules A and S, block 1 confirmatory runs).

Run:   python exp5.py --stage pilot
       python exp5.py --stage main
       python vis5.py
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from common import N_LAM_BUCKETS, N_PRICE_BUCKETS, DELTA, EXPLORE_END, PASS_TOL, PASS_SHARE, WINDOW
from exp3 import exp3_setup, _outcome

torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
SEED5 = 40_000
SEEDS5 = 30

# Pilot settings, tried in this order; the first whose insider pilot passes is frozen.
PILOT_SETTINGS = [
    {"name": "h64_lr1e-3", "hidden": 64, "lr": 1e-3},
    {"name": "h64_lr3e-4", "hidden": 64, "lr": 3e-4},
    {"name": "h64_lr1e-4", "hidden": 64, "lr": 1e-4},   # added after h64_lr1e-3 failed, before h64_lr3e-4 ran
]
DQN_FIXED = {
    "batch": 64, "replay": 100_000, "train_every": 4, "tau": 0.005, "huber": 1.0,
    "rounds": 2_000_000,          # training rounds
    "explore_share": 0.5,         # epsilon = exp(-beta t) reaches 1% at this share of training
    "warmup": 5_000,              # rounds before the first update
}


# ---------------------------------------------------------------- batched networks
class BatchedQ:
    """S independent MLPs (inputs -> H -> H -> actions) trained together. The loss is summed over
    seeds, so each seed's gradient is its own; Adam is elementwise, so updates stay independent."""

    def __init__(self, S, n_in, n_out, hidden, lr, gen):
        def init(fan_in, shape):
            b = 1 / np.sqrt(fan_in)
            return (torch.rand(shape, generator=gen) * 2 - 1) * b
        H = hidden
        self.p = [init(n_in, (S, n_in, H)), init(n_in, (S, 1, H)),
                  init(H, (S, H, H)), init(H, (S, 1, H)),
                  init(H, (S, H, n_out)), init(H, (S, 1, n_out))]
        for t in self.p:
            t.requires_grad_(True)
        self.t = [t.detach().clone() for t in self.p]
        self.opt = torch.optim.Adam(self.p, lr=lr, fused=True)

    @staticmethod
    def _fwd(w, x):
        h = torch.relu(torch.baddbmm(w[1], x, w[0]))
        h = torch.relu(torch.baddbmm(w[3], h, w[2]))
        return torch.baddbmm(w[5], h, w[4])

    def q(self, x, target=False):
        if target:
            return self._fwd(self.t, x)
        return self._fwd(self.p, x)

    def greedy(self, x):
        """x: (S, n_in) -> greedy action per seed."""
        with torch.no_grad():
            return self._fwd(self.p, x[:, None, :])[:, 0, :].argmax(-1)

    def train(self, s, a, r, s2, delta, huber, tau):
        """One DQN step. Q is kept in per-round units: target (1 - delta) r + delta max Q_target(s')."""
        with torch.no_grad():
            nxt = self._fwd(self.t, s2).max(-1).values if delta > 0 else 0.0
            y = (1 - delta) * r + delta * nxt
        qa = self._fwd(self.p, s).gather(-1, a[..., None])[..., 0]
        loss = torch.nn.functional.huber_loss(qa, y, delta=huber, reduction="none").mean(1).sum()
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        with torch.no_grad():
            for t, p in zip(self.t, self.p):
                t.mul_(1 - tau).add_(p.detach(), alpha=tau)


class Replay:
    def __init__(self, S, N, n_in):
        self.s = torch.zeros(S, N, n_in)
        self.s2 = torch.zeros(S, N, n_in)
        self.a = torch.zeros(S, N, dtype=torch.long)
        self.r = torch.zeros(S, N)
        self.N, self.k, self.full = N, 0, False

    def add(self, s, a, r, s2):
        k = self.k
        self.s[:, k], self.a[:, k], self.r[:, k], self.s2[:, k] = s, a, r, s2
        self.k = (k + 1) % self.N
        self.full = self.full or self.k == 0

    def sample(self, B, gen):
        n = self.N if self.full else self.k
        idx = torch.randint(0, n, (self.s.shape[0], B), generator=gen)
        g = lambda t: torch.gather(t, 1, idx[..., None].expand(-1, -1, t.shape[2])) if t.dim() == 3 else torch.gather(t, 1, idx)
        return g(self.s), g(self.a), g(self.r), g(self.s2)


# ---------------------------------------------------------------- market
def setup(hist_level):
    bench = json.loads((HERE / "experiment0_results.json").read_text())
    exp1 = json.loads((HERE / "experiment1_results.json").read_text())
    exp2 = json.loads((HERE / "experiment2_results.json").read_text())
    cell = {"hist": True, "ins_lam": hist_level == "full", "n_x": 15, "ratio": 1.0, "sync": False,
            "explore_mult": 1}
    st = exp3_setup(bench, cell, exp1, exp2)
    g = bench["part_b"]["configs"]["sigma_u=1,n_x=15,n_lam=30"]["cases"]["one_insider"]["grid"]
    st["kyle_order_idx"] = np.array(g["order_index"][0])
    st["hist_level"] = hist_level
    st["delta"] = DELTA
    return st


class Market:
    """Vectorized over S seeds. Inputs are scaled to about unit size."""

    def __init__(self, st, S, gen):
        self.st, self.S, self.gen = st, S, gen
        self.v = torch.tensor(st["v"], dtype=torch.float32)
        self.menu = torch.tensor(st["menu"], dtype=torch.float32)
        self.lam = torch.tensor(st["lam_menu"], dtype=torch.float32)
        self.lk = float(st["target_lam"])
        self.vs = float(np.abs(st["v"]).max())
        self.ps = float(st["edges"][-1]) * 2
        self.su = float(st["sigma_u"])
        self.ins_lam = st["hist_level"] == "full"
        self.vi = torch.randint(0, len(st["v"]), (S,), generator=gen)
        self.am_last = torch.full((S,), int(st["target_lam_idx"]), dtype=torch.long)
        self.p_last = torch.zeros(S)

    def ins_input(self, vi, am_last, p_last):
        cols = [self.v[vi] / self.vs]
        if self.ins_lam:
            cols.append(self.lam[am_last] / self.lk - 1)
        cols.append(p_last / self.ps)
        return torch.stack(cols, -1)

    def mm_input(self, am_last, p_last):
        return torch.stack([self.lam[am_last] / self.lk - 1, p_last / self.ps], -1)

    @property
    def n_in_ins(self):
        return 3 if self.ins_lam else 2

    def step(self, ai, am):
        """Play one round; returns rewards and advances the state."""
        x = self.menu[self.vi, ai]
        v = self.v[self.vi]
        u = torch.randn(self.S, generator=self.gen) * self.su
        p = self.lam[am] * (x + u)
        r_i = x * (v - p)
        r_m = -(p - v) ** 2
        vi_old = self.vi
        self.vi = torch.randint(0, len(self.st["v"]), (self.S,), generator=self.gen)
        self.am_last, self.p_last = am, p
        return vi_old, x, p, r_i, r_m


def eps_greedy(greedy, n_act, eps, gen):
    S = greedy.shape[0]
    explore = torch.rand(S, generator=gen) < eps
    rnd = torch.randint(0, n_act, (S,), generator=gen)
    return torch.where(explore, rnd, greedy)


# ---------------------------------------------------------------- training
def run_cell(st, seeds, setting, learn_i=True, learn_m=True, rounds=None, log=None):
    """Train DQN agents for all seeds at once, then evaluate. Returns per-seed outcomes."""
    S = len(seeds)
    cfg = {**DQN_FIXED, **setting}
    T = rounds or cfg["rounds"]
    gen = torch.Generator().manual_seed(int(seeds[0]) * 7919 + S)
    mk = Market(st, S, gen)
    n_x, n_lam = st["menu"].shape[1], len(st["lam_menu"])
    delta = st["delta"]
    beta = np.log(1 / EXPLORE_END) / (cfg["explore_share"] * T)
    Qi = BatchedQ(S, mk.n_in_ins, n_x, cfg["hidden"], cfg["lr"], gen) if learn_i else None
    Qm = BatchedQ(S, 2, n_lam, cfg["hidden"], cfg["lr"], gen) if learn_m else None
    Ri = Replay(S, cfg["replay"], mk.n_in_ins) if learn_i else None
    Rm = Replay(S, cfg["replay"], 2) if learn_m else None
    fixed_ai = torch.tensor(st["kyle_order_idx"])
    fixed_am = torch.full((S,), int(st["target_lam_idx"]), dtype=torch.long)
    snap = None
    t0 = time.time()
    for t in range(T):
        eps = float(np.exp(-beta * t))
        si = mk.ins_input(mk.vi, mk.am_last, mk.p_last)
        sm = mk.mm_input(mk.am_last, mk.p_last)
        ai = eps_greedy(Qi.greedy(si), n_x, eps, gen) if learn_i else fixed_ai[mk.vi]
        am = eps_greedy(Qm.greedy(sm), n_lam, eps, gen) if learn_m else fixed_am
        _, _, p, r_i, r_m = mk.step(ai, am)
        if learn_i:
            Ri.add(si, ai, r_i, mk.ins_input(mk.vi, am, p))
        if learn_m:
            Rm.add(sm, am, r_m, mk.mm_input(am, p))
        if t >= cfg["warmup"] and t % cfg["train_every"] == 0:
            if learn_i:
                Qi.train(*Ri.sample(cfg["batch"], gen), delta, cfg["huber"], cfg["tau"])
            if learn_m:
                Qm.train(*Rm.sample(cfg["batch"], gen), delta, cfg["huber"], cfg["tau"])
        if t == int(0.9 * T):
            snap = project(st, mk, Qi, Qm, None)
        if log and t % 200_000 == 0 and t:
            print(f"    {log}: round {t / 1e6:.1f}M  eps {eps:.4f}  ({time.time() - t0:.0f} s)", flush=True)
    return evaluate(st, mk, Qi, Qm, fixed_ai, fixed_am, gen, snap, time.time() - t0)


# ---------------------------------------------------------------- evaluation
def _bucket_lam(am):
    return am // (30 // N_LAM_BUCKETS)


def project(st, mk, Qi, Qm, ev):
    """Greedy actions on the bucketed states (Experiment5.md: approximate NashConv). Each bucket is
    represented by the mean lambda / price observed in it during evaluation (ev), or by its middle
    value when it was not visited."""
    lam_menu, edges = st["lam_menu"], st["edges"]
    per = len(lam_menu) // N_LAM_BUCKETS
    S = mk.S
    lam_mid = np.array([lam_menu[b * per:(b + 1) * per].mean() for b in range(N_LAM_BUCKETS)])
    e = np.concatenate([[edges[0] - (edges[1] - edges[0])], edges, [edges[-1] + (edges[-1] - edges[-2])]])
    p_mid = np.array([(e[k] + e[k + 1]) / 2 for k in range(N_PRICE_BUCKETS)])
    lam_rep = np.broadcast_to(lam_mid, (S, N_LAM_BUCKETS)).copy()
    p_rep = np.broadcast_to(p_mid, (S, N_PRICE_BUCKETS)).copy()
    if ev is not None:
        for s in range(S):
            lb = _bucket_lam(ev["am_prev"][s])
            pb = (ev["p_prev"][s][:, None] > edges[None, :]).sum(1)
            for b in range(N_LAM_BUCKETS):
                m = lb == b
                if m.any():
                    lam_rep[s, b] = lam_menu[ev["am_prev"][s][m]].mean()
            for b in range(N_PRICE_BUCKETS):
                m = pb == b
                if m.any():
                    p_rep[s, b] = ev["p_prev"][s][m].mean()
    n_v = len(st["v"])
    V, L, P = np.meshgrid(np.arange(n_v), np.arange(N_LAM_BUCKETS), np.arange(N_PRICE_BUCKETS), indexing="ij")
    V, L, P = V.ravel(), L.ravel(), P.ravel()
    out = {}
    with torch.no_grad():
        if Qi is not None:
            cols = [torch.tensor(st["v"][V] / mk.vs, dtype=torch.float32).expand(S, -1)]
            if mk.ins_lam:
                cols.append(torch.tensor(lam_rep[:, L] / mk.lk - 1, dtype=torch.float32))
            cols.append(torch.tensor(p_rep[:, P] / mk.ps, dtype=torch.float32))
            out["Gi"] = Qi.q(torch.stack(cols, -1)).argmax(-1).numpy()          # (S, v*L*P)
        Lm, Pm = np.meshgrid(np.arange(N_LAM_BUCKETS), np.arange(N_PRICE_BUCKETS), indexing="ij")
        Lm, Pm = Lm.ravel(), Pm.ravel()
        if Qm is not None:
            x = torch.stack([torch.tensor(lam_rep[:, Lm] / mk.lk - 1, dtype=torch.float32),
                             torch.tensor(p_rep[:, Pm] / mk.ps, dtype=torch.float32)], -1)
            out["Gm"] = Qm.q(x).argmax(-1).numpy()                               # (S, L*P)
    return out


def evaluate(st, mk, Qi, Qm, fixed_ai, fixed_am, gen, snap, train_s):
    """Greedy play for one window with the actual networks, then measures (exp3's _outcome) using
    the bucket projection for NashConv."""
    S, T = mk.S, WINDOW
    ev = {k: np.empty((S, T)) for k in ("v", "x", "p", "p_prev")}
    ev["am"] = np.empty((S, T), np.int64)
    ev["am_prev"] = np.empty((S, T), np.int64)
    act_i = np.empty((S, T), np.int64)
    vidx = np.empty((S, T), np.int64)
    for t in range(T):
        si = mk.ins_input(mk.vi, mk.am_last, mk.p_last)
        sm = mk.mm_input(mk.am_last, mk.p_last)
        ai = Qi.greedy(si) if Qi is not None else fixed_ai[mk.vi]
        am = Qm.greedy(sm) if Qm is not None else fixed_am
        ev["am_prev"][:, t], ev["p_prev"][:, t] = mk.am_last.numpy(), mk.p_last.numpy()
        vi, x, p, _, _ = mk.step(ai, am)
        vidx[:, t], act_i[:, t] = vi.numpy(), ai.numpy()
        ev["v"][:, t], ev["x"][:, t], ev["p"][:, t], ev["am"][:, t] = st["v"][vi.numpy()], x.numpy(), p.numpy(), am.numpy()
    proj = project(st, mk, Qi, Qm, ev)
    n_v = len(st["v"])
    runs = []
    for s in range(S):
        lb = _bucket_lam(ev["am_prev"][s])
        pb = (ev["p_prev"][s][:, None] > st["edges"][None, :]).sum(1)
        key_i = (vidx[s] * N_LAM_BUCKETS + lb) * N_PRICE_BUCKETS + pb
        key_m = lb * N_PRICE_BUCKETS + pb
        vis_i = np.bincount(key_i, minlength=n_v * N_LAM_BUCKETS * N_PRICE_BUCKETS)
        vis_m = np.bincount(key_m, minlength=N_LAM_BUCKETS * N_PRICE_BUCKETS)
        Gi = proj["Gi"][s] if "Gi" in proj else np.repeat(st["kyle_order_idx"], N_LAM_BUCKETS * N_PRICE_BUCKETS)
        Gm = proj["Gm"][s] if "Gm" in proj else np.full(N_LAM_BUCKETS * N_PRICE_BUCKETS, int(st["target_lam_idx"]))
        out = _outcome(st, Gi, Gm, vis_i, vis_m, ev["v"][s], ev["x"][s], ev["p"][s], ev["am"][s])
        # how well the bucket tables describe the networks' actual play
        out["projection_agree_insider"] = float((Gi[key_i] == act_i[s]).mean())
        out["projection_agree_mm"] = float((Gm[key_m] == ev["am"][s]).mean())
        # did the greedy policy still move in the last 10% of training? (share of visited states)
        if snap:
            for k, vis, name in (("Gi", vis_i, "insider"), ("Gm", vis_m, "mm")):
                if k in snap and k in proj:
                    w = vis / vis.sum()
                    out[f"policy_moved_{name}"] = float((w * (snap[k][s] != proj[k][s])).sum())
        out["train_seconds"] = train_s
        runs.append(out)
    return runs


# ---------------------------------------------------------------- summaries
SUMMARY_KEYS = ["lam_error", "slope_error", "rent", "info_linear", "info_binned", "lam_gap_to_best_pct",
                "lam_gap_to_best_steps", "best_lam_error", "insider_gap_to_best_pct", "eps_insider", "eps_mm",
                "eps_insider_all_max", "eps_mm_all_max", "mse", "mm_profit", "linearity_r2",
                "projection_agree_insider", "projection_agree_mm", "policy_moved_insider", "policy_moved_mm",
                "model_check_insider", "model_check_mm"]


def summarize(runs):
    out = {"n_seeds": len(runs)}
    for k in SUMMARY_KEYS:
        a = np.array([r[k] for r in runs if k in r], float)
        if len(a):
            h = 1.96 * a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else 0.0
            out[k] = {"mean": float(a.mean()), "ci95": [float(a.mean() - h), float(a.mean() + h)],
                      "min": float(a.min()), "max": float(a.max())}
    return out


def tabular_reference():
    r = json.loads((HERE / "experiment3_results.json").read_text())
    ref = {}
    for upd in ("A", "S", "M"):
        for h in ("full", "price"):
            name = f"upd={upd},hist={h},ratio=1,n_x=15"
            if name in r["cells"]:
                s = r["cells"][name]["summary"]
                u = s.get("modal", s)
                ref[name] = {k: u[k] for k in SUMMARY_KEYS if k in u}
                ref[name]["n_converged"] = s.get("n_converged")
    return ref


def save(res):
    path = HERE / "experiment5_results.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old.update(res)
    path.write_text(json.dumps(old, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def pct(s, k):
    return f"{s[k]['mean']:+.1%} [{s[k]['ci95'][0]:+.1%}, {s[k]['ci95'][1]:+.1%}]" if k in s else "n/a"


# ---------------------------------------------------------------- stages
def run_pilot(agent, setting_name, seeds_n, rounds):
    """One single-learner pilot (agent = insider or mm) for one setting; saved to its own file so the
    two agents can run in parallel. --stage pilot_merge then picks the setting."""
    st = setup("full")
    setting = next(x for x in PILOT_SETTINGS if x["name"] == setting_name)
    seeds = list(range(SEED5, SEED5 + seeds_n))
    print(f"pilot {setting_name}: {agent} alone, {seeds_n} seeds, {rounds / 1e6:.1f}M rounds", flush=True)
    runs = run_cell(st, seeds, setting, learn_i=agent == "insider", learn_m=agent == "mm", rounds=rounds, log=agent)
    key = "slope_error" if agent == "insider" else "lam_error"
    share = float(np.mean([abs(r[key]) <= PASS_TOL for r in runs]))
    s = summarize(runs)
    print(f"  {key} {pct(s, key)}, seeds within 10%: {share:.0%}, "
          f"eps {s['eps_insider' if agent == 'insider' else 'eps_mm']['mean']:.4f}", flush=True)
    out = {"setting": setting, "agent": agent, "seeds": seeds, "rounds": rounds, "summary": s,
           "share_within_10pct": share, "passed": share >= PASS_SHARE, "runs": runs}
    (HERE / f"experiment5_pilot_{agent}_{setting_name}.json").write_text(json.dumps(out, default=float))


def pilot_merge():
    """Pick the first setting whose insider pilot passes (Experiment5.md); merge the pilot files."""
    tried, chosen = [], None
    for setting in PILOT_SETTINGS:
        parts = {}
        for agent in ("insider", "mm"):
            f = HERE / f"experiment5_pilot_{agent}_{setting['name']}.json"
            if f.exists():
                parts[agent] = json.loads(f.read_text())
        if len(parts) < 2:
            continue
        # Experiment5.md's stop rule is the insider pilot (experiment 1's benchmark within 10%); the
        # market maker's single-learner accuracy is reported alongside, not used to pick
        ok = parts["insider"]["passed"]
        tried.append({"setting": setting, **parts, "passed": ok, "mm_passed": parts["mm"]["passed"]})
        if ok and chosen is None:
            chosen = setting
    save({"pilot": {"fixed": DQN_FIXED, "settings_tried": tried, "chosen": chosen}})
    print("chosen:", chosen)


LEVEL_SEED = {"full": 1, "price": 2}      # each cell its own seed series


def run_main(seeds_n, levels):
    res = json.loads((HERE / "experiment5_results.json").read_text())
    chosen = res["pilot"]["chosen"]
    if chosen is None:
        raise SystemExit("pilot did not pass: Experiment5.md says stop and report")
    for h in levels:
        st = setup(h)
        base = SEED5 + 1000 * LEVEL_SEED[h]
        seeds = list(range(base, base + seeds_n))
        print(f"\nDQN, hist={h}, both learn, {seeds_n} seeds", flush=True)
        runs = run_cell(st, seeds, chosen, log=h)
        s = summarize(runs)
        cell = {"hist": h, "seeds": seeds, "setting": chosen, "summary": s, "runs": runs}
        # each cell goes to its own file, so cells can run in parallel; --stage merge combines them
        (HERE / f"experiment5_cell_{h}.json").write_text(json.dumps(cell, default=float))
        print(f"  λ vs grid Kyle {pct(s, 'lam_error')}  MM gap to own best λ {pct(s, 'lam_gap_to_best_pct')}  "
              f"slope {pct(s, 'slope_error')}  rent {pct(s, 'rent')}  eps ins {s['eps_insider']['mean']:.4f} "
              f"MM {s['eps_mm']['mean']:.4f}  agree {s['projection_agree_insider']['mean']:.2f}/"
              f"{s['projection_agree_mm']['mean']:.2f}", flush=True)


def merge_cells():
    cells = {}
    for h in LEVEL_SEED:
        f = HERE / f"experiment5_cell_{h}.json"
        if f.exists():
            cells[f"dqn,hist={h},ratio=1,n_x=15"] = json.loads(f.read_text())
    save({"cells": cells, "tabular_reference": tabular_reference()})
    print("merged:", list(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pilot", "pilot_merge", "main", "merge", "speed"], required=True)
    ap.add_argument("--agent", choices=["insider", "mm"], default="insider")
    ap.add_argument("--setting", default=PILOT_SETTINGS[0]["name"])
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--levels", nargs="+", default=["full", "price"])
    a = ap.parse_args()
    if a.stage == "speed":
        st = setup("full")
        t0 = time.time()
        run_cell(st, list(range(a.seeds or 10)), PILOT_SETTINGS[0], rounds=a.rounds or 20_000)
        print(f"{time.time() - t0:.1f} s")
    elif a.stage == "pilot":
        run_pilot(a.agent, a.setting, a.seeds or 10, a.rounds or DQN_FIXED["rounds"])
    elif a.stage == "pilot_merge":
        pilot_merge()
    elif a.stage == "merge":
        merge_cells()
    else:
        run_main(a.seeds or SEEDS5, a.levels)


if __name__ == "__main__":
    main()
