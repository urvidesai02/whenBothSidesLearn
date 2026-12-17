"""
Shared pieces for every experiment: settings, the Kyle market, grid menus,
exact expected outcomes, informativeness measures, learning constants and the
bias-first selection rule. Each experiment lives in its own file (exp0.py to
exp3.py) and imports what it needs from here.

Notation
  v      asset value            u      noise traders' order
  x      one insider's order    X      total insider order
  y      total order flow X+u   p      price = lam * y
"""

import numpy as np
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Settings (Experiment0.md, Part 1)
# ---------------------------------------------------------------------------
SIGMA_V = 1.0
SIGMA_U = 1.0
N_V = 10            # number of values of v (Dou et al.)
N_X = 15            # insider order menu size (Calvano et al., Dou et al.)
N_LAM = 30          # market maker lambda menu size
MARGIN = 0.10       # menu margin on each side (Calvano et al., Dou et al.)
LAM_SPAN = 2.0      # lambda menu runs from Kyle/2 to 2*Kyle
WINDOW = 100_000    # rounds per evaluation window
SEEDS = 30
N_BINS = 20         # price buckets for the binned informativeness estimator
PASS_SE = 3.0       # Part A: mean must be within this many standard errors
SD_RATIO = (0.6, 1.4)  # Part C: measured / predicted spread must fall here
N_LAM_BUCKETS = 5   # state: last lambda in 5 runs of neighbouring menu values (Experiment0.md 2.3)
N_PRICE_BUCKETS = 5  # state: last price in 5 equally likely buckets under grid-Kyle play

# Grid configurations whose benchmarks later experiments need
BENCH_CONFIGS = [
    {"sigma_u": 1.0, "n_x": 15, "n_lam": 30, "used_by": "experiments 1-3 and 5 (default)"},
    {"sigma_u": 2.0, "n_x": 15, "n_lam": 30, "used_by": "experiments 1-2 (sigma_u = 2)"},
    {"sigma_u": 1.0, "n_x": 31, "n_lam": 30, "used_by": "experiment 3 (31-point robustness)"},
    {"sigma_u": 1.0, "n_x": 31, "n_lam": 60, "used_by": "experiment 4 (two insiders)"},
]
DEFAULT = (1.0, 15, 30)   # (sigma_u, n_x, n_lam) for one-insider experiments
EXP4 = (1.0, 31, 60)      # two-insider experiment: equilibrium unique, lambdas several steps apart


def config_key(sigma_u, n_x, n_lam):
    return f"sigma_u={sigma_u:g},n_x={n_x},n_lam={n_lam}"


trapezoid = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------------------
# The market
# ---------------------------------------------------------------------------
def value_grid(sigma_v=SIGMA_V, n=N_V):
    """n equally likely values: midpoints of n equal-probability slices of N(0, sigma_v^2)."""
    k = np.arange(1, n + 1)
    return sigma_v * norm.ppf((2 * k - 1) / (2 * n))


def kyle(sigma_v, sigma_u, n_insiders=1, cartel=False):
    """Linear Kyle benchmark. Returns (lam, b): price impact and each insider's slope, x = b*v.

    One insider, or a cartel acting as one:  lam = sigma_v / (2 sigma_u),  total slope = 1/(2 lam).
    I competing insiders (Dou et al.):      lam = sqrt(I) sigma_v / ((I+1) sigma_u),  b = 1/((I+1) lam).
    """
    I = n_insiders
    if I == 1 or cartel:
        lam = sigma_v / (2 * sigma_u)
        return lam, 1 / (2 * I * lam)
    lam = np.sqrt(I) * sigma_v / ((I + 1) * sigma_u)
    return lam, 1 / ((I + 1) * lam)


def menus(sigma_v_d, sigma_u, n_x=N_X, n_lam=N_LAM):
    """Action menus (Experiment0.md, 'The action menus').

    lam menu: n_lam points from half to double the one-insider Kyle lambda.
    order menu: multiples of the Kyle order covering the insider's best response
    to every lambda on the menu, x = v/(2 lam), plus a 10% margin each side.
    Returns (lam_menu, multipliers, kyle_slope).
    """
    lam_k, b_k = kyle(sigma_v_d, sigma_u)
    lam_menu = np.linspace(lam_k / LAM_SPAN, lam_k * LAM_SPAN, n_lam)
    br_lo, br_hi = lam_k / lam_menu.max(), lam_k / lam_menu.min()   # in units of the Kyle order
    width = br_hi - br_lo
    mult = np.linspace(br_lo - MARGIN * width, br_hi + MARGIN * width, n_x)
    return lam_menu, mult, b_k


# ---------------------------------------------------------------------------
# Exact expected outcomes (no simulation) for a fixed strategy on the value grid
# ---------------------------------------------------------------------------
def bayes_informativeness(v, X, sigma_u, n_grid=20001):
    """1 - E[Var(v | p)] / Var(v), computed exactly by integrating over the order flow y.

    Price p = lam*y is a one-to-one function of y, so conditioning on p = conditioning on y.
    """
    y = np.linspace(X.min() - 10 * sigma_u, X.max() + 10 * sigma_u, n_grid)
    lik = norm.pdf((y[None, :] - X[:, None]) / sigma_u) / sigma_u     # (n_v, n_y)
    density = lik.mean(axis=0)                                          # values equally likely
    post = lik / np.maximum(lik.sum(axis=0), 1e-300)
    m1 = (post * v[:, None]).sum(axis=0)
    m2 = (post * v[:, None] ** 2).sum(axis=0)
    expected_var = trapezoid((m2 - m1 ** 2) * density, y)
    return 1 - expected_var / v.var()


def expected_outcome(v, orders, lam, sigma_u):
    """Exact expected payoffs and informativeness. orders: list of arrays, one per insider,
    giving that insider's order for each value of v (values equally likely)."""
    X = np.sum(orders, axis=0)
    E = np.mean
    cov_Xv = E(X * v) - E(X) * E(v)
    var_y = X.var() + sigma_u ** 2
    return {
        "lam": float(lam),
        "slope_per_insider": [float(E(x * v) / E(v * v)) for x in orders],
        "insider_profit_each": [float(E(x * (v - lam * X))) for x in orders],
        "insider_profit_total": float(E(X * (v - lam * X))),
        "noise_profit": float(-lam * sigma_u ** 2),
        "mm_profit": float(lam * (E(X ** 2) + sigma_u ** 2) - E(X * v)),
        "mm_squared_error": float(lam ** 2 * (E(X ** 2) + sigma_u ** 2) - 2 * lam * E(X * v) + E(v ** 2)),
        "info_linear": float(cov_Xv ** 2 / (v.var() * var_y)),        # squared correlation of v and p
        "info_bayes": float(bayes_informativeness(v, X, sigma_u)),    # 1 - E[Var(v|p)]/Var(v)
    }


def price_bucket_edges(v, X, lam, sigma_u, n_buckets=5):
    """Edges splitting the price into n equally likely buckets under the given play
    (Experiment0.md 2.3). Price p = lam (X(v) + u): a mix of normals, one per value of v."""
    from scipy.optimize import brentq
    means, sd = lam * X, lam * sigma_u
    cdf = lambda q: norm.cdf((q - means) / sd).mean()
    lo, hi = means.min() - 10 * sd, means.max() + 10 * sd
    return [float(brentq(lambda q: cdf(q) - k / n_buckets, lo, hi, xtol=1e-12))
            for k in range(1, n_buckets)]


# ---------------------------------------------------------------------------
# Measures and reporting helpers
# ---------------------------------------------------------------------------
def binned_informativeness(v, p, n_bins=N_BINS):
    """Estimate 1 - E[Var(v|p)]/Var(v): split rounds into equal-count price buckets and
    average the variance of v inside each bucket. Works for nonlinear strategies."""
    edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    n = np.bincount(idx, minlength=n_bins)
    s1 = np.bincount(idx, v, minlength=n_bins)
    s2 = np.bincount(idx, v * v, minlength=n_bins)
    within = (s2 - s1 ** 2 / np.maximum(n, 1)).sum() / len(v)
    return 1 - within / v.var()


def mark(ok):
    return "PASS" if ok else "FAIL"


def fmt_ci(ci):
    return "n/a" if not ci else f"{ci[0]:+.1%} to {ci[1]:+.1%}"


# ---------------------------------------------------------------------------
# Learning (experiments 1 onward; Experiment0.md, Part 2)
# ---------------------------------------------------------------------------
try:  # Numba makes the learning loops about 100x faster; experiment 0 runs without it
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*args, **kwargs):
        return (lambda f: f) if not args or not callable(args[0]) else args[0]

DELTA = 0.95             # discount factor with history (Calvano et al.)
CONV_WINDOW = 100_000    # greedy policy unchanged this long = converged (Calvano et al.)
EXPLORE_END = 0.01       # exploration counts as over once epsilon < 1%
CAP_MULT = 3             # hard cap = 3 x the time exploration takes to fall below 1%
PASS_TOL = 0.10          # slope within 10% of the grid benchmark
PASS_SHARE = 0.90        # at least 90% of seeds must pass
BIAS_MAX = 0.05          # bias-first rule: the whole 95% CI of the mean slope error within +-5%
LOOSE_BAND = 2           # loose convergence (synchronous runs): greedy action within +-1 menu step
MAIN_SIGMA_U = [1.0, 2.0]  # main cells of experiments 1 and 2


def exploration_times(alpha, K, cells):
    """beta = 1 / (visits per cell x cells), visits per cell = K / alpha (Experiment0.md 2.4)."""
    beta = alpha / (K * cells)
    t_explore = int(np.ceil(np.log(1 / EXPLORE_END) / beta))
    return beta, t_explore, CAP_MULT * t_explore


def bias_first(cells, alphas, ks, err_key):
    """Bias-first rule (Experiment1.md / Experiment2.md): largest alpha where >= 90% of seeds pass
    and the whole 95% CI of the mean error lies within +-5%; then the smallest K meeting both."""
    def ok(cell):
        s = cell.get("summary", {})
        ci = s.get(err_key + "_ci95")
        return s.get("pass_share", 0) >= PASS_SHARE and ci is not None and max(abs(ci[0]), abs(ci[1])) < BIAS_MAX
    for alpha in sorted(alphas, reverse=True):
        passing = [K for K in sorted(ks) if ok(cells.get(f"alpha={alpha:g},K={K}", {}))]
        if passing:
            return {"alpha": alpha, "K": passing[0], "rule": "bias-first"}
    return None
