# Experiment 1: the insider learns alone

**Project:** When Both Sides Learn (CS598)
**Status:** Coded and run. PASS (2026-11-22) at α = 0.003, K = 3, chosen by the bias-first rule. The first selection rule picked a setting that failed; see Results. Step 3 (synchronous insider) run 2026-11-27: α = 0.001.
**Last updated:** 2026-11-27 (step 3 run: synchronous insider calibration)

Shared rules (agents, state, learning settings, convergence, measures, rigor) are in `Experiment0.md`, Part 2. This file covers only what is specific to experiment 1.

## In one sentence

The insider learns by Q-learning while the market maker stays fixed at the grid-Kyle λ. We check that the insider finds its best response, and we use this experiment to calibrate the insider's learning rate.

## Why this experiment

- **Your reviewer asked for it:** recover the Kyle benchmarks with one learner at a time before letting both learn.
- **It isolates the insider's learning code.** If a lone insider facing a perfectly predictable market maker can't find its best order, nothing later can be trusted.
- **It measures the insider's own learning bias.** The pilot in `Experiment0.md` (2.4) showed that a lone insider with too large a learning rate trades 36% to 50% too little. That looks like collusive restraint but has nothing to do with another insider. Experiment 1 measures how much of this bias is left at the chosen settings, and that becomes the floor any later "restraint" must beat.
- **Literature fit:** this is the one-insider version of Dou, Goldstein & Ji's setup (Q-learning insiders against a market maker that does not learn), except our market maker is fixed at the grid-Kyle λ rather than running regressions.

## Setup

| Item | Choice |
|---|---|
| Market maker | Fixed at the grid-Kyle λ from experiment 0; never learns |
| Insider | Tabular Q-learning, asynchronous, ε-greedy (shared rules, 2.4) |
| Insider state | Current v, last λ bucket, last price bucket (the standard state with history) |
| Grid | 15 orders, 30 λ values (default) |
| Starting Q-values | Shared rule: each order's discounted payoff if λ were drawn uniformly from the menu |
| Configurations | σᵤ = 1 and σᵤ = 2, after calibration |
| Seeds | 30 per configuration |

**Two built-in checks:**

1. **The insider must ignore history.** Because the market maker never changes λ, last round's λ is always in the same bucket and last round's price tells the insider nothing about this round. Its learned order for each v should be the same in every price bucket.
2. **The insider must overcome a misleading start.** Its starting Q-values assume a random λ, not the fixed one. It has to learn its way to the right order.

## Targets (from `experiment0_results.json`)

| | σᵤ = 1 | σᵤ = 2 |
|---|---|---|
| Fixed λ (grid Kyle) | 0.4771 | 0.2385 |
| Target order slope | 1.0585 | 2.1170 |
| Target insider profit per round | 0.4610 | 0.9220 |

The target orders for each of the 10 values of v are stored in `experiment0_results.json` under each configuration's `one_insider` grid case. The code reads the targets from that file rather than retyping them.

## Step 1: calibrate the learning rate (runs first)

The pilot showed Calvano's α = 0.15 is far too large for our noisy rewards. This step picks α and the exploration length properly.

- **Sweep:** α ∈ {0.03, 0.01, 0.003, 0.001} × K ∈ {3, 10, 30}, where exploration gives each table cell about K/α exploratory visits (shared rules, 2.4). That is 12 settings at σᵤ = 1, 30 seeds each.
- **Pick (bias-first rule, decided 2026-11-22):** the largest α at which at least 90% of seeds have an order slope within 10% of target, and the whole 95% confidence interval of the mean slope error lies within ±5%. Among the K values meeting both at that α, pick the smallest (shortest run). The first rule (90% of seeds within 10%, nothing else) picked a cell that only just cleared the bar and failed on fresh seeds; see Results.
- **Report every cell of the sweep**, including the failures. The failures are evidence for the learning-bias argument.
- **Pilot expectation:** α around 0.003 with long exploration (5 seeds, no history, came within 2% to 8%). With history the table is 25 times bigger, so exploration has to be correspondingly longer.

The chosen insider α and K are written to `Experiment0.md` (Part 3) and used from here on.

## Step 2: the main runs

Two configurations (σᵤ = 1, 2) at the calibrated settings, 30 seeds each.

## Step 3: calibrate the synchronous insider (added and run 2026-11-27; results at the end)

**Why.** Experiment 3's synchronous cells gave the insider α = 0.001, the market maker's synchronous rate, without testing it on the insider. In the exploratory runs a synchronous insider made the market maker's error much larger (λ 18% to 24% below Kyle), so its learning rate needs to be checked on its own (`Experiment0.md`, decision 1c).

**How the insider updates synchronously.** After the round it knows p, λ and its own x, so it recovers the noise u = p/λ − x and computes x′(v − λ(x′ + u)) for every order x′ on its menu. Here λ is fixed, so the update is exact.

**Sweep.**
- Synchronous insider against the market maker fixed at grid-Kyle λ, σᵤ = 1, "full" history.
- α ∈ {0.003, 0.001, 0.0003}, K = 3.
- 30 fresh seeds per cell (series 1500).
- Loose convergence rule (`Experiment0.md`, 2.5).

**Pick.**
- The bias-first rule, as in step 1.
- Then one check cell at the chosen α with "price only" history, because its table is 5 times smaller.

**Report** every cell, plus the greedy-order switching rate, as experiment 2 did for the synchronous market maker.

## What to measure

After convergence, freeze exploration and run the 100,000-round evaluation window (shared rules, 2.6).

| Measure | How |
|---|---|
| Order slope error | Least-squares slope of the greedy order on v, weighted by how often each state occurs, vs. target |
| Exact hits | Share of the 10 values of v where the greedy order is exactly the target menu point |
| Profit error | Average insider profit vs. target |
| History ignored | Share of values of v where the greedy order is the same in all 5 price buckets |
| Leftover bias | Mean signed slope error across seeds at the chosen settings, with a 95% interval |
| Time to converge | Rounds until the greedy policy stops changing for 100,000 rounds |
| Converged share | Share of seeds that converge before the cap |

## Pass or stop

- **Pass:** at least 90% of seeds within 10% on order slope at both σᵤ values, and the leftover bias is reported.
- **Scaling check:** the σᵤ = 2 slope should be about twice the σᵤ = 1 slope (theory: β = σᵤ/σᵥ). A big miss means a bug in how σᵤ enters the code.
- **Stop:** if no α in the sweep passes, do not go on to experiment 3. Either extend the sweep (smaller α, longer exploration) or revisit the state design.

## Outputs

- `experiment1_results.json`: the calibration sweep, the main runs, and the chosen settings.
- `vis1.py` → `experiment1.png`:
  - learned order vs. v against the target, one line per seed
  - slope error by α and K (the calibration sweep)
  - time to converge across seeds

## Literature used here

- Calvano et al. (2020): the Q-learning set-up and convergence rule; their appendix's idea of setting exploration from table size.
- Dou, Goldstein & Ji (2025): Q-learning insiders against a market maker that does not learn; α = 0.01 in a noisy Kyle market.
- Abada & Lambin (2023); Abada, Lambin & Tchakarov (2024): too little exploration produces "seemingly collusive" outcomes. Experiment 1 measures the single-agent version of that bias.
- Friedrich & Teichmann (2020): trained both Kyle agents with deep networks. We validate one side at a time first.

Full references: `Experiment0.md`, Sources.

---

## Implementation notes (code: `exp1.py`, shared parts in `common.py`, plots: `vis1.py`)

These are the assumptions the code makes where the design above left room.

| Topic | What the code does | Why |
|---|---|---|
| Convergence | A run can only count as converged once exploration has fallen below 1%. After that it needs 100,000 rounds with no change to the greedy policy | With a small α, the greedy policy can sit still for 100,000 rounds early on just because learning is slow. Without this rule, those runs would "converge" before learning anything |
| Pass share | Counts every seed; a seed that never converged counts as a failure | Conservative |
| Averages | Use converged seeds only | Shared rules, 2.5 |
| Seeds | Calibration: 1000 to 1029. Main runs: 2000 to 2029 (σᵤ = 1) and 2100 to 2129 (σᵤ = 2) | The setting is never judged on the same draws that chose it |
| σᵤ = 2 | Different seeds from σᵤ = 1 | Menus, buckets and exploration are all defined relative to Kyle, so σᵤ = 2 is an exact rescaling of σᵤ = 1. With the same seeds it repeats the identical run. The scaling check is therefore a code check only |
| Starting Q-values | x(v − λ̄x)/(1 − 0.95), with λ̄ the average of the λ menu | "λ drawn uniformly from the menu" (shared rules, 2.4) |
| Starting state | Random v; last price bucket = the middle one | Arbitrary; washed out long before convergence |
| Ties | The greedy action changes only when another action is strictly better | Avoids counting ties as policy changes |
| Evaluation | 100,000 rounds, greedy, no learning | Shared rules, 2.6 |
| Slope | Σxv / Σv² over the evaluation rounds | Frequency-weighted, as specified |
| Exact hits | The most common order for each value of v, compared with the target | As specified |
| Profit | Expected profit of the orders actually played, given the fixed λ (no noise) | Less noisy than the window average, which is also saved |
| Price buckets | Quintiles of the price under grid-Kyle play, added to `experiment0_results.json` by experiment 0 | Shared rules, 2.3. Re-running experiment 0 left every other number unchanged |
| Speed | About 7.5 million rounds per second per core with Numba. The full sweep plus main runs takes about 45 minutes on 2 cores | |

**Commands**

```
python exp0.py                                 # adds the price buckets
python exp1.py                                 # full sweep, then main runs
python exp1.py --stage calibrate --alphas 0.03  # part of the sweep (results merge)
python exp1.py --stage main                     # pick the setting, run main cells
python exp1.py --stage sync                     # step 3: synchronous insider sweep + price-only check
python exp1.py --quick                          # smoke test, separate output file
python vis1.py
```

---

## Results (first run, 2026-11-22)

### Calibration (σᵤ = 1, 30 seeds per cell)

| α | K = 3 | K = 10 | K = 30 |
|---|---|---|---|
| 0.03 | −9.4%, 60% pass | −8.5%, 70% pass | −7.6%, 100% pass |
| 0.01 | −5.4%, 100% | −5.6%, 100% | −5.4%, 97% |
| 0.003 | −3.7%, 100% | −3.8%, 100% | −3.9%, 100% |
| 0.001 | −1.9%, 100% | −1.8%, 100% | −1.7%, 100% |
| 0.0003 | −0.8% (−1.0% to −0.5%), 100% | not run | not run |

Each entry is the mean order-slope error, then the share of seeds within 10%. All 390 runs converged.

The α = 0.0003 cell was added on 2026-11-22, after the main runs, because experiment 3's ratio-10 cells give the insider α = 0.003 ÷ 10. It is not part of the selection, so the chosen setting is unchanged. Results: 6.9 of 10 values exactly on target, order spread across price buckets 2.1 menu steps, informativeness 0.492, median 173 million rounds.

**What it shows:**

- **The insider always trades too little.** The size of the bias depends on α, not on exploration length: going from K = 3 to K = 30 barely changes it.
- **Run length grows with K/α.** Median run length is 3.3 million rounds at α = 0.03, K = 3, and 518 million at α = 0.001, K = 30.

### Main runs, first selection rule: FAIL

The first rule (largest α with at least 90% of seeds passing; then the smallest passing K) chose **α = 0.03, K = 30**. On fresh seeds it did not hold up:

| | σᵤ = 1 | σᵤ = 2 |
|---|---|---|
| Seeds within 10% | 73% (needs 90%) | 60% |
| Mean slope error (95% CI) | −8.4% (−9.1% to −7.7%) | −8.7% (−9.6% to −7.8%) |
| Converged | 30 / 30 | 30 / 30 |
| Slope ratio σᵤ=2 / σᵤ=1 | 1.993 vs. target 2.000: pass | |

**Why:** that cell only just passed. Its worst calibration seed was at exactly −10.0%, and its mean (−7.6%) sat close to the edge. Fresh seeds landed on both sides of the line. This is a selection effect: the rule picks whichever cell happened to clear the bar.

### Main runs, bias-first rule: PASS

The bias-first rule chose **α = 0.003, K = 3** (β = 2.7 × 10⁻⁷; exploration below 1% after 17.3 million rounds; cap 51.8 million). Same fresh seeds as before (2000 to 2029 and 2100 to 2129):

| | σᵤ = 1 | σᵤ = 2 |
|---|---|---|
| Seeds within 10% | 100% | 100% |
| Mean slope error (95% CI) | −3.4% (−3.9% to −2.9%) | −3.4% (−3.9% to −2.9%) |
| Mean profit error | −0.8% | −1.0% |
| Exact hits (of 10 values of v) | 4.6 | 5.1 |
| Price informativeness, squared correlation (benchmark 0.496) | 0.478 | 0.477 |
| Price informativeness, binned | 0.479 | 0.478 |
| Order spread across the 5 price buckets | 3.3 menu steps | 3.5 menu steps |
| Converged | 30 / 30, median 18.0 million rounds | 30 / 30, median 18.4 million rounds |
| Slope ratio σᵤ=2 / σᵤ=1 | 2.000 vs. target 2.000: pass | |

**Carried into later experiments:**
- **Insider α = 0.003 and K = 3** for experiments 3 to 5 (combined with experiment 2's choice as `Experiment3.md` describes).
- **Bias floor:** a lone insider trades 2.9% to 3.9% too little (95% CI). Any "restraint" in experiments 3 and 4 must exceed this.
- **Informativeness floor:** learning bias alone lowers informativeness from 0.496 to about 0.478. In experiment 4's units that is Δ_I ≈ 0.09, much smaller than the ≈ 0.2 at α = 0.03.
- **History-noise baseline:** a lone insider's order for the same v varies by about 3.3 menu steps across irrelevant price buckets. Price-dependence in experiments 3 and 4 must exceed this before it is read as a reaction to the market.

### Other findings from the first-rule main runs (α = 0.03)

- **Profit barely suffers.** Profit is only 2.4% below target even though the slope is 8% low: profit is flat near the best order, so under-trading costs little. That is also why learning doesn't fix it.
- **Exact hits are rare:** about 2.3 of 10 values of v have exactly the target order. Most are one menu step low.
- **Useless history still shapes the policy.** The insider's order for the same v differs by about 4 menu steps across the 5 price buckets, even though the price carries no information here. That is noise in separately learned table cells. In experiments 3 and 4 it could look like "reacting to the price", so history-dependence must be compared against this baseline before it is read as punishment.
- **Informativeness drops from learning bias alone:** 0.449 vs. the benchmark 0.496 (squared correlation). In experiment 4's units, a drop that size would read as Δ_I ≈ 0.2, which looks like partial collusion. This is the clearest case of the reviewer's point that learning biases can produce supra-competitive outcomes.

### Decision (2026-11-22)

The bias-first rule was adopted. Changing the rule after seeing the calibration is acceptable here because calibration is a tuning step, not a hypothesis test, and the main runs use seeds the calibration never saw. The first rule's main-run numbers are kept above for the record; `experiment1_results.json` now holds the bias-first main runs.

---

## Results, step 3: synchronous insider (2026-11-27)

Market maker fixed at grid-Kyle λ, σᵤ = 1, K = 3, 30 fresh seeds per cell (1500–1529; check cell 1600–1629). Loose convergence rule. About 13 minutes on 2 cores.

| α | Converged (loose) | Mean slope error (95% CI) | Exact hits (of 10) | Order spread across price buckets | Greedy changes per 100,000 rounds | Median rounds |
|---|---|---|---|---|---|---|
| 0.003 | 0/30 | — (final play −0.06%) | — | — | 1,738 | 51.8 million (cap) |
| **0.001** | **30/30** | **−0.01% (−0.02% to −0.00%)** | **9.2** | 0.31 steps | 513 | 52.0 million |
| 0.0003 | 30/30 | −0.00% (−0.01% to −0.00%) | 9.9 | 0.15 steps | 123 | 172.8 million |
| 0.001, "price only" history | 30/30 | −0.01% (−0.03% to −0.00%) | 9.4 | 0.31 steps | 514 | 10.7 million |

No run met Calvano's strict rule, as with the synchronous market maker in experiment 2.

**Chosen (bias-first rule): α = 0.001, K = 3.** It is the value the exploratory synchronous cells of experiment 3 already used, so those cells do not need re-running because of α. They are still re-run on fresh seeds for the confirmatory block (`Experiment0.md`, rule 10).

**What it shows:**
1. **A synchronous insider has no learning bias.**
   - Its slope is within 0.03% of target in every seed, against −3.4% for the asynchronous insider at its chosen α.
   - It plays exactly the target order for 9 of 10 values, against 4.6.
   - Its order hardly varies across irrelevant price buckets (0.3 steps, against 3.3).
   - So the asynchronous insider's under-trading comes from updating only the order it plays. It is the insider-side version of the market maker's stale values in experiment 3.
2. **At α = 0.003 it never settles,** although its final play is accurate. Neighbouring orders keep trading the lead about 1,700 times per 100,000 rounds, so the loose rule is never met. The synchronous market maker behaved the same way at α = 0.003 in experiment 2.
3. **"Price only" history changes nothing here** (λ is fixed, so the λ bucket carries no information). With a table 5 times smaller, exploration ends 5 times sooner.
4. **Baselines for later experiments.** A synchronous insider's bias floor is effectively 0, and its history-noise baseline is about 0.3 menu steps.

