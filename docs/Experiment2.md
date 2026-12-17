# Experiment 2: the market maker learns alone

**Project:** When Both Sides Learn (CS598)
**Status:** Coded and run. PASS (2026-11-22): asynchronous α = 0.03, K = 30; synchronous α = 0.001, K = 3.
**Last updated:** 2026-11-22

Shared rules (agents, state, learning settings, convergence, measures, rigor) are in `Experiment0.md`, Part 2. This file covers only what is specific to experiment 2.

## In one sentence

The market maker learns its price impact λ by Q-learning while the insider stays fixed at the grid-Kyle orders. We check that it finds the competitive λ, calibrate its learning rate, and test synchronous updating for the first time.

## Why this experiment

- **The other half of the reviewer's one-learner-at-a-time step.**
- **It isolates the market maker's learning code**, including its reward −(p − v)², which is the noisiest reward in the project.
- **It is the cheapest place to test synchronous updating** (Asker, Fershtman & Pakes), before it is used in experiment 3.
- **Literature fit:** Colliard, Foucault & Lovo study Q-learning market makers whose clients do not learn. This is the Kyle version of that setup.

## Setup

| Item | Choice |
|---|---|
| Insider | Fixed at the grid-Kyle order for each v from experiment 0; never learns |
| Market maker | Tabular Q-learning, ε-greedy (shared rules, 2.4) |
| Market maker state | Last λ bucket, last price bucket (standard state with history) |
| Grid | 15 orders, 30 λ values (default) |
| Starting Q-values | Shared rule: each λ's discounted payoff if the insider picked orders uniformly at random |
| Configurations | σᵤ = 1 and 2, asynchronous; plus synchronous at σᵤ = 1 |
| Seeds | 30 per configuration |

**Built-in check:** the insider never changes, so history carries no useful information. The market maker's greedy λ should be the same in every state it visits.

## Targets (from `experiment0_results.json`)

| | σᵤ = 1 | σᵤ = 2 |
|---|---|---|
| Target λ (grid Kyle) | 0.4771 (menu point 10 of 0 to 29) | 0.2385 |
| 10% band | 0.429 to 0.525 (menu points 9 to 11) | 0.215 to 0.262 |
| Fixed insider slope | 1.0585 | 2.1170 |

The 10% band is only about ±2 menu steps, because the λ menu steps are about 5% of λ (experiment 0, finding 2). This makes experiment 2 a strict test.

## Step 1: calibrate the learning rate (runs first)

**What the pilot found** (5 seeds, market maker without history):

| Setting | Result |
|---|---|
| α = 0.15 | Settles 1 to 8 menu steps below target; 4 of 5 seeds outside 10%. Its greedy λ had stopped changing, so it counted as converged while wrong |
| α = 0.01 | All 5 seeds within 1 menu step |
| α = 0.001, same exploration | 3 of 5 seeds outside 10%: exploration ended before the Q-values settled |

**Why it is hard:** neighbouring λ values differ in expected squared error by about 0.001, while a single round's squared error varies by about 0.6. Telling neighbours apart needs a lot of averaging.

**Sweep:** α ∈ {0.03, 0.01, 0.003, 0.001} × K ∈ {3, 10, 30}, the same rule as experiment 1, with history, σᵤ = 1, asynchronous, 30 seeds each.

**Pick (bias-first rule, as in experiment 1):** the largest α at which at least 90% of seeds land within 10% of the target λ and the whole 95% confidence interval of the mean λ error lies within ±5%; then the smallest K meeting both at that α. Report every cell. Experiment 1 showed why the extra condition is needed: without it, the rule picked a cell that only just passed and failed on fresh seeds.

**Choosing α for the two-sided experiments.** Experiments 1 and 2 may pick different values. At ratio 1, experiment 3 gives both sides the same α, so use the smaller of the two calibrated values. That way neither side is pushed into the range where it is biased.

## Step 2: synchronous updating

**What it means here.** After each round the market maker knows the order flow y and the value v. It can compute what every λ′ on its menu would have earned, −(λ′y − v)², and update all of them, not just the one it played. The next state each λ′ would have led to is also known: λ′'s bucket and the bucket of the price λ′y. So the update is exact.

**Why it matters.** Asker, Fershtman & Pakes find synchronous learners price competitively, while asynchronous ones can price near monopoly. If synchronous updating changes our two-sided results, that is a finding about algorithm design, not about Kyle.

**What the pilot found.** With α = 0.15 or 0.01, the synchronous market maker's greedy λ switched 12,000 to 72,000 times per 100,000 rounds and never settled. Every action gets every round's noise, so the leading actions keep trading places. Synchronous updating therefore needs its own, smaller α.

**Plan:**
- Run a small sweep of synchronous α ∈ {0.003, 0.001, 0.0003} at σᵤ = 1. Pick the largest α at which at least 90% of seeds stay within 10%.
- Calvano's convergence rule (greedy action unchanged for 100,000 rounds) may never be met even when λ hovers in the right place. For synchronous runs only, also report a looser version: greedy λ stays within ±1 menu step for 100,000 rounds. Label it clearly as a different rule.

## What to measure

| Measure | How |
|---|---|
| λ error | Greedy λ in the states actually visited, frequency-weighted, vs. target |
| Exact hits | Share of seeds whose greedy λ is exactly menu point 10 (σᵤ = 1) |
| Market maker profit and squared error | Averages over the evaluation window |
| History ignored | Share of visited states with the same greedy λ |
| Time to converge, converged share | As in shared rules, 2.5 |
| Synchronous vs. asynchronous | Speed and accuracy, side by side |

## Pass or stop

- **Pass:** at least 90% of seeds within 10% of the target λ at both σᵤ values (asynchronous).
- **Scaling check:** the σᵤ = 2 λ should be about half the σᵤ = 1 λ (theory: λ = σᵥ/(2σᵤ)).
- **Synchronous:** not a pass condition. Its calibration result is carried into experiment 3's robustness cells, or the report says it could not be made stable.
- **Stop:** if no asynchronous α passes, do not run experiment 3. A finer λ menu is the first fix to try (experiment 0, finding 2).

## Outputs

- `experiment2_results.json`: the calibration sweeps, the main runs, and the chosen settings.
- `vis2.py` → `experiment2.png`:
  - learned λ across seeds against the target band
  - calibration sweep (asynchronous and synchronous)
  - greedy-λ switching rate over time, synchronous vs. asynchronous

## Literature used here

- Asker, Fershtman & Pakes (2022, 2024): synchronous vs. asynchronous learning.
- Colliard, Foucault & Lovo (2022): Q-learning market makers facing clients who do not learn.
- Calvano et al. (2020): Q-learning set-up and convergence rule.
- Dou, Goldstein & Ji (2025): α = 0.01 in a noisy Kyle market, consistent with the pilot.

Full references: `Experiment0.md`, Sources.

---

## Implementation notes (code: `exp2.py`, shared parts in `common.py`, plots: `vis2.py`)

| Topic | What the code does |
|---|---|
| State | Last λ bucket (6 neighbouring λ values each) × last price bucket (quintiles under grid-Kyle play) = 25 states × 30 λ values = 750 table cells. Runs start in the middle bucket of each |
| Starting Q-values | Each λ's discounted expected payoff if the insider picked orders uniformly from its menu |
| Synchronous update | Every round, every λ′ is updated with −(λ′y − v)² and its own next state (λ′'s bucket, bucket of λ′y). The λ actually played still sets the real next state |
| Synchronous exploration | K fixed at 3; only α is swept |
| Convergence, asynchronous | Strict (Calvano): after exploration is below 1%, greedy policy unchanged for 100,000 rounds |
| Convergence, synchronous | Loose: after exploration is below 1%, each state's greedy λ stays within a band of 2 menu steps (±1) for 100,000 rounds. Strict convergence is recorded too, but no synchronous run reached it (see Results). Synchronous runs stop at loose convergence, and their pass share uses it |
| λ error | Average λ actually played in the 100,000-round greedy evaluation window, vs. target |
| Exact hit | The most-played λ is exactly the target menu point |
| History | Share of visited states whose greedy λ equals the most-played λ; and the spread (largest minus smallest greedy λ across visited states, in menu steps) |
| Switching | Greedy-λ changes counted per 100,000 rounds over the whole run |
| Seeds | Asynchronous calibration 3000–3029; synchronous calibration 5000–5029; main runs 4000–4029 (σᵤ = 1), 4100–4129 (σᵤ = 2); synchronous main 6000–6029 |
| Selection | Bias-first rule for both sweeps |
| Speed | Asynchronous about 7 million rounds per second per core; synchronous about 2.4 million (it updates 30 actions per round). Full run on 2 cores: about 8 minutes of asynchronous sweep, 6 minutes of synchronous sweep, 1.5 minutes of main runs |

**Commands**

```
python exp2.py                     # everything
python exp2.py --stage calibrate    # asynchronous sweep (--alphas / --ks for part of it)
python exp2.py --stage sync         # synchronous sweep
python exp2.py --stage main         # pick settings, run main cells
python vis2.py
```

---

## Results (first run, 2026-11-22)

### Asynchronous calibration (σᵤ = 1, 30 seeds per cell)

Each entry is the mean λ error with its 95% CI, then the share of seeds within 10%.

| α | K = 3 | K = 10 | K = 30 |
|---|---|---|---|
| 0.03 | −3.1% (−5.9% to −0.4%), 30%; only 9/30 converged | −4.4% (−5.3% to −3.4%), 100% | **−3.3% (−4.8% to −1.9%), 93%** |
| 0.01 | −1.4%, 100% | −2.5%, 100% | −2.1%, 100% |
| 0.003 | −0.7%, 100% | −1.3%, 100% | −2.2%, 100% |
| 0.001 | −1.1%, 100% | −1.9%, 100% | −2.1%, 100% |
| 0.0003 | −1.9% (−2.7% to −1.2%), 100%; 60% exactly on target | not run | not run |

The α = 0.0003 row was added on 2026-11-22, after the main runs, for experiment 3's ratio-0.1 cells. It is not part of the selection.

The bias-first rule chose **α = 0.03, K = 30**. At α = 0.03, K = 10 has 100% passing, but its CI reaches −5.3%, so it fails the bias condition. K = 30 meets both conditions.

**Same weakness as experiment 1:** the chosen cell sits close to the 90% bar (93%, worst seed −12.4%). The CI condition keeps the average away from the edge but not the pass share. This time it held on fresh seeds (below).

### Synchronous calibration (σᵤ = 1, K = 3, 30 seeds per cell)

| α | Result |
|---|---|
| 0.003 | 0 of 30 settled, even loosely; every run hit the cap |
| 0.001 | 30/30 settled loosely; −1.9% (−2.4% to −1.4%), 100% pass |
| 0.0003 | 30/30 settled loosely; −1.1% (−1.5% to −0.8%), 100% pass; 90% exactly on target |

The bias-first rule chose **α = 0.001**. No synchronous run met Calvano's strict rule at any α. The greedy λ keeps swapping between neighbouring values about 1,300 times per 100,000 rounds, forever. Each round's noise hits every λ at once, so the lead between two near-equal neighbours keeps changing hands. The pilot predicted this.

### Main runs: PASS

| | Asynchronous σᵤ = 1 | Asynchronous σᵤ = 2 | Synchronous σᵤ = 1 |
|---|---|---|---|
| Seeds within 10% | 100% | 97% | 100% |
| Mean λ error (95% CI) | −2.4% (−3.5% to −1.2%) | −3.5% (−4.7% to −2.2%) | −1.4% (−1.8% to −1.0%) |
| Worst seed | −8.2% | −13.5% | −4.1% |
| Most-played λ exactly on target | 23% | 30% | 90% |
| Spread of most-played λ across seeds | −5 to +4 steps | −4 to +3 steps | −1 to 0 steps |
| Greedy λ spread across its own 25 states | 8.1 steps | 8.1 steps | 0.8 steps |
| Squared pricing error (benchmark 0.443) | 0.450 | — | 0.444 |
| Market maker profit (benchmark +0.016) | −0.006 | — | +0.003 |
| Converged | 30/30, median 5.4 million rounds | 30/30, median 5.3 million | 30/30 loosely, median 10.5 million |
| λ ratio σᵤ=2 / σᵤ=1 | 0.494 vs. target 0.500: pass | | |

### What the results show

1. **The asynchronous market maker is right on average but imprecise.**
   - Its average λ is within 2.4% of the target, but fewer than a third of seeds land on the exact menu point; the rest scatter up to 5 steps (about 25%) either side.
   - Within a single run, its λ differs by about 8 menu steps across its 25 states, even though the insider never changes and history is useless.
   - This is noise in separately learned table cells, the same effect as experiment 1's insider but stronger. A market maker whose λ depends on last round's price looks like it is reacting to the market. In experiments 3 and 4, any price-dependent λ must exceed this baseline before it counts as a response to the insider.
2. **Synchronous updating is far more precise but slower.**
   - 90% of seeds land exactly on target and the state spread is under 1 step, at a learning rate 30 times smaller, so runs take about twice as long.
   - This fits Asker, Fershtman & Pakes: synchronous learners get much closer to the competitive benchmark.
3. **The market maker's bias is small.** Its average error is −1.4% to −3.5% and shrinks only a little as α falls (−3% to −4% at α = 0.03, −1% to −2% at α ≤ 0.003), compared with the insider's −3.4% at its chosen α. Its problem is scatter, not bias.
4. **The market maker tolerates a much larger α than the insider** (0.03 vs. 0.003). A likely reason, not tested here: its penalty for being one step off is symmetric and small, so noise spreads its choices around the target rather than pushing them one way. The insider's larger orders have noisier payoffs, which pushes it consistently toward trading too little.

### Carried into experiment 3

| Item | Value | Note |
|---|---|---|
| Market maker α, K (asynchronous) | 0.03, 30 | Calibrated |
| Market maker α, K (synchronous) | 0.001, 3 | Calibrated; loose convergence rule |
| Base α at ratio 1 | 0.003 for both | Smaller of the two calibrated values (insider 0.003, market maker 0.03), per `Experiment3.md`. The market maker was also calibrated at 0.003: K = 3 gave −0.7%, 100% passing, 50% exactly on target |
| Ratio 0.1 (slow market maker) | Market maker α = 0.0003, K = 3 | Calibrated 2026-11-22: −1.9% (−2.7% to −1.2%), 100% passing, 60% exactly on target, state spread 1.6 steps, median 51 million rounds |
| Ratio 10 (slow insider) | Insider α = 0.0003, K = 3 | Calibrated 2026-11-22 (experiment 1): −0.8% (−1.0% to −0.5%), 100% passing, median 173 million rounds |
| History baselines | Market maker: 8 steps across states at α = 0.03 (2.8 steps at α = 0.001). Insider: 3.3 steps at α = 0.003 | Price-dependence in experiments 3 and 4 must exceed these |

**Done 2026-11-22:** α = 0.0003 calibrated for each side alone; both pass (table above).

**What this means for H1.** In both sweeps the slower learner is also the more accurate one. At ratio 10 the slow insider's bias is −0.8%, against −3.4% at α = 0.003. At ratio 0.1 the slow market maker lands exactly on target more often (60% against 50%) with less scatter across states (1.6 steps against 4.1). So "slower" also means "less noisy", and experiment 3's write-up must not read every effect of the ratio as an effect of speed alone. Experiment 1 and 2's single-learner numbers at each α give the baseline to subtract.

**Cost.** The slow insider (ratio 10) needs about 173 million rounds per run, which dominates experiment 3's run time.
