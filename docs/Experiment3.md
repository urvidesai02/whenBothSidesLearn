# Experiment 3: both sides learn

**Project:** When Both Sides Learn (CS598)
**Status:** 16 original cells run (2026-11-22); 9 exploratory cells and the continuation test run (2026-11-27). Design revised 2026-11-27. Revised runs done 2026-11-28: confirmatory block 1, its continuation test, block 2b, all-states NashConv (results at the end).
**Last updated:** 2026-11-28 (revised runs)

Shared rules (agents, update rules, history levels, learning settings, convergence, measures, equilibrium tests, rigor) are in `Experiment0.md`, Part 2. This file covers only what is specific to experiment 3.

## In one sentence

The insider and the market maker learn at the same time. We ask whether they reach the Kyle outcome, and when they don't, which part of how they learn is responsible.

## What changed on 2026-11-27, and why

- **The original design** varied learning speed (the ratio of the two learning rates), the grid and history (yes or no). Both agents always updated asynchronously, and with history the insider always saw last round's λ.
- **What it found.** In those cells λ settled 9% to 16% below Kyle and the insider earned 5% to 15% above Kyle. Speed did not explain it.
- **Three follow-up tests** traced the low λ to three separate sources (results below):
  1. **Stale values:** the asynchronous market maker's values for λ it stopped playing go out of date.
  2. **The λ channel:** the insider reacts to last round's λ.
  3. **The insider's own learning bias.**
- **So the revised design:**
  - studies the update rule and the history level as factors (block 1);
  - separates speed from precision (block 2b);
  - makes the continuation test and the all-states NashConv standard for every cell.
- **What is kept.** The 16 original cells stay as run. The follow-up cells are labelled exploratory, and block 1 is re-run on fresh seeds (`Experiment0.md`, rule 10).

## Why this experiment

- **The core of the project.** It tests:
  - **H1:** a slower market maker lets the insider earn rents. Not supported in the original cells; re-tested in block 2b.
  - **H2:** β and λ cycle. Not supported.
  - **Q1** (stale values), **Q2** (λ channel), **Q3** (is the channel credible?), stated in `Experiment0.md`, 2.9.
- **Reviewer's request:** let both sides learn and vary their relative learning rates; benchmark the market maker against its best λ when the insider is nonlinear.
- **What is new.**
  - Friedrich & Teichmann trained both sides of Kyle with deep networks and reached Kyle.
  - Asker, Fershtman & Pakes compared update rules in price competition.
  - Here: Kyle's market with private information, tabular learners at unequal speeds, three history levels, and all four update-rule combinations. Each source of departure from Kyle is measured separately.

## Setup

| Item | Choice |
|---|---|
| Agents | Insider and market maker (version A), tabular Q-learning, ε-greedy |
| Update rule | A factor: A, S, M, I (`Experiment0.md`, 2.3) |
| History | A factor: none, price only, full (`Experiment0.md`, 2.3) |
| Learning rates | Asynchronous: 0.003 for both sides at ratio 1 (the smaller calibrated value); the slower side gets α ÷ 10 at ratios 0.1 and 10. Synchronous: 0.001 for both sides, each calibrated alone (experiment 2; experiment 1, step 3) |
| Exploration | K = 3 for both agents; β per agent from its own table size and α. The run's exploration time is the slower agent's |
| Starting Q-values | Each action's payoff if the other side picked uniformly at random |
| Seeds | 30 per cell. The revised runs use a fresh seed series (9000 onward) |

## Block 1: mechanism (new)

Ratio 1, 15 orders. Every update rule × every history level, plus two learning-rate controls.

**Cells and the names used in the exploratory runs:**

| History ↓ / update rule → | A (both asynchronous) | S (both synchronous) | M (market maker synchronous) | I (insider synchronous) |
|---|---|---|---|---|
| none | `ratio=1,n_x=15,hist=no` | `sync,hist=no` | `sync_mm_only,hist=no` | `sync_insider_only,hist=no` |
| price only | `ratio=1,n_x=15,hist=yes,insider_no_lam` | `sync,hist=yes,insider_no_lam` | `sync_mm_only,hist=yes,insider_no_lam` | not run yet |
| full | `ratio=1,n_x=15,hist=yes` | `sync,hist=yes` | `sync_mm_only,hist=yes` | `sync_insider_only,hist=yes` |

Controls: update rule A with the market maker at the synchronous α (0.001), history none and full (`async_mm_alpha_sync,hist=no/yes`). They separate the update rule from the learning rate in the A vs. M comparison.

**Exploratory results: λ vs. grid Kyle** (mean over all 30 seeds; the confirmatory re-run on fresh seeds matches within 1.5 points in every cell, see "Revised runs" at the end):

| History | A | S | M | I |
|---|---|---|---|---|
| none | −8.5% | −1.4% | −2.2% | −23.9% |
| price only | −8.4% | −1.9% | −3.5% | — |
| full | −9.6% | −25.4% | −8.0% | −17.8% |

**What each comparison answers:**

| Comparison | Holding fixed | Question |
|---|---|---|
| A vs. M | history | Stale values on the market maker's side (Q1) |
| A vs. control (A with α = 0.001) vs. M | history | How much of A vs. M is the learning rate and how much the update rule |
| full vs. price only | update rule | The λ channel (Q2) |
| price only vs. none | update rule | Does reacting to prices alone change anything? |
| I vs. A | history | Does an insider that adapts quickly and precisely make the market maker's error larger? |
| S vs. M | history | What the insider's asynchronous updating adds once the market maker has no stale values |

**How to report it** (`Experiment0.md`, rule 11):
- Give each source as a difference between cells, with its 95% interval.
- Do not add the differences into one total. The sources interact: the λ channel moves λ by 4.5 points under M and by 23.5 points under S.
- The insider's own bias is read from its gap to its own best order and from experiment 1's floor.

**Before the confirmatory re-run (all done 2026-11-28):**
- calibrate the insider's synchronous α: α = 0.001, the value the exploratory cells already used, with no measurable bias (slope error −0.01%);
- add the missing I × price-only cell;
- raise the round cap to at least 10 million rounds. In the exploratory runs, 26 of 30 runs of the M × none cell hit a 2.1 million cap; with the new cap all 30 converge.

## Block 2: learning speed

**Block 2 (as run, update rule A):** ratio (0.1, 1, 10) × grid (15, 31) × history (none, full), 12 cells.

| Ratio | Market maker α | Insider α | Question |
|---|---|---|---|
| 0.1 | α ÷ 10 | α | Slow market maker: does the insider earn excess rents? (H1) |
| 1 | α | α | Equal speeds |
| 10 | α | α ÷ 10 | Slow insider |

**Block 2b, speed without precision (new):**
- **Cells:** ratio (0.1, 10) × update rule (A, M) × history (none, full), 15 orders, 8 cells. The ratio-1 counterparts are in block 1.
- **How the slower side is slowed:** it updates on only 1 round in 10, chosen at random, at the same α as the faster side. Its ε decays per update (`Experiment0.md`, 2.4).
- **Why.** In block 2 the slower side also had a smaller α, so it was more precise. Experiments 1 and 2 showed the slower setting is also the less biased one. That confounds H1.
- **Why M as well as A.** Under M the market maker has no stale values, so H1 is tested on a market maker that can actually best-respond.

## Block 3: robustness

Slower exploration (β ÷ 4 for both agents) × history (none, full), update rule A, 2 cells, as run.

- A finding that disappears here was caused by too little exploration (Calvano et al. 2023; Abada & Lambin).
- Synchronous updating was a robustness check in the original design. It is now part of block 1.

## Standard checks on every cell

1. **Continuation test**, wherever an agent updates asynchronously (four variants, `Experiment0.md`, 2.7). Report λ, the gap to the market maker's own best λ, rent and both ε for each variant.
2. **NashConv over visited states and over all states** (below).
3. **Model checks:** the model's expected payoff of the learned play vs. the evaluation window's average (should be about 0).

## What to measure

Everything in `Experiment0.md`, 2.5 and 2.6, plus:

| Measure | How | Why |
|---|---|---|
| Rents vs. benchmark | Insider profit minus the grid-Kyle profit; net of experiment 1's bias where the cell matches | H1 |
| Market maker's gap to its own best λ | Learned λ vs. the λ on its menu with the smallest squared error against the insider's actual play | Q1; reviewer's request for a nonlinear insider |
| Insider's gap to its own best order | Its order vs. the best order on its menu against the λ actually played | Separates the insider's bias from the market maker's |
| Linearity of the insider | R² of a straight-line fit of greedy order on v | Whether Kyle's λ is the right yardstick |
| Continuation results | λ and rent after each variant | Learning artifact or best response? |
| Cycles | If not converged: period and amplitude of λ and the insider's slope | H2 |
| Time to converge | Rounds until convergence | den Boer, Meylahn & Schinkel |
| NashConv | Visited states and all states | Nash, and credible? |

## NashConv: the exact deviation check

For each agent, how much more could it earn by switching to its best strategy while the other stays as it is (Lanctot et al., 2017)? The best strategy is computed exactly, without extra learning:

1. **Freeze** both agents' learned greedy policies (no exploration).
2. **Pick one agent.** With the other frozen, it faces a fixed problem:
   - Its states are its own state set (for the insider at "full": v, last λ bucket, last price bucket).
   - Next round's v is drawn fresh from the 10 equally likely values.
   - Next round's λ bucket is whatever the frozen market maker's policy produces.
   - The chance of each next price bucket is a normal-distribution calculation. The price is λ(X + u) with u ~ N(0, σᵤ²) and known X and λ, so P(bucket) = Φ((upper edge/λ − X)/σᵤ) − Φ((lower edge/λ − X)/σᵤ).
   - Expected rewards are exact: x(v − λX) for the insider; for the market maker, −(λ²(X² + σᵤ²) − 2λXv + v²), averaged over v, which it doesn't see.
3. **Solve** that problem by value iteration with discount 0.95. That gives the best response and its value in every state.
4. **Evaluate** the learned policy with the same model.
5. **ε for that agent** = (best-response value − learned value) × (1 − 0.95), a per-round amount comparable to per-round profit.
   - **Visited states:** averaged over the states learned play visits. This is the Nash check.
   - **All states (new):** the largest per-state gain and the equal-weight average over all states. This is the credibility (subgame-perfection) check.
6. **NashConv** = ε of the insider + ε of the market maker.

**Notes:**
- **"Price only" cells.** The insider's best response is computed over the full state, so it may use the λ bucket. Its ε is therefore an upper bound; label it so.
- **Code checks.** With both agents at grid Kyle, NashConv is exactly 0. An insider trading 2 menu steps too little everywhere gets ε equal to its one-round profit loss.

## Pass or stop

Experiment 3 has no pass rule, since its results are the findings. It has these checks:

- At least half the seeds of each cell should converge, or the cell's cycles must be measured.
- **Every departure from Kyle is classified** with the table in `Experiment0.md`, 2.7: learning artifact, Nash but not credible, or equilibrium within the grid.
- **Any claim of "excess rents" or "restraint" must:**
  - exceed experiment 1's leftover bias;
  - survive the slower-exploration cells;
  - state which update rules and history levels it holds for.
- **Experiment 4 starts only after** the confirmatory block 1 is written up.

## Outputs

- `experiment3_results.json`: every cell with its greedy policies, the continuation results and both NashConv versions.
- `vis3.py` → `experiment3.png`:
  - **(new)** the mechanism grid: λ gap to Kyle, gap to the market maker's own best λ and insider rent for each update rule × history level, with 95% intervals;
  - **(new)** continuation results next to their main cells;
  - insider rents and learned λ vs. learning-rate ratio, blocks 2 and 2b side by side (H1);
  - example paths of λ and slope over time (H2);
  - NashConv by cell, visited states and all states.

## Literature used here

- Friedrich & Teichmann (2020): both sides learning, deep networks, one-shot Kyle; converge to Kyle.
- Asker, Fershtman & Pakes (2022, 2024): synchronous vs. asynchronous updating.
- Calvano et al. (2023); Abada & Lambin (2023); Abada, Lambin & Tchakarov (2024): genuine vs. spurious, and the role of exploration.
- Banchio & Mantegazza (2023): collusion without memory through correlated estimation errors.
- den Boer, Meylahn & Schinkel: timescales of learning.
- Lanctot et al. (2017): NashConv.

Full references: `Experiment0.md`, Sources.

---

## Implementation notes (code: `exp3.py`, shared parts in `common.py`, plots: `vis3.py`)

| Topic | What the code does |
|---|---|
| Learning rates | Base α = 0.003, the smaller of the two calibrated values (insider 0.003, market maker 0.03), read from `experiment1_results.json` and `experiment2_results.json`. Ratio 0.1: insider 0.003, market maker 0.0003. Ratio 10: insider 0.0003, market maker 0.003 |
| Exploration | K = 3 for both agents: the K calibrated at α = 0.003 and 0.0003 for both sides. β is set per agent from its own table size. The run's exploration time is the slower agent's; the cap is 3× that |
| Without history | Insider state = v only; market maker has one state; discount 0 (Calvano's appendix: no loss of generality without memory); starting Q-values use the same discount |
| Synchronous updating | Set per agent (`sync_i`, `sync_m`, added 2026-11-27). A synchronous insider holds the market maker's λ and the noise u fixed (it recovers u = p/λ − x after the round); a synchronous market maker holds the insider's order fixed. Both use α = 0.001. Each side's synchronous rate is calibrated alone (experiment 2; experiment 1, step 3, done 2026-11-27) |
| Slower exploration | β ÷ 4 for both agents (4× the exploratory visits per cell) |
| Convergence | Both asynchronous: strict, for both agents together. Either agent synchronous: loose, as in experiment 2 (every state's greedy action within ±1 menu step for 100,000 rounds), for both agents together. Cap: 3× the slower agent's exploration (to become at least 10 million rounds) |
| "Price only" history | Option `ins_lam` (added 2026-11-27): the insider's state leaves out the λ bucket. Its table shrinks 5×, so its exploration is 5× shorter. For NashConv its policy is copied across λ buckets |
| Seeds | 7000 + 100 × the cell's position in the fixed list (`--list` shows the order; the 9 exploratory cells follow the original 16), so each cell's seeds never change. The confirmatory re-run will use a new series |
| λ, slope, rent | From the 100,000-round greedy evaluation window. Rent = expected insider profit of the orders played at the λ played (noise removed), vs. the grid-Kyle profit |
| Informativeness | Squared correlation and the 20-bucket estimate, as in experiment 0 |
| Linearity | R² of the insider's order on v |
| Nonlinear-insider benchmark | The λ on the menu with the smallest squared pricing error for the insider's actual play in the evaluation window; reported as the learned λ's gap to it (% and menu steps) |
| History baselines | The insider's order spread across the price states it visits (per v) and the market maker's λ spread across its visited states, to compare with experiments 1 and 2 |
| Net of single-learner bias | Only for cells matching experiments 1 and 2 (15 orders, history, asynchronous, normal exploration): slope, rent and λ minus the single-learner errors at the same α and K |
| NashConv | Exactly as specified above, by value iteration on the known model, weighted by the states visited in the evaluation window |
| Model checks | The model's expected payoff of the learned play vs. the evaluation window's average (should be about 0) |
| Cycles | For runs that never converge: from per-100,000-round averages of λ and the insider's slope over the last 50 blocks after exploration, the size of the swings (standard deviation, % of the mean) and the dominant period (Fourier peak) |
| Paths | The first 3 seeds of each cell keep their λ and slope paths for plotting |

**Checks on the NashConv code:**
- With both agents playing the grid-Kyle equilibrium, NashConv is exactly 0, with and without history, on both grids.
- An insider trading 2 menu steps too little everywhere gets ε equal to its one-round profit loss, as it should.
- In the test runs below, the model checks are within ±0.001 of the simulated payoffs.

**Run time.** About 5.8 million rounds per second per core. Exploration alone, for the 30 seeds of each cell:

| Cell | Exploration time |
|---|---|
| Ratio 10, 31 orders, history | 357 million rounds |
| Ratio 10, 15 orders, history | 173 million rounds |
| Slow exploration, history | 69 million rounds |
| Synchronous, history | 52 million rounds, and each round costs about 3× as much |
| Every other cell with history | 17 to 36 million rounds |
| Cells without history | 0.7 to 14 million rounds |

The full experiment needs at least about 45 minutes on 2 cores. Runs that hit the cap could take it to roughly 2 hours. Run it in pieces with `--cells`; results merge.

**Commands**

```
python exp3.py --list                         # cells, learning rates, run lengths
python exp3.py --cells ratio=1,n_x=15,hist=yes ...
python exp3.py                               # all 25 cells (16 original + 9 exploratory)
python exp3.py --quick                        # smoke test, separate output file
python exp3.py --continuation                 # continuation test (default: ratio 1, 15 orders, history yes and no)
python vis3.py                                     # works on partial results
```

---

## Results (full run, 2026-11-22)

All 16 cells, 30 seeds each; about 40 minutes on 2 cores. 473 of 480 runs converged. Means are over converged seeds; 95% CIs in brackets where they matter. The model checks (the model's expected payoff of the learned play vs. the simulated average) are within ±0.001 in every cell.

### All cells

| Cell | Converged | λ vs. Kyle | Insider slope | Insider rent | Informativeness (0.496) | Market maker profit (Kyle +0.016) | ε insider | ε market maker | NashConv |
|---|---|---|---|---|---|---|---|---|---|
| ratio 0.1, 15, history | 30/30 | −9.3% | −2.8% | +5.5% (+2.8 to +8.3) | 0.470 | −0.054 | 0.028 | 0.004 | 0.032 |
| ratio 0.1, 15, no history | 30/30 | −1.9% | −11.7% | −0.9% (−2.6 to +0.8) | 0.432 | +0.012 | 0.014 | 0.001 | 0.015 |
| ratio 0.1, 31, history | 30/30 | −13.0% | +8.8% | +13.5% | 0.538 | −0.108 | 0.010 | 0.008 | 0.018 |
| ratio 0.1, 31, no history | 30/30 | −7.5% | −6.9% | +5.1% | 0.464 | −0.043 | 0.015 | 0.002 | 0.018 |
| ratio 1, 15, history | 30/30 | −9.6% | +6.5% | +9.6% (+8.6 to +10.6) | 0.520 | −0.074 | 0.007 | 0.006 | 0.013 |
| ratio 1, 15, no history | 26/30 | −9.8% | −4.3% | +7.3% (+3.5 to +11.2) | 0.469 | −0.064 | 0.022 | 0.006 | 0.027 |
| ratio 1, 31, history | 30/30 | −10.3% | +4.9% | +10.5% | 0.521 | −0.082 | 0.010 | 0.006 | 0.016 |
| ratio 1, 31, no history | 29/30 | −16.1% | −1.3% | +14.9% | 0.492 | −0.129 | 0.026 | 0.010 | 0.036 |
| ratio 10, 15, history | 30/30 | −12.8% | +12.4% | +14.7% (+13.6 to +15.8) | 0.550 | −0.113 | 0.003 | 0.007 | 0.010 |
| ratio 10, 15, no history | 30/30 | −8.6% | +4.0% | +8.7% | 0.513 | −0.065 | 0.005 | 0.003 | 0.008 |
| ratio 10, 31, history | 30/30 | −13.0% | +11.2% | +14.9% | 0.554 | −0.114 | 0.003 | 0.007 | 0.010 |
| ratio 10, 31, no history | 30/30 | −9.5% | +1.8% | +9.1% | 0.510 | −0.071 | 0.009 | 0.004 | 0.013 |
| slower exploration, history | 30/30 | −15.4% | +14.9% | +17.5% (+16.6 to +18.4) | 0.557 | −0.138 | 0.007 | 0.015 | 0.021 |
| slower exploration, no history | 30/30 | −11.2% | +1.6% | +10.5% | 0.498 | −0.086 | 0.014 | 0.006 | 0.019 |
| synchronous, history | 30/30 | −25.4% | +34.7% | +33.8% (+33.6 to +34.0) | 0.641 | −0.261 | 0.0001 | 0.0000 | 0.0001 |
| synchronous, no history | 28/30 | −1.3% | +0.0% | +1.2% (+0.1 to +2.2) | 0.496 | +0.005 | 0.0000 | 0.0002 | 0.0002 |

How to read the columns:
- **ε** is the per-round gain an agent could get by switching to its best response. Compare it with per-round insider profit (≈ 0.46) and the market maker's squared error (≈ 0.44).
- **Net of single-learner bias** (15 orders, history; insider slope / rent / λ, in percentage points):

| Ratio | Slope | Rent | λ |
|---|---|---|---|
| 0.1 | +0.9 | +6.4 | −7.3 |
| 1 | +10.2 | +10.5 | −8.8 |
| 10 | +13.2 | +15.0 | −12.1 |

### Main finding: two learners settle below the Kyle λ

- **The market maker underprices.** Its λ is below the grid-Kyle λ in all 16 cells. In every asynchronous cell with history it settles 9% to 16% below. Alone, at the same learning rates, it was within 2% (experiment 2).
- **The insider gains.** Its profit is 5% to 15% above Kyle with history, and 6 to 15 percentage points above its single-learner bias.
- **The market maker loses money:** −0.05 to −0.14 per round against Kyle's +0.016.
- **Prices become more informative, not less** (0.47 to 0.56 against 0.496), because the insider trades more aggressively against a cheap λ.

### H1 (a slow market maker lets the insider earn excess rents): not supported

- **Rents rise with the ratio, the opposite of H1.** With history and 15 orders: +5.5% at ratio 0.1 (slow market maker), +9.6% at ratio 1, +14.7% at ratio 10 (slow insider). The pattern is weaker and not monotone in the other three ratio sets (31 orders; no history).
- **Caveat:** in both calibrations the slower learner was also the more precise one (`Experiment2.md`). At ratio 10 the slow insider is a precise insider facing a faster, noisier market maker. The result says "precision matters more than speed here" as much as anything about speed.

### H2 (both learning makes β and λ cycle): not supported

- **Runs settle; they don't cycle.** 473 of 480 runs met the convergence rule, and every cell with history converged 30/30.
- **The 7 runs that didn't converge** (all without history) show small swings: λ moves by at most 4% of its mean.
- **The example path (panel d)** shows λ dropping below target within the first 2 million rounds and then locking in.

### Is it an equilibrium? Mostly close, never exact (asynchronous)

- **With history, NashConv is 0.010 to 0.032.** Each side could gain about 0.5% to 6% of its per-round payoff by switching. The slow-insider cells come closest (insider ε 0.003, under 1% of its profit).
- **Without history, the insider could gain more** (up to about 5% of profit). In the static game these outcomes are learning bias, not equilibria.

### Robustness

- **Slower exploration makes the effect bigger, not smaller:** rent +17.5% against +9.6%, λ −15.4% against −9.6%. So this is not the "too little exploration" artifact of Abada & Lambin. More exploration pushes further in the same direction.
- **Synchronous updating without history reaches Kyle:** λ −1.3%, rent +1.2%, NashConv 0.0002. That matches Asker, Fershtman & Pakes: synchronous learners reach the competitive outcome in the static game. It also suggests that the asynchronous underpricing without history is a learning bias.
- **Synchronous updating with history reaches a very different outcome, exactly, in all 30 seeds:**
  - λ 25.4% below Kyle (menu point 0.356), insider slope +35%, rent +34%.
  - NashConv 0.0001, so it is an equilibrium of the learned strategies.

### What sustains the synchronous low-λ equilibrium

A diagnostic re-run of one seed (8400) shows the mechanism:

- **The market maker plays λ = 0.356 in every state.**
- **The insider's order depends on the market maker's last λ.** After λ in the lowest bucket (the only one ever visited) it trades 1.33× the Kyle slope. After any higher λ it trades about 1.0× Kyle.
- **That makes raising λ a bad trade for the market maker.** Its objective is squared pricing error, not profit, and an aggressive insider makes order flow more informative. By hand: deviating to its one-round best λ (0.452) cuts this round's error by about 0.03, but next round the insider trades at the Kyle slope and the error rises by about 0.12. Even discounted, the loss outweighs the gain.

**Two caveats come with this:**

1. **The threat is not credible.** After a high λ the market maker returns to 0.356 regardless, so the insider's best reply in those states would also be to trade aggressively. It trades at Kyle there only because those states are never visited after learning. NashConv weights states by how often they are visited, so it checks Nash equilibrium, not subgame perfection. *(Measured on fresh seeds on 2026-11-28 with the all-states NashConv: the insider's gain in the worst unvisited state is 0.0058 per round, small but not zero. See "Revised runs".)*
2. **It depends on the market maker's objective.** A squared-error market maker will pay (here −0.26 per round) for more informative order flow. A profit-seeking market maker would not. That makes version B (competing market makers who earn y(p − v)) the key test of whether underpricing survives.

### History baselines

- **The insider's order spread across price states** with history is 3 to 10 menu steps (larger on the 31-order grid), against 3.3 alone at α = 0.003.
- **The market maker's spread** is about 3 steps, against 4.1 alone.

Neither is clearly larger than its single-learner baseline. So apart from the synchronous mechanism above, the asynchronous runs give no evidence of agents reacting to the price in a structured way.

### Limitations to state in the report

1. **NashConv checks equilibrium only in visited states.** *(Done 2026-11-28 for the revised cells: all-states NashConv and stored policies. See "Revised runs".)*
2. **The market maker's objective is squared error (version A),** which explains its willingness to lose money.
3. **Slower means more precise,** which confounds the ratio comparison.
4. **The insider's synchronous α (0.001) was not calibrated on its own** at the time; since calibrated (experiment 1, step 3, 2026-11-27), with no measurable bias.
5. **Results hold within this grid.** The λ menu step is about 5% of λ, so the synchronous −25.4% is exactly 5 menu steps.

---

## Continuation test (2026-11-27)

**Question.** Is the low λ an equilibrium of two learners, or a leftover from how they learned?

**Method.** For each seed of the cell, re-run the original run exactly (same seed; all 30 reproduce the stored λ to machine precision), keep both learned Q-tables, then continue in four ways:

| Variant | Insider | Market maker |
|---|---|---|
| Control | keeps learning, no new exploration | keeps learning, no new exploration |
| MM re-explores | frozen at its greedy policy | explores again from ε = 1, at its original exploration speed |
| Insider re-explores | explores again from ε = 1 | frozen |
| Both learn, MM re-explores | keeps learning, no new exploration | explores again from ε = 1 |

Each continuation must run at least one full exploration of the agent that restarts (for the control, as long as a market-maker restart); then the same convergence rule and 100,000-round evaluation as the main run. Code: `run_continuation` in `exp3.py`; results under `continuation` in `experiment3_results.json`.

### Results: ratio 1, 15 orders, history (30/30 converged in every variant)

| Variant | λ vs. Kyle | λ vs. MM's own best λ | Insider slope | Insider rent | ε MM | ε insider |
|---|---|---|---|---|---|---|
| Before (main run) | −9.6% | −6.8% | +6.5% | +9.6% | 0.0058 | 0.0067 |
| Control | −10.2% | −6.2% | +6.6% | +10.2% | 0.0060 | 0.0087 |
| **MM re-explores** | **−2.7%** | **+1.1%** | +6.9% | **+0.4%** | **0.0013** | 0.0121 |
| Insider re-explores | −9.6% | −7.3% | +7.3% | +10.4% | 0.0063 | 0.0038 |
| Both learn, MM re-explores | −10.1% | −5.8% | +2.9% | +9.0% | 0.0076 | 0.0157 |

### Results: ratio 1, 15 orders, no history

| Variant | Converged | λ vs. Kyle | λ vs. own best | Insider slope | Rent | ε MM |
|---|---|---|---|---|---|---|
| Before | 26/30 | −9.8% | −6.7% | −4.3% | +7.3% | 0.0056 |
| Control | 26/30 | −8.8% | −5.3% | −3.9% | +6.5% | 0.0045 |
| MM re-explores | 26/30 | −5.3% | −2.0% | −4.3% | +2.6% | 0.0016 |
| Insider re-explores | 16/30 | −7.6% | −5.5% | +1.7% | +7.8% | 0.0033 |
| Both learn, MM re-explores | 26/30 | −7.0% | −2.8% | −15.6% | +1.5% | 0.0020 |

Means over converged seeds; means over all seeds differ by at most 1.3 points of λ.

### Diagnostic: the market maker's Q-values (no-history cell, 30 seeds)

Without history the market maker has one state and δ = 0, so the true value of every λ against the insider's final orders is exact.

- In 19 of 30 seeds the greedy λ is below the best λ (mean gap −1.0 steps).
- The Q-value of the greedy λ is accurate: learned minus true = +0.001.
- The Q-value of the best λ is far too low: learned minus true = −0.11, about 20 times the true difference between the two λ values (0.005).

### What the test shows

1. **The low λ is not an equilibrium.** Against a frozen insider, the market maker moves to its best λ (gap +1.1%), its ε falls from 0.006 to 0.001, and the insider's rent disappears (+9.6% → +0.4%). The rents in the main runs come entirely from the market maker not best-responding.
2. **Running longer does not fix it** (control): nothing changes without new exploration.
3. **The cause is stale Q-values of λ values the market maker no longer plays.** It only updates the λ it plays (asynchronous updating). The better λ was last updated while the insider behaved differently, and its value is badly underestimated, so it is never tried again. This is the lock-in Asker, Fershtman & Pakes describe for asynchronous learners. It is consistent with synchronous updating without history reaching Kyle.
4. **Re-exploring once is not enough while the insider keeps learning.** In the last variant the insider adapts to the market maker's random λ during its re-exploration (slope +6.5% → +2.9%), then the market maker is again left with values learned against an insider that has since moved. λ returns to −10%. So the effect is a property of two agents learning at the same time, not only of the original exploration phase.
5. **Why the error points downward (plausible, not yet tested).** The market maker's best λ is highest when the insider trades exactly the Kyle slope, and lower when the insider trades more, trades less, or varies its orders. A learning insider is almost never at the Kyle slope, so values learned while it moves make higher λ look worse than they are. The starting Q-values (computed against a uniformly random insider) favour a λ 14% below grid Kyle, for the same reason.
6. **The insider is close to its best response** against the frozen market maker (insider re-explores: λ unchanged, rent unchanged, ε insider falls to 0.004).

**Consequence for the interpretation above.** "Two learners settle 9–16% below Kyle λ" stands as a description, but it is a learning-dynamics outcome (Calvano et al. 2023's spurious category), not a strategic one. H1 should be read as "the market maker cannot keep up with an insider that learns at the same time", at every ratio, not as an effect of its relative speed.

**Open:** the synchronous-with-history equilibrium (λ −25%) was not tested here (synchronous cells have no stale values); its credibility check is the all-states NashConv.

---

## Mixed-updating cells (2026-11-27)

**Question.** The continuation test showed the market maker's stale Q-values keep λ low. Is the market maker's asynchronous updating the whole cause?

**Cells added** (ratio 1, 15 orders, history yes and no, 30 seeds each; seeds continue after the first 16 cells, `python exp3.py --list`):

| Cell | Insider | Market maker | Purpose |
|---|---|---|---|
| `sync_mm_only` | asynchronous, α = 0.003 | synchronous, α = 0.001 | Removes stale values on the market maker's side only |
| `async_mm_alpha_sync` | asynchronous, α = 0.003 | asynchronous, α = 0.001 | Control: same α as the synchronous market maker, so the update rule is the only difference |
| `sync_insider_only` | synchronous, α = 0.001 | asynchronous, α = 0.003 | Reverse control |

Code: each agent now has its own update mode in `_both_learn` (`sync_i`, `sync_m`); the first 16 cells reproduce exactly (checked on 9 stored runs). Convergence uses the loose rule whenever either agent is synchronous.

### Results

"Gap to own best" is the static one-round best λ against the insider's actual play; ε is the exact dynamic gain from NashConv. Means over all 30 seeds for λ and the gap (the converged-only means are within 2 points, except where marked).

**Without history** (δ = 0, so the static best λ is exactly the market maker's best response):

| Cell | Converged | λ vs. Kyle | Gap to own best | Insider slope | Rent | ε MM | ε insider |
|---|---|---|---|---|---|---|---|
| Both asynchronous (main) | 26/30 | −8.5% | −5.3% | −4.3% | +7.3% | 0.0056 | 0.022 |
| Asynchronous, MM α = 0.001 | 24/30 | −5.4% | −2.1% | −7.4% | +3.3% | 0.0021 | 0.017 |
| **MM synchronous** | 4/30 † | **−2.2%** | **−0.8%** | −5.2% | −0.7% | 0.0000 | 0.003 |
| Insider synchronous | 30/30 | −23.9% | −19.7% | +31.7% | +31.6% | 0.022 | 0.0001 |
| Both synchronous | 28/30 | −1.4% | −1.4% | 0.0% | +1.2% | 0.0002 | 0.0000 |

† The runs reach the cap (2.1 million rounds) because the asynchronous insider's greedy order keeps changing. The numbers are from the evaluation window of all 30 seeds; slope, rent and ε are from the 4 converged.

**With history:**

| Cell | Converged | λ vs. Kyle | Gap to own best | Insider slope | Rent | ε MM | ε insider |
|---|---|---|---|---|---|---|---|
| Both asynchronous (main) | 30/30 | −9.6% | −6.8% | +6.5% | +9.6% | 0.0058 | 0.0067 |
| Asynchronous, MM α = 0.001 | 30/30 | −10.3% | −6.6% | +5.3% | +9.4% | 0.0045 | 0.0113 |
| **MM synchronous** | 30/30 | **−8.0%** | **−5.9%** | +1.7% | +7.3% | **0.0002** | 0.0106 |
| Insider synchronous | 14/30 | −17.8% | −13.4% | +20.3% | +21.7% | 0.019 | 0.0001 |
| Both synchronous | 30/30 | −25.4% | −21.4% | +34.7% | +33.8% | 0.0000 | 0.0001 |

### What the cells show

1. **Without history, the market maker's asynchronous updating is the cause.**
   - A synchronous market maker ends within 1% of its own best λ, and the insider's rent disappears (−0.7%).
   - At the same α, the asynchronous one is still 2.1% below and the rent is +3.3%.
   - So about half of the original gap is the learning rate (0.003 vs. 0.001) and the rest is the update rule.
   - The remaining −2% of λ comes from the insider: its own learning bias makes it trade 5% too little, and the market maker's best λ is highest only at the Kyle slope.
2. **An insider that adapts quickly makes the asynchronous market maker's error much larger.**
   - With a synchronous insider, λ falls 24% below Kyle (20% below the market maker's own best), and the insider earns +32%.
   - The insider is at its best response (ε 0.0001); the market maker is far from its own (ε 0.022).
   - The insider's synchronous α (0.001) was calibrated alone afterwards (experiment 1, step 3): it has no measurable bias at that rate.
3. **With history, a second channel appears.**
   - The synchronous market maker still sets λ 8% below Kyle, 5.9% below its static best.
   - But its exact ε is 0.0002: given the insider's history-dependent play, the low λ is its best response.
   - The insider's state includes last round's λ, so a lower λ today changes how the insider trades tomorrow. The market maker gains from that next round.
   - This is the same channel that sustains the synchronous-with-history outcome (seed 8400 diagnostic, above).
   - The non-equilibrium part has moved to the insider (ε 0.011, about 2% of its profit).

### Consequence for the interpretation

- **Without history:** the underpricing and the insider's rents are a learning artifact of asynchronous updating by the market maker. It is spurious in Calvano et al.'s (2023) sense, and it disappears when the market maker updates every λ.
- **With history:**
  - Part of the underpricing is the same artifact.
  - Part is a dynamic best response by the market maker. It works through the insider seeing last round's λ, which is a modeling choice (`Experiment0.md`, decision 6).
  - Whether that part is credible depends on the insider's play in states it never visits. The all-states (subgame-perfection) NashConv check decides it.
  - Whether it survives a profit-seeking market maker is version B.
- **Suggested test:** remove last round's λ from the insider's state (keep the price bucket). If the history effect disappears in the synchronous cells, the channel is the λ in the insider's state.

---

## Insider without last round's λ (2026-11-27)

**Question.** With history, a synchronous market maker's low λ is a best response because the insider reacts to last round's λ. Is the λ in the insider's state the channel?

**Cells added** (ratio 1, 15 orders, history, 30 seeds each): the same three updating combinations, but the insider's state is v and last round's price bucket only. The market maker's state is unchanged. Option `ins_lam` in `exp3.py`; cell names end in `,insider_no_lam`.

- The insider's table shrinks from 3,750 to 750 cells, so by the exploration rule its exploration is 5 times shorter.
- Its ε is computed against a best response that may still use the λ bucket, so it is an upper bound.
- The first 22 cells still reproduce exactly (checked on stored runs).

### Results

| Updating | Insider sees last λ? | λ vs. Kyle | Gap to MM's own best | Insider slope | Rent | ε MM | ε insider |
|---|---|---|---|---|---|---|---|
| Both synchronous | yes | −25.4% | −21.4% | +34.7% | +33.8% | 0.0000 | 0.0001 |
| Both synchronous | **no** | **−1.9%** | −1.9% | 0.0% | **+1.9%** | 0.0002 | 0.0000 |
| MM synchronous only | yes | −8.0% | −5.9% | +1.7% | +7.3% | 0.0002 | 0.0106 |
| MM synchronous only | **no** | **−3.5%** | **+0.6%** | −8.8% | **+1.0%** | 0.0002 | ≤ 0.0119 |
| Both asynchronous | yes | −9.6% | −6.8% | +6.5% | +9.6% | 0.0058 | 0.0067 |
| Both asynchronous | no | −8.4% | −3.9% | +1.9% | +6.6% | 0.0082 | ≤ 0.0216 |
| *For reference, no history at all:* | | | | | | | |
| Both synchronous | — | −1.4% | −1.4% | 0.0% | +1.2% | 0.0002 | 0.0000 |

All 30 seeds converged in every new cell.

### What the cells show

1. **The λ in the insider's state is the channel.**
   - Removing it takes the synchronous outcome from −25.4% to −1.9%, the same as having no history at all (−1.4%).
   - The insider's rent falls from +34% to +2%.
   - With a synchronous market maker and an asynchronous insider, the market maker's gap to its own best λ goes from −5.9% to +0.6% and the rent from +7.3% to +1.0%.
   - Last round's price alone carries almost none of the effect, though it also depends on λ.
2. **The asynchronous artifact does not depend on the channel.** With both agents asynchronous, λ stays 8.4% below Kyle without the λ in the insider's state, close to the no-history −8.5%. That part is the market maker's stale Q-values (continuation test and mixed-updating cells).
3. **What is left** (−2% to −3.5% of λ) comes from the insider's own learning bias. A market maker's best λ is highest when the insider trades exactly the Kyle slope.

### Summary of the three tests: why two learners settle below the Kyle λ

| Source | When it appears | Size (λ, ratio 1, 15 orders) | Kind |
|---|---|---|---|
| Market maker's asynchronous updating leaves stale Q-values for λ values it stopped playing | Asynchronous market maker, with or without history | About −5% to −7% relative to its own best λ | Learning artifact (spurious) |
| The insider conditions on last round's λ, so a lower λ today makes it trade more tomorrow, which lowers the market maker's squared error | History, with λ in the insider's state | Up to −25% when both update synchronously | Equilibrium of the learned strategies (Nash). Credibility off the path not yet checked. Depends on the market maker minimising squared error |
| The insider's own learning bias moves it away from the Kyle slope | Always, with an asynchronous insider | About −2% | Learning bias, as in experiment 1 |

**Consequence for the design.** The headline "two learners settle 9–16% below Kyle λ" is a mix of the first and third rows in the asynchronous main cells. The second row is real but exists only because of decision 6 (the insider sees last round's λ, `Experiment0.md`, Part 3). Remaining checks for it: all-states NashConv (is the insider's reaction credible?) and version B (does it survive a profit-seeking market maker?).

---

## Revised runs (2026-11-28): confirmatory block 1, continuation test, block 2b

**What ran:**
- Block 1 (14 cells) on fresh seeds (9000–10329), with the 10-million-round minimum cap and the insider's calibrated synchronous α (0.001).
- The continuation test on all 11 block-1 cells with an asynchronous agent.
- Block 2b (8 cells, seeds 11000–11729).
- NashConv over all states and greedy policies stored for every new run.
- The 25 earlier cells still reproduce exactly under the new code (checked on stored runs).
- About 2.5 hours on 2 cores, most of it the cells with a slow synchronous agent.

**New measures:**
- **Insider's gap to its own best order:** its order slope compared with the best order on its menu against the λ actually played in each of its states.
- **Worst-state ε:** the largest per-round gain in any single state, visited or not (`Experiment0.md`, 2.7).

### Block 1: update rule × history (confirmatory)

**λ vs. grid Kyle** (mean over converged seeds; in brackets, the exploratory runs of 2026-11-27):

| History | A (both asynchronous) | S (both synchronous) | M (market maker synchronous) | I (insider synchronous) |
|---|---|---|---|---|
| none | −10.0% (−8.5%) | −1.2% (−1.4%) | −2.9% (−2.2%) | −24.9% (−23.9%) |
| price only | −8.8% (−8.4%) | −1.5% (−1.9%) | −4.1% (−3.5%) | −16.1% † (not run) |
| full | −9.4% (−9.6%) | −24.6% (−25.4%) | −8.0% (−8.0%) | −17.4% † (−17.8%) |

† Rule I does not settle: 12/30 (price only) and 19/30 (full) runs met the loose rule before the cap. Values are means over all 30 seeds' final play.

**Market maker's gap to its own best λ, and its ε (gain from switching to its best response):**

| History | A | S | M | I |
|---|---|---|---|---|
| none | −6.6%, ε 0.0048 | −1.2%, ε 0.0002 | −2.4%, ε 0.0001 | −20.7%, ε 0.025 |
| price only | −3.9%, ε 0.0057 | −1.5%, ε 0.0002 | +0.5%, ε 0.0002 | −11.9% †, ε 0.012 |
| full | −6.2%, ε 0.0055 | −20.7%, ε 0.0000 | −7.0%, ε 0.0002 | −13.0% †, ε 0.018 |

**Insider rent** (profit vs. grid Kyle):

| History | A | S | M | I |
|---|---|---|---|---|
| none | +7.4% | +1.3% | +1.9% | +33.9% |
| price only | +6.7% | +1.6% | +1.3% | +19.6% † |
| full | +9.5% | +32.6% | +7.4% | +21.5% † |

**Insider's gap to its own best order:**
- asynchronous insider: −13% (A, none), −7% (A, price only), −3% (A, full), −4% (M, none), −11% (M, price only), −4% (M, full);
- synchronous insider: within ±1% in every cell.

**Learning-rate controls** (rule A, market maker at α = 0.001, the synchronous rate):

| History | λ vs. Kyle | Gap to own best | Rent |
|---|---|---|---|
| none | −8.1% | −4.9% | +3.6% |
| full | −10.9% | −6.6% | +10.0% |

Compare rule A at α = 0.003 (−6.6% / −6.2% gap) and rule M (−2.4% / −7.0%). Without history, the lower α closes about a third of the A-vs-M gap and the update rule the rest. With history the lower α changes nothing.

### Continuation test, block 1

**λ vs. grid Kyle, and the market maker's gap to its own best λ, before and after it explores again against a frozen insider:**

| Cell | Before | Market maker re-explores | Rent before → after |
|---|---|---|---|
| A, none | −10.0% (gap −6.6%) | −5.8% (gap −1.9%) | +7.4% → +1.7% |
| A, price only | −8.8% (gap −3.9%) | −3.4% (gap +1.6%) | +6.7% → +0.3% |
| A, full | −9.4% (gap −6.2%) | −3.2% (gap −0.1%) | +9.5% → +1.1% |
| A control, none | −8.1% (gap −4.9%) | −3.1% (gap +0.3%) | +3.6% → −0.1% |
| A control, full | −10.9% (gap −6.6%) | −3.9% (gap +0.7%) | +10.0% → +1.2% |
| I, none | −24.9% (gap −20.7%) | −6.8% (gap −1.6%) | +33.9% → 0.0% |
| I, price only | −16.1% (gap −11.9%) | −4.4% (gap +0.7%) | +19.6% → +1.7% |
| I, full | −17.4% (gap −13.2%) | −4.5% (gap +0.6%) | +21.7% → +0.8% |
| M, none | −2.9% (gap −2.4%) | −2.0% (gap −1.2%) | +1.9% → +1.2% |
| M, price only | −4.1% (gap +0.5%) | −3.5% (gap +0.6%) | +1.3% → +0.8% |
| M, full | −8.0% (gap −7.0%) | −7.7% (gap −6.4%) | +7.4% → +7.1% |

All 30 seeds converged in every variant except rule I, where the synchronous insider never settles (about 12 to 19 of 30 runs per variant); its values are means over all seeds.

**Other variants:**
- **Control** (keep learning, no new exploration): changes nothing in any cell.
- **Insider re-explores** (market maker frozen): the asynchronous insider's gap to its own best order shrinks, for example from −13% to −4% (A, none) and from −11% to −3% (M, price only). Its under-trading is also partly stale values.
- **Both learn, market maker re-explores:** with an asynchronous market maker the gap returns, for example λ −11.5% in A × full. The insider adapts to the market maker's random λ (which averages above Kyle) and trades less, as in the first continuation test.

### Credibility: the gain in the worst single state

| Cell | Insider ε, visited states | Insider, worst unvisited state | Market maker ε, visited | Market maker, worst unvisited |
|---|---|---|---|---|
| A, full | 0.0067 | 0.052 | 0.0055 | 0.014 |
| M, full | 0.0099 | 0.041 | 0.0002 | 0.0015 |
| S, price only | 0.0000 | 0.0001 | 0.0002 | 0.0002 |
| **S, full** | **0.0001** | **0.0058** | **0.0000** | **0.0003** |
| I, full | 0.0001 | 0.012 | 0.018 | 0.021 |

Per-round amounts, the same units as ε (multiplied by 1 − δ). For comparison, the insider's profit is about 0.46 per round. Without history every state is visited, so there is no unvisited column.

**S × full, the λ-channel equilibrium:**
- Only 20% of the insider's states are visited: those after a low λ.
- The stored policies show how it holds together. In 27 of 30 seeds the market maker plays its low λ (−25%) in every state. The insider trades 1.32× the Kyle order after a low λ, but only about 1.05× after any higher λ, although it then faces the same low λ.
- That reaction after a higher λ is not a best response. In the worst state it costs the insider 0.0058 per round (scaled by 1 − δ). That is about 60 times its on-path ε, but small next to the channel itself, which moves about 0.15 per round to the insider.
- **Classification (`Experiment0.md`, 2.7): Nash equilibrium of the learned strategies, not subgame perfect.** Learning would only slowly remove it, because the states where the threat is tested are never reached. This confirms the caveat in the seed-8400 diagnostic above, now measured on fresh seeds.

### Block 2b: speed without precision

The slower side updates on 1 round in 10 at its usual α (asynchronous 0.003, synchronous 0.001). Ratio-1 values are from block 1.

**Insider rent:**

| Rule, history | Ratio 0.1 (market maker slower) | 1 | 10 (insider slower) |
|---|---|---|---|
| A, none | +1.4% (−1.2 to +4.0) | +7.4% | +12.8% (+9.4 to +16.1) |
| A, full | +2.7% (+0.7 to +4.7) | +9.5% | +16.4% (+15.5 to +17.3) |
| M, none | −0.4% (−1.3 to +0.4) | +1.9% | +0.8% (0.0 to +1.7) |
| M, full | +8.1% (+4.6 to +11.6) | +7.4% | +3.2% (+2.8 to +3.7) |

**λ vs. Kyle / market maker's gap to its own best λ:**

| Rule, history | Ratio 0.1 | 1 | 10 |
|---|---|---|---|
| A, none | −7.6% / −2.7% | −10.0% / −6.6% | −12.9% / −10.6% |
| A, full | −10.3% / −5.5% | −9.4% / −6.2% | −15.0% / −10.8% |
| M, none | −3.7% / +0.9% | −2.9% / −2.4% | −1.7% / −0.6% |
| M, full | −13.5% / −8.8% | −8.0% / −7.0% | −4.5% / −2.0% |

All 240 runs converged.

**What block 2b shows:**
1. **H1 is still not supported with precision held fixed.** A slower market maker does not raise the insider's rent. Under rule A the rent falls (+1.4% and +2.7%, against +7.4% and +9.5% at ratio 1). Under M with full history it is about the same (+8.1% against +7.4%).
2. **Under rule A, rents still rise when the insider is slower.** So the pattern in block 2 was not a precision artifact. The asynchronous market maker's gap to its own best λ grows to about −11% when the insider updates rarely.
3. **Under M with full history, the λ channel weakens as the insider slows** (λ −13.5%, −8.0%, −4.5%). The channel needs an insider that reacts quickly to λ.
4. **A slower market maker leaves the insider under-trading** (slope −7% to −17%; insider gap to its own best order −17% to −24%). Its exploration runs ten times as many rounds, so the insider learns for a long time against random λ, which averages above Kyle.

### What the revised runs confirm (Q1 to Q3, `Experiment0.md` 2.9)

- **Q1 (stale values): confirmed.**
  - An asynchronous market maker (rules A and I) sits 4% to 21% below its own best λ, with ε 0.005 to 0.025.
  - It closes the gap when it re-explores against a frozen insider, and the rent disappears.
  - A synchronous market maker (S and M) has ε ≤ 0.0002 at every history level.
- **Q2 (λ channel): confirmed.**
  - With a market maker free of stale values, removing λ from the insider's state moves λ from −8.0% to −4.1% (M) and from −24.6% to −1.5% (S).
  - The gap to its own best λ goes from −7.0% to +0.5% (M) and from −20.7% to −1.5% (S).
  - Under M with full history, re-exploring does not move λ (−8.0% → −7.7%): the low λ is the market maker's best response, not a leftover.
- **Q3, credibility part: the λ channel is a Nash equilibrium but not subgame perfect.** The insider's reaction after a higher λ is not a best response; the gain from abandoning it is small (0.0058 per round in the worst state under S). Whether it survives a profit-seeking market maker is version B. *(Version B, 2026-11-28: it does not. With two competing profit-seeking market makers, λ is the same with and without the λ in the insider's state; see `ExperimentB.md`.)*
- **The insider's own bias** is up to −13% against its own best order when it updates asynchronously, and 0 when synchronously. It is also partly stale values.


---

## Re-check (2026-11-28): modal policy for the synchronous cells

**What ran:** block 1's nine cells with a synchronous agent (rules S, M and I at every history level) on the same seeds. Each state's greedy action is now tracked over the final 100,000 rounds, and the run is also evaluated at its **modal policy** (`Experiment0.md`, 2.5). Learning is unchanged: stored values reproduce exactly.

| Cell | λ vs. Kyle, snapshot → modal | MM's gap to its own best λ | Insider rent | NashConv | Greedy changes per 100,000 rounds (insider / MM) |
|---|---|---|---|---|---|
| S, none | −1.2% → **0.0%** | −1.2% → 0.0% | +1.3% → 0.0% | 0.0002 → 0.0000 | 482 / 1,275 |
| S, price only | −1.5% → −0.8% | −1.5% → −0.8% | +1.6% → +0.8% | 0.0002 → 0.0001 | 514 / 1,221 |
| S, full | −24.6% → −24.6% | −20.7% → −20.7% | +32.6% → +32.6% | 0.0001 → 0.0001 | 1,459 / 0 |
| M, none | −2.9% → −1.2% | −2.4% → −0.2% | +1.9% → +0.2% | 0.0051 → 0.0048 | 0 / 1,305 |
| M, price only | −4.1% → −4.5% | +0.5% → −0.3% | +1.3% → +1.7% | 0.0145 → 0.0140 | 0 / 1,355 |
| M, full | −8.0% → −8.4% | −7.0% → −7.2% | +7.4% → +7.8% | 0.0101 → 0.0096 | 1 / 1,156 |
| I, none | −24.9% → −24.9% | −20.7% → −20.8% | +33.9% → +34.0% | 0.025 → 0.025 | 642 / 0 |
| I, price only | −15.5% → −15.5% | −10.9% → −11.3% | +18.3% → +18.4% | 0.015 → 0.015 | 724 / 0 |
| I, full | −17.6% → −17.6% | −13.2% → −13.4% | +21.7% → +21.8% | 0.018 → 0.018 | 612 / 0 |

**What changes:**
1. **A synchronous market maker without the λ channel is at its best response.**
   - At the modal policy its ε is 0.0000 in every S and M cell.
   - Its gap to its own best λ is within ±1% except where the channel is present.
   - Under S without history the outcome is **exactly grid Kyle**.
   - The small departures in the snapshot (−1% to −3%) came from a greedy λ switching between neighbouring values about 1,200 to 1,350 times per 100,000 rounds.
2. **Q1 is sharper.** All of the market maker's gap to its own best λ is stale values (A, I) or the λ channel (full history). None of it remains under synchronous updating once the switching is averaged out.
3. **Q2 is unchanged at the modal policy:**
   - Under M, λ goes from −8.4% (full) to −4.5% (price only), and the market maker's gap from −7.2% to −0.3%.
   - Under S, λ goes from −24.6% to −0.8%.
   - Under M with price only, the remaining −4.5% is the insiders' under-trading (slope −10%), not the market maker.
4. **The S × full and I cells do not change:** their market maker's λ does not switch at all (0 changes).
