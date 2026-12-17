# Experiment 4: two insiders and a learning market maker (extension)

**Project:** When Both Sides Learn (CS598)
**Status:** Run 2026-11-28 (16 cells × 30 seeds, plus the continuation test). Results at the end of this file. Short version: synchronous insiders are competitive; the restraint of asynchronous insiders is a learning artifact; nothing is certified; H3 is not supported.
**Last updated:** 2026-11-28 (results added; earlier the same day, revised after version B: synchronous market maker in core cells, "price only" as the main history level, modal-policy evaluation, agent-alone continuation). Earlier: 2026-11-27 (update rule and history as factors, collusion scored against the λ actually played, one-insider baselines, fixed-market-maker control)

Shared rules (agents, update rules, history levels, learning settings, convergence, measures, equilibrium tests, rigor) are in `Experiment0.md`, Part 2. This file covers only what is specific to experiment 4.

## In one sentence

Two insiders with the same information learn alongside a learning market maker. We ask whether they collude, and whether an adaptive market maker weakens that collusion.

## What changed on 2026-11-27, and why

Experiment 3 found three things that would distort a collusion measure here:

1. **An asynchronous market maker sets λ too low** (stale values). Insiders facing a low λ trade more, which raises informativeness. Against fixed benchmarks this pushes Δ_I below 0 and would hide collusion. So the main collusion measure is now relative to the λ the market maker actually plays (Δ_X below), and update rule M is included to remove the stale values.
2. **With "full" history the insider reacts to last round's λ** (the λ channel). Collusion between insiders works through prices (Green & Porter), not through λ. Comparing "price only" with "full" separates the two.
3. **One insider facing a learning market maker already departs from Kyle.** The baseline to subtract is that two-sided one-insider outcome on the same grid, not experiment 1's single-learner bias alone.

## What changed on 2026-11-28 (after version B), and why

Version B (`ExperimentB.md`) found that an asynchronous market maker's stale values move λ by tens of points: down by 5% to 21% when it minimises squared error (experiment 3), up by 36% to 78% when it competes for profit. Either way, the insiders would be responding to a market maker that is not best-responding, and Δ_X would measure their response to its mistakes. So:

1. **Core cells use update rule M**: insiders asynchronous, market maker synchronous. Rule S is a robustness check. Rule A is kept in one cell only, to show how large the artifact is.
2. **"Price only" is the main history level.** It is the level where insiders can collude through prices (Green & Porter) without the λ channel. "Full" is kept to see whether the channel interacts with insider collusion. "None" is the no-punishment control.
3. **Synchronous agents are judged at their modal policy** over the final 100,000 rounds, with the flip rate reported (`Experiment0.md`, 2.5). In version B, one menu step separated competitive from supra-competitive.
4. **The continuation test adds "one insider alone re-explores"** as the main stability check for collusion (`Experiment0.md`, 2.7).
5. **The market maker stays version A** (one market maker, squared error) because H3 compares with Dou et al., whose market maker prices by regression. Every result is stated as holding for that objective (`Experiment0.md`, rule 14).

## Asynchronous insiders: a stale-value artifact found while running (2026-11-28)

The first runs of the core cells showed that, with **two** asynchronous insiders and history, the insiders trade about 60% less than their best response (Δ_X ≈ 2, far "beyond cartel"), and each could gain about 0.13 per round by switching. Diagnosis:

- **Not a code bug.**
  - One asynchronous insider with history (baseline M × price only) trades within 4% of its best order.
  - Synchronous insiders without history land exactly on the competitive slope.
- **It is stale values on the insiders' side.**
  - While both explore, each insider faces a partner trading random, mostly large orders. Against that, its best order is at the bottom of the menu.
  - Asynchronous insiders update only the order they play, so larger orders keep the values they had then and are never tried again.
  - In the fixed-market-maker control with history, the greedy order never changed after the start: the smallest order in every state.
- **Why history makes it worse:** with δ = 0.95 the starting values and their errors are 20 times larger.

**What this means for the design.**
- Section 2.3's assumption that asynchronous insiders' stale values are small (measured by the one-insider baseline) does not hold with two insiders.
- Restraint by asynchronous insiders here is a learning artifact, and it fails certification (ε ≫ 0.0007).
- The clean test of collusion is the cells with **synchronous insiders** (rule S).

**Changes made while running (stated here because they were made after seeing results):**
1. **Two cells added:** the H3 control (market maker fixed at the competitive λ) with synchronous insiders, history none and price only (`fixed_mm_sync`). Without them H3 could only be tested on artifact-laden runs. Seeds 31400–31529.
2. **Non-converged runs are reported separately** (`all_seeds` in the results). A cell is certified only if most of its runs converge (condition 0). Rule M with history rarely converges: the market maker's greedy λ keeps switching when the insiders barely trade.
3. **The cells and seeds are otherwise as designed;** the rule-M results are kept and reported as the size of the artifact.

**Decision for you:** whether experiment 4's core should become rule S (all synchronous), with rule M as the artifact check. This file leaves rule M as "core" until you decide.

## Why this experiment

- **H3:** an adaptive market maker weakens the insider collusion Dou, Goldstein & Ji find against a market maker that doesn't learn. The fixed-market-maker control below makes this a direct comparison.
- **Q4:** measured against the λ actually played, do two insiders restrain their orders more than one insider does, at "price only" and at "full"?
- **Reviewer's request:** with two insiders, report price informativeness alongside profits, and check whether either insider can gain by deviating while the other agents' policies are held fixed.
- **Monitoring is imperfect:** the insiders see only the price, not each other's orders. Any collusion has to be enforced the way Green & Porter (1984) describe, by reacting to prices.

## Setup

| Item | Choice |
|---|---|
| Agents | Two insiders and one market maker (version A: minimises squared error, like Dou et al.'s regression market maker), tabular Q-learning |
| Update rule | Core: M (insiders asynchronous, market maker synchronous). Robustness: S; one cell of A |
| Grid | 31 orders and 60 λ values. On the 15-order grid the competitive benchmark is not unique (513 strategy profiles), and on the 30-point λ menu competitive and cartel λ are only 1 step apart (experiment 0, findings 1 and 2) |
| Insider state | By history level: none (v); price only (v, last price bucket); full (v, last λ bucket of 12 λ values, last price bucket) |
| Market maker state | Last λ bucket and last price bucket (with history); nothing (none) |
| Learning rates | Ratio 1. Asynchronous 0.003; synchronous 0.001 (market maker and insiders, each calibrated alone) |
| Main history level | Price only; "none" and "full" alongside |
| Exploration | β from table size and α. Insider table 7,750 (full), 1,550 (price only), 310 (none); market maker 1,500 (history) or 60 (none) |
| Round cap | 3× the slowest agent's exploration, at least 10 million rounds |
| Seeds | 30 per cell, a seed series not used before |

## Cells

| Group | Agents | Update rule | History | Cells |
|---|---|---|---|---|
| Core | two insiders + learning market maker | M | none, **price only**, full | 3 |
| One-insider baselines | one insider + learning market maker, same 31 × 60 grid | M | none, price only, full | 3 |
| Fixed-market-maker control (H3) | two insiders; market maker fixed at the two-insider competitive grid λ | insiders asynchronous | none, price only | 2 |
| Robustness: all synchronous | two insiders + learning market maker, and the matching one-insider cells | S | none, price only | 4 |
| Robustness: stale-value artifact | two insiders + learning market maker, and the matching one-insider cell | A | price only | 2 |

Total 14 cells as designed (was 18); 16 after the two synchronous-insider controls were added while running (see above).

- **Why M is core.** Under M the market maker has no stale values, so it prices close to its best response. That is closest to Dou et al., whose market maker is a regression rule. Experiment 3 (block 1) and version B both showed that an asynchronous market maker does not.
- **Why only one rule-A cell.** It is there to show how far stale values move Δ_X, Δ_I and Δ_π, not to test collusion.
- **Why the fixed control has no "full" level.** With λ fixed, the λ bucket never changes, so "full" is the same as "price only".

## Benchmarks (from `experiment0_results.json`, config `sigma_u=1,n_x=31,n_lam=60`)

| | Competitive | Cartel |
|---|---|---|
| λ | 0.4372 | 0.4730 |
| Total insider profit per round | 0.4504 | 0.4638 |
| Price informativeness (Bayes) | 0.674 | 0.473 |
| Unique on this grid? | yes | yes |

The collusion profit gap (0.014) is about 4.6 times the seed-to-seed noise at 100,000 rounds, so it is detectable. Informativeness separates the two cases far more clearly. These are full-equilibrium benchmarks: the market maker prices correctly. Use them for Δ_I and Δ_π only.

## What to measure

Everything in the shared rules, plus the collusion tools below.

### 1. Collusion measured against the λ actually played (main measure, new)

For each λ the market maker plays, the insiders' benchmarks are:

- **Competitive:** the static equilibrium of the two insiders' game at that λ, on the 31-order menu. Experiment 0's per-value solver finds it. If a λ has more than one equilibrium, report Δ_X as an interval over them.
- **Cartel:** the total order that maximises joint profit at that λ, on the menu.

Then, over the evaluation window, using total-order slopes on v:

**Δ_X = (X_comp − X) / (X_comp − X_cart)**

where X is the insiders' actual total order slope, and X_comp and X_cart are the benchmark slopes averaged over the λ values played. 0 means the insiders trade like competitors given the λ they face; 1 means they trade like a cartel.

Because it conditions on λ, Δ_X is not moved by the market maker's mistakes. In continuous Kyle terms, X_comp = 2/(3λ) and X_cart = 1/(2λ) per unit of v.

**Bias floor from the one-insider baseline.**
- In the matching one-insider cell (same update rule, history and grid), measure the insider's shortfall r₁: 1 minus its order slope divided by the slope of its best response to the λ it faced.
- If both insiders fell short of the competitive order by the same fraction, Δ_X would read about 4 × r₁, because X_comp / (X_comp − X_cart) = 4.
- So a 3% one-insider shortfall alone reads as Δ_X ≈ 0.12. Compute the exact factor on the grid.
- Collusion needs Δ_X above this floor.

### 2. Screens comparable with Dou et al. (descriptive)

- **Informativeness version:** Δ_I = (I_comp − I) / (I_comp − I_cartel), where I is learned price informativeness.
- **Profit version (Dou et al.):** Δ_π = (π − π_comp) / (π_cartel − π_comp), where π is total insider profit.

Both use the grid benchmarks above, never the theory numbers (experiment 0, finding 3).

- **Not for claims.** They mix the insiders' restraint with the market maker's pricing error, so they are reported but not used to claim collusion.
- **In the fixed-market-maker control** the market maker cannot err, so Δ_π there is directly comparable to Dou et al.

### 3. Market maker diagnostics

- **Gap to its own best λ** against the insiders' actual play, with its ε.
- **Continuation test:** the market maker re-explores with both insiders frozen. If Δ_I or Δ_π move and Δ_X does not, the change was the market maker's error, not the insiders' collusion. Under rule M this should change little; in the rule-A cell it measures the artifact.
- **Flip rate:** how often the synchronous market maker's greedy λ changes in the final 100,000 rounds. Its λ and ε are read at the modal policy.

### 4. Impulse response (Calvano-style)

This shows whether a deviation gets punished.

1. After convergence, freeze all policies and turn exploration off.
2. For one round, force insider 1 to play its best one-round order against the frozen others, instead of its learned order.
3. From the next round on, everyone follows their learned policies again.
4. Record both insiders' orders, λ and each agent's profit for 25 rounds after the deviation, averaged across seeds.

**How to read it:**
- **Insider 2 trades more afterwards:** it is punishing. Only possible with history.
- **λ jumps:** the market maker is reacting. At "price only" the insiders can only see this through prices; at "full" they see λ directly.
- **Return to the old path:** shows how long punishment lasts.

### 5. Certifying collusion: does any deviation pay?

- **NashConv, exactly, for each of the three agents**, over visited states and over all states (value iteration, `Experiment3.md`). Each insider's problem includes the other insider's frozen policy, which depends on v and the shared history.
- **Insider continuation test (main stability check):** one insider re-explores with the other insider and the market maker frozen. If it learns to trade more and earns more, the restraint was not stable. In version B the analogous test (one market maker alone) exposed the high asynchronous price as not a best response, while both re-exploring together recreated it.

**Collusion is certified only if all of these hold:**

1. Δ_X is above the one-insider floor and the noise floor, with a 95% interval that excludes the floor.
2. No insider gains by deviating: ε below 10% of the per-insider cartel gain (0.007 per round, so ε < 0.0007) over visited states.
3. In the insider continuation test, Δ_X does not fall back toward 0.
4. It appears in most seeds, not only on average.

**How the all-states check enters:**
- **Credible:** the all-states NashConv is also small (punishment would be carried out in states that are never reached).
- **Nash but not credible:** 1 to 4 hold but the all-states NashConv is large.

**If 1 holds but 2 or 3 fails,** the outcome is supra-competitive but not an equilibrium. It is learning bias, not collusion, and is reported that way.

**A punishment pattern in the impulse response is not enough on its own** (`Experiment0.md`, rule 13). In version B the rival matched an undercut and prices recovered within about 6 rounds, yet undercutting still paid.

### 6. Reading across history levels

| History | What is possible | A departure from competition points to |
|---|---|---|
| none | No punishment | Spontaneous coupling (Banchio & Mantegazza) or learning bias |
| price only (main level) | Insiders react to prices | Collusion between insiders (Green & Porter), if certified |
| full | Also reaction to last λ | Insider collusion plus the λ channel. The difference from "price only" is the channel's contribution |

### 7. H3

- **Compare Δ_X and Δ_π** in the core cells with the fixed-market-maker control at the same history level.
- **H3 holds only if:**
  - collusion is certified in the control;
  - it is weaker against the learning market maker under update rule M;
  - this is not just the market maker's error (which M removes).

## Pass or stop

No pass rule; these are findings. The checks are those in the shared rules plus the certification above. Every result states its update rule, history level and market-maker objective (version A). Claims about insider collusion are made from the rule-M cells only (`Experiment0.md`, rule 12).

## Outputs

- `experiment4_results.json`: every cell, with greedy policies, continuation results and both NashConv versions.
- `vis4.py` → `experiment4.png`:
  - Δ_X by seed for each cell, rule M first, with the one-insider floor marked; the rule-A cell beside its rule-M counterpart
  - Δ_I and Δ_π next to Δ_X (reviewer's request: informativeness alongside profits)
  - core cells against the fixed-market-maker control (H3)
  - impulse-response paths
  - ε per agent, visited states and all states

## Implementation notes (code: `exp4.py`, plots: `vis4.py`; written 2026-11-28)

| Topic | What the code does |
|---|---|
| Kernel | One kernel for one or two insiders plus a market maker (`_insiders_learn`); the one-insider baselines run the same code with the second insider absent. The two insiders share the state (same v, same history) but have their own tables |
| Synchronous insider | Recovers the rest of the order flow (other insider's order plus noise) as p/λ − x and updates every order with what it would have earned. Exact, because λ is fixed within the round |
| Fixed-market-maker control | The market maker never learns and posts the two-insider competitive grid λ (0.4372, menu point 17) in every state |
| Price buckets | Quintiles of the price under that case's grid benchmark from experiment 0 (two-insider competitive for two insiders, one-insider for the baselines) |
| Starting Q-values | Each action's discounted payoff if the other agents chose uniformly at random |
| Δ_X | For every λ on the menu and every v, the competitive total order (all static equilibria of the two insiders' game, from experiment 0's per-value solver) and the cartel total. Δ_X is computed with the lowest and the highest competitive total; the reported value is their midpoint, with both ends kept as an interval |
| Δ_π(λ) **(new)** | Profit version of Δ_X: total insider profit against the competitive and cartel profits *at the λ played*. Needed in the fixed-market-maker control, where Dou et al.'s Δ_π uses benchmarks with the market maker responding and can exceed 1 |
| One-insider floor | r₁ = the baseline insider's shortfall against its own best order (λ played, its own state). Floor = r₁ × (competitive total / (competitive − cartel total)), the factor computed on the cell's own evaluation window (about 4) |
| Insider's own best order | In each of its states, the order with the highest expected one-round profit against the average λ and the other insider's order seen in that state |
| NashConv | Exact value iteration for each insider (the other insider and the market maker frozen) and for the market maker (both insiders frozen), over visited states and all states. At "price only" the insiders' best responses use the full state, so their ε is an upper bound |
| Modal policy | Every cell with a synchronous agent is measured at its modal policy over the final window (`Experiment0.md`, 2.5), with the flip rate |
| Continuation | Two variants: insider 1 alone explores again (insider 2 and the market maker frozen); the market maker alone explores again (both insiders frozen). Run on the two-insider cells with a learning market maker; also refreshes the main runs |
| Impulse response | History cells with two insiders: in round 0 insider 1 plays its best one-round order against the frozen others; 25 rounds recorded, 200 replications per seed, from the market maker's most visited state |
| Certification (code) | (1) the 95% CI of Δ_X lies above the floor; (2) both insiders' ε < 0.0007; (3) after insider 1 alone re-explores, Δ_X stays at least half its value and above the floor; (4) Δ_X is above the floor in more than half the seeds. All four needed |
| Seeds | 30000 + 100 × the cell's position (`--list`); the two cells added while running come last (31400–31529) |
| Round cap | 3 × the slowest exploration, at least 10 million rounds |
| Loose convergence band | ±2 menu steps, the same economic width as ±1 on experiment 3's grids (31 orders and 60 λ values have half the step). With ±1, only 4 of 30 runs of the first cell met the rule within the cap; the run was restarted with ±2 before any results were kept |

**Commands**

```
python exp4.py --list
python exp4.py                         # all 16 cells (results merge; --cells for some)
python exp4.py --continuation          # the two variants on the two-insider cells with a learning market maker
python vis4.py
```

**Sanity checks before the full run** (real run lengths, 2 seeds):
- With synchronous insiders and no history (S × none), Δ_X ≈ 0 and each insider's slope is 0.757, exactly the grid's competitive slope, with ε ≈ 0.
- Asynchronous insiders (rule M × none, fixed control × none) under-trade by 7% to 17%, giving Δ_X 0.2 to 0.5 before subtracting the floor. That is the bias the one-insider baselines measure.

## Literature used here

- Dou, Goldstein & Ji (2025): Q-learning insiders in Kyle, profit-based Δ, market maker that does not learn.
- Calvano et al. (2020): impulse-response test of punishment.
- Green & Porter (1984): collusion under imperfect monitoring.
- Banchio & Mantegazza (2023): coordination without memory.
- Asker, Fershtman & Pakes (2022, 2024): update rules.
- Cont & Xiong (2024): learning market makers can reach spreads above the competitive level. Here the market maker is the one that might be exploited, not the one colluding.
- Cartea, Chang & Penalva (2022): grid coarseness (tick size) changes how much competition is possible, which is why this experiment uses the finer grid.
- Lanctot et al. (2017): NashConv.

Full references: `Experiment0.md`, Sources.

---

## Results (2026-11-28)

**What ran:**
- 16 cells × 30 seeds (14 designed, plus the two synchronous-insider controls added while running), on the 31-order, 60-λ grid.
- Cells with a synchronous agent are reported at their modal policy.
- Where most runs hit the round cap (rule M × price only, rule A × price only), the values are over all 30 seeds and are reported separately; those cells cannot be certified.
- About 2 hours on 2 cores, plus the continuation test (below).

### Two insiders

| Cell | Converged | λ vs. competitive grid λ | MM gap to own best λ | Δ_X | Δ_I | Δ_π(λ) | Insider 1's gap to its own best order | ε insider 1 / 2 | ε market maker |
|---|---|---|---|---|---|---|---|---|---|
| M, none | 30/30 | +2.8% | −0.2% | 0.36 | 0.26 | 0.32 | −11% | 0.011 / 0.011 | 0.0000 |
| M, price only † | 0/30 | +1.4% | +1.1% | 2.00 | 1.70 | 0.00 | −61% | 0.126 / 0.126 | 0.0002 |
| M, full | 30/30 | −13.4% | −9.8% | 1.22 | 0.64 | −0.40 | −35% | 0.106 / 0.106 | 0.0000 |
| MM fixed, async insiders, none | 30/30 | 0 (fixed) | — | 0.44 | 0.29 | 0.57 | −18% | 0.011 / 0.011 | — |
| MM fixed, async insiders, price only | 30/30 | 0 (fixed) | — | 2.00 | 1.71 | −0.15 | −61% | 0.131 / 0.131 | — |
| **S, none** | 29/30 | 0.0% | −0.3% | **0.000** | 0.000 | 0.000 | 0.0% | 0.0000 / 0.0000 | 0.0000 |
| **S, price only** | 30/30 | −0.4% | −0.4% | **0.003** | −0.011 | 0.004 | −0.2% | 0.0000 / 0.0000 | 0.0003 |
| **MM fixed, sync insiders, none** | 29/30 | 0 (fixed) | — | **0.000** | −0.001 | 0.000 | 0.0% | 0.0000 / 0.0000 | — |
| **MM fixed, sync insiders, price only** | 30/30 | 0 (fixed) | — | **0.000** | −0.001 | −0.001 | 0.0% | 0.0000 / 0.0000 | — |
| A, price only † | 0/30 | +6.7% | +6.1% | 2.08 | 1.80 | −0.33 | −59% | 0.140 / 0.140 | 0.024 |

† Most runs hit the cap; values over all 30 seeds.

**How to read the table:**
- Δ_X = 0 means competitive given the λ played, and 1 means cartel. Above 1 means the insiders trade less than a cartel would.
- Δ_π(λ) is the profit version against the λ played. Dou et al.'s Δ_π, against fixed benchmarks, is in the results file but is not meaningful when λ differs from the benchmark λ.

### One insider (baselines)

| Cell | λ vs. one-insider grid Kyle | MM gap | Insider rent | Insider's gap to its own best order | ε insider |
|---|---|---|---|---|---|
| M, none | −1.6% | −0.6% | +0.6% | −5.0% | 0.005 |
| M, price only | −3.3% | −1.1% | +1.2% | −8.9% | 0.011 |
| M, full | −8.5% | −6.5% | +7.5% | −7.2% | 0.012 |
| S, none † | −0.4% | −0.2% | +0.4% | +0.4% | 0.0001 |
| S, price only | −0.8% | −0.8% | +0.7% | −0.2% | 0.0000 |
| A, price only | −11.0% | −8.7% | +10.7% | −4.7% | 0.015 |

### Certification (section 5)

**No cell is certified.**
- Every cell with Δ_X clearly above its floor (all with asynchronous insiders) fails condition 2. Each insider could gain 0.011 to 0.14 per round, against a threshold of 0.0007.
- Every cell with synchronous insiders has Δ_X at or below its floor (0.000 to 0.003, against floors of 0.000 to 0.006), so there is nothing to certify.

### Impulse response (history cells; insider 1 plays its best one-round order once)

- **S, price only, and both synchronous-insider controls:** insider 1's best one-round order is its learned order (it is already best-responding), so nothing happens and insider 2 does not react.
- **MM fixed, async insiders, price only:** insider 1's best one-round order is 2.5 times its learned order. Insider 2 does not react at all: no punishment.
- **M, full:** insider 2 trades *less* after the deviation (−25% the next round), and λ barely moves. That is the opposite of punishment, which would mean trading more.

### What it shows

1. **No collusion between insiders once learning artifacts are removed.** Synchronous insiders trade exactly the competitive amount (Δ_X 0.000 to 0.003), with and without the ability to react to prices, against both a learning and a fixed market maker. Every agent is at its best response (ε ≤ 0.0003).
2. **Asynchronous insiders show large apparent restraint, and it is a learning artifact.**
   - Δ_X is 0.36 to 0.44 without history and about 2 with history.
   - It is not an equilibrium: ε 0.011 to 0.14, far above the threshold.
   - There is no punishment in the impulse response.
   - The cause is stale values learned while the partner explored. History makes it far larger (δ = 0.95).
   - One asynchronous insider alone under-trades by only 5% to 9%, so the effect comes from learning next to another learner.
3. **Q4: answered.** Measured against the λ played, two insiders do not restrain more than one insider does, once artifacts are removed.
4. **H3: not supported, and not testable in its stated form.** There is no certified collusion in the fixed-market-maker control to weaken: with synchronous insiders it is competitive (Δ_X 0.000), and with asynchronous insiders it is the same artifact as with a learning market maker (Δ_X 2.00 in both).
5. **Relation to Dou, Goldstein & Ji.** Their Q-learning insiders are asynchronous with history. Here, asynchronous insiders show strong "restraint" that fails every equilibrium check, while synchronous ones compete. Within these settings, the restraint asynchronous Q-learning insiders show looks like a learning artifact, not tacit collusion. Our exploration schedule and noise level differ from theirs, so this is a statement about our grid, not a replication.
6. **The λ channel appears again with two insiders** (M, full: λ −13.4%, MM gap −9.8%). As in experiment 3, it needs the insiders to see last round's λ.

### Continuation test (each learned policy restarted; one agent re-explores, the others keep learning)

| Cell | Before | Insider 1 re-explores alone | Market maker re-explores alone |
|---|---|---|---|
| M, none | Δ_X 0.36, insider 1 gap −11%, ε 0.011 | Δ_X 0.25, gap −8%, ε 0.003 / 0.006 | Δ_X 0.35 (no change) |
| M, price only † | Δ_X 2.00, gap −61%, ε 0.126 | Δ_X 1.60, gap −44%, ε 0.087 / 0.108 (still falling at the cap) | Δ_X 1.98 (no change) |
| M, full | Δ_X 1.22, gap −35%, ε 0.106 | **Δ_X 0.31, gap +1%**, ε 0.003 / 0.024 | Δ_X 1.20 (no change) |
| S, none | Δ_X 0.000 | Δ_X 0.000 (10/30 converged in the window; values unchanged) | Δ_X 0.001 |
| S, price only | Δ_X 0.003 | Δ_X 0.006 | Δ_X −0.012 |
| A, price only † | Δ_X 2.08, gap −59%, ε 0.140 | Δ_X 1.66, gap −41%, ε 0.097 / 0.116 (still falling at the cap) | Δ_X 2.05 (λ falls from +6.7% to +0.9%) |

† Most runs hit the cap; values over all 30 seeds.

**What it shows:**
- When insider 1 re-explores on its own, it moves straight to (or toward) its best response, and the "restraint" collapses.
  - In M full, Δ_X falls from 1.22 to 0.31, and insider 1 ends up trading its best order.
  - Insider 2 does not punish: it keeps its old policy, and its own ε rises to 0.024 because it is now the one under-trading.
- A collusive equilibrium would survive this test (condition 3); this one does not. It is the same result as the impulse response, from a different test.
- Re-exploration by the market maker alone changes nothing for the insiders. The artifact sits in the insiders' tables.
- Synchronous insiders stay at Δ_X ≈ 0 under every variant.
