# Version B: two competing market makers

**Project:** When Both Sides Learn (CS598)
**Status:** Designed, coded and run 2026-11-28. B1 passes. B2 run in full; continuation test on 4 of its 6 cells with an asynchronous agent (results at the end).
**Last updated:** 2026-11-28

Shared rules (update rules, history levels, learning settings, convergence, measures, equilibrium tests, rigor) are in `Experiment0.md`, Part 2. This file covers only what is specific to version B.

## In one sentence

Replace the single market maker, who minimises squared pricing error, with two market makers who compete for the order flow and keep the profit they make. We ask whether the λ channel and the underpricing found in experiment 3 survive, and whether the two market makers learn to price above the competitive level.

## Why this experiment

- **The λ channel depends on the objective.** In experiment 3 (version A) the market maker kept λ low because an insider who trades more after a low λ makes order flow more informative, which lowers squared error. A profit-seeking market maker gains nothing from that at the margin. If the insider is at its best response, a small change in how much it trades does not change the market maker's expected profit. So the channel should disappear or reverse. That is the test.
- **Zero profit should come from competition, not from the reward.** This is how Kyle's market makers are usually justified (Bertrand competition among market makers).
- **Competing Q-learners can price above the competitive level.** Calvano et al. (2020) find it for two firms setting prices; Cont & Xiong (2024) for market makers setting spreads. Here it would mean λ above Kyle: market makers earning rents from the insider and the noise traders.

## The market

Each round:

1. Nature draws v and the noise traders' order u.
2. The insider sends an order x. The two market makers each post a price impact, λ₁ and λ₂, without seeing the order flow.
3. **The lower λ fills the whole order** y = x + u at p = λ_min · y and earns y(p − v). The other earns 0.
4. **On a tie, each fills half** and earns half of y(p − v).

The insider trades against the winning λ. Menus are experiment 0's default grid: 15 orders, and 30 λ values from half to double Kyle λ.

## Agents and state

| Agent | Action | Reward |
|---|---|---|
| Insider | order for the current v | x(v − p) |
| Market maker k (k = 1, 2) | λ_k from the menu | its share of y(p − v) |

History levels (`Experiment0.md`, 2.3), adapted to two market makers:

| Level | Insider sees | Each market maker sees | δ |
|---|---|---|---|
| none | v | nothing | 0 |
| price only | v, last price bucket | own last λ bucket, rival's last λ bucket, last price bucket | 0.95 |
| full | v, last **winning** λ bucket, last price bucket | same as price only | 0.95 |

- **Each market maker's table:** 5 × 5 × 5 states × 30 λ values = 3,750 cells, the same size as the insider's table at "full" in experiment 3.
- **What it mirrors:** seeing the rival's last λ is the price memory Calvano et al. give their firms.
- **The insider never sees which market maker won,** only the winning λ (at "full").

## Update rules

| Label | Insider | Market makers |
|---|---|---|
| A | asynchronous | asynchronous |
| S | synchronous | synchronous |
| M | asynchronous | synchronous |

Rule I (only the insider synchronous) is left out. In experiment 3 it only magnified the market maker's stale values, which A and M already separate.

**Synchronous updates are exact here too:**
- **Market maker:** after the round it knows y, v and the rival's λ. For every λ′ on its menu it computes what it would have earned (win, tie or lose against the rival's λ) and the next state that λ′ would have led to.
- **Insider:** it recovers u = p/λ_min − x and computes x′(v − λ_min(x′ + u)) for every x′.

**Learning rates and exploration:**
- Asynchronous α = 0.003 and synchronous α = 0.001 for every agent, K = 3 (the experiment 3 values).
- These were calibrated for the squared-error reward. Stage B1 checks that they also work with the profit reward before stage B2 runs.

**Starting Q-values:** each action's discounted payoff if the other agents chose uniformly at random from their menus (Calvano et al.).

## Benchmarks (computed exactly on the grid)

**Competitive.**
- The pure Nash equilibria of the market makers' one-round pricing game, with the insider either fixed at the grid-Kyle orders (B1) or best-responding to the winning λ (B2).
- In both cases there are exactly two, both symmetric:

| Common λ | vs. grid Kyle | Profit per market maker per round |
|---|---|---|
| 0.4771 (menu point 10) | 0% (grid Kyle) | 0.008 |
| 0.5013 (menu point 11) | +5.1% | 0.032 |

- Undercutting from point 11 to point 10 wins the whole flow but at a lower profit (0.016 < 0.032), so point 11 is also an equilibrium.
- Prices from point 10 to 11 therefore count as competitive. Experiment 0's uniqueness rule is relaxed here, and the report says so.

**Joint profit.**
- Because noise traders trade regardless of price, joint market-maker profit keeps rising with λ up to the top of the menu (2 × Kyle λ: 0.47 per market maker per round with a best-responding insider).
- There is no natural cartel price: the menu sets the upper end.

**Collusion index for market makers:** Δ_MM = (π − π_comp) / (π_top − π_comp)
- π: average profit per market maker.
- π_comp: the lower competitive equilibrium's profit (0.008).
- π_top: the profit per market maker at the top of the menu.
- 0 means competitive; 1 means the most the menu allows. **Caveat:** the upper end is set by the menu, not by demand, so Δ_MM is only comparable within this design.

## Stages

**B1, validation: the insider is fixed at the grid-Kyle orders; the two market makers learn.**
- Cells: update rule (A, S) × history (none, with history). With the insider fixed, its history level does not matter.
- 4 cells, 30 seeds each.
- **Pass:** under S without history, at least 90% of seeds settle with the winning λ within 10% of grid Kyle. That checks the code and the learning rates.
- The other three cells are results, not checks.

**B2: all three learn.**
- Cells: update rule (A, S, M) × history (none, price only, full), ratio 1, 15 orders.
- 9 cells, 30 seeds each.
- Seeds: B1 starts at 20000 and B2 at 21000, 100 apart per cell.
- Round cap: 3 × the slowest exploration, at least 10 million rounds.

## What to measure

| Measure | How |
|---|---|
| Winning λ vs. grid Kyle | Mean λ_min over the evaluation window |
| Inside the competitive range? | Share of seeds whose modal winning λ is menu point 10 or 11 |
| Ties | Share of rounds where λ₁ = λ₂ |
| Market maker profit, Δ_MM | Expected profit per market maker per round (noise removed) |
| Insider rent; price informativeness | As in experiment 3 |
| Insider's gap to its own best order | As in experiment 3 |
| NashConv, per agent | Exact value iteration with the other two frozen, over visited states and over all states (below) |
| Continuation test | Variants below |
| Impulse response (history cells) | Below |

**Exact NashConv with three agents.**
- **Joint state:** the next round's state depends only on (λ₁'s bucket, λ₂'s bucket, price bucket). The bucket of the winning λ is the lower of the two buckets, because buckets are runs of neighbouring λ values.
- **Each market maker's problem** with the other two frozen is therefore a finite problem on that joint state, solved by value iteration as in experiment 3.
- **The insider's best response** is computed on (v, λ₁ bucket, λ₂ bucket, price bucket). That is more than it sees, so its ε is an upper bound.

**Continuation variants:**
1. control: keep learning, no new exploration;
2. both market makers explore again, insider frozen;
3. insider explores again, market makers frozen;
4. market maker 1 alone explores again, the other two frozen. This is the cleanest check of whether its price is a best response.

**Impulse response** (Calvano et al.), history cells only:
- After convergence, freeze all policies and turn exploration off.
- Start from the most visited state.
- For one round, force market maker 1 to undercut: one menu step below the winning λ.
- Then everyone follows their learned policies again.
- Record both λ values, the insider's slope and both market makers' profits for 25 rounds, averaged over 200 replications per seed.
- A rival that drops its λ after an undercut is punishing.

## Questions (stated before any version B run)

- **QB1:** with profit-seeking market makers, does the λ channel disappear? Compare "full" with "price only" under S and M. In experiment 3 it moved λ by 4 to 23 points.
- **QB2:** do competing Q-learning market makers price above the competitive range (Δ_MM > 0), and does it pass the certification in `Experiment4.md` (deviations do not pay, the continuation test holds, punishment shows in the impulse response)? Expected only with history.
- **QB3:** does the stale-value underpricing of experiment 3 reappear? Here it would show as a winning λ below its holder's own best λ, and below the competitive range, under rule A.

## Pass or stop

- B1 must pass before B2 runs.
- If B1 fails, recalibrate the market makers' α on the profit reward (bias-first rule) and say so.
- B2 has no pass rule; its results are findings and are classified with the table in `Experiment0.md`, 2.7.

## Outputs and code

- `expB.py`: kernel, benchmarks, NashConv, continuation test, impulse response.
- `experimentB_results.json`
- `visB.py` → `experimentB.png`

## Literature used here

- Calvano et al. (2020): Q-learning firms setting prices; state = last prices; impulse response; Δ.
- Cont & Xiong (2024): learning market makers in dealer markets reach supra-competitive spreads.
- Colliard, Foucault & Lovo (2022): Q-learning market makers facing clients who do not learn.
- Asker, Fershtman & Pakes (2022, 2024): update rules.
- Kyle (1985): competitive market makers as the justification for zero expected profit.

Full references: `Experiment0.md`, Sources.

---

## Results (2026-11-28)

**What ran:**
- B1: 4 cells, all 30 seeds.
- B2: 9 cells, all 30 seeds.
- The continuation test on 4 of the 6 B2 cells with an asynchronous agent: A × none, A × price only, A × full, M × none.
- About 2.5 hours on 2 cores. The cloud workspace restarted once mid-run; the finished cells were saved and the rest re-run.
- **Deviation from the plan:** the continuation test was stopped before M × price only and M × full (about 1 h 45 min). Under rule M the market makers update synchronously, so they have no stale values to test, and their equilibrium question is answered by the exact NashConv and the impulse response.

**Code checks:**
- NashConv gives exactly 0 when both market makers sit at either competitive equilibrium.
- It gives the one-round undercutting gain (0.008) one step above.
- The model's expected market-maker profit matches the simulated profit within ±0.001.

### B1: insider fixed at the grid-Kyle orders — PASS

| Update rule, history | Converged | Winning λ vs. grid Kyle | In competitive range | Ties | Δ_MM | ε per market maker |
|---|---|---|---|---|---|---|
| S, none | 30/30 | +4.6% | 100% (all at the upper equilibrium) | 100% | 0.05 | 0.0000 |
| S, with history | 30/30 | +10.1% | 0% (all one step above) | 100% | 0.10 | 0.007 |
| A, none | 30/30 | +36.6% | 0% | 100% | 0.38 | 0.13 |
| A, with history | 30/30 | +58.4% | 0% | 89% | 0.60 | 0.23 |

The check (S without history: at least 90% of seeds within 10% of grid Kyle) passes with 100%. The learning rates calibrated for squared error work for the profit reward.

### B2: all three learn

| Update rule, history | Converged | Winning λ vs. grid Kyle | Modal step vs. grid Kyle | Δ_MM | Insider rent | Insider slope | Price informativeness (Kyle 0.496) | ε market makers | ε insider |
|---|---|---|---|---|---|---|---|---|---|
| A, none | 30/30 | +35.9% | +7 | 0.43 | −27% | −33% | 0.31 | 0.12 / 0.12 | 0.004 |
| A, price only | 30/30 | +72.2% | +15 | 0.79 | −43% | −45% | 0.22 | 0.23 / 0.23 | 0.007 |
| A, full | 22/30 | +78.0% | +17 | 0.84 | −45% | −48% | 0.21 | 0.26 / 0.26 | 0.004 |
| S, none | 19/30 | +2.9% | +1 (competitive) | 0.04 | −3% | −1% | 0.49 | 0.0000 | 0.0002 |
| S, price only | 30/30 | +10.2% | +2 | 0.13 | −9% | −13% | 0.43 | 0.007 / 0.005 | 0.0000 |
| S, full | 30/30 | +10.2% | +2 | 0.13 | −9% | −13% | 0.43 | 0.014 / 0.015 | 0.0000 |
| M, none | 12/30 | +0.8% | 0 (competitive) | 0.02 | −2% | −9% | 0.45 | 0.0000 | 0.007 |
| M, price only | 30/30 | +9.8% | +2 | 0.13 | −10% | −13% | 0.43 | 0.008 / 0.005 | 0.005 |
| M, full | 30/30 | +10.2% | +2 | 0.14 | −10% | −13% | 0.43 | 0.010 / 0.011 | 0.003 |

**Notes on the table:**
- **Ties:** the two market makers post the same λ in 97% to 100% of rounds in every cell.
- **Converged:** the cells that do not all converge are those where a synchronous agent keeps switching between neighbouring actions (S × none, M × none) and A × full. Means over all 30 seeds differ from the converged means by at most 3 points of λ.

**Impulse response (history cells).** Market maker 1 undercuts once, one step below the winning λ. Rival's λ vs. grid Kyle, averaged over seeds:

| Cell | Before | Round 0 (MM 1 undercuts) | Round 1 | Round 2 | Round 5 | Round 25 |
|---|---|---|---|---|---|---|
| S, price only | +10.2% | +10.2% | +4.7% | +8.1% | +9.7% | +10.2% |
| S, full | +10.2% | +10.2% | +4.6% | +9.6% | +9.9% | +10.2% |
| M, price only | +9.8% | +9.8% | +4.0% | +7.8% | +9.4% | +9.8% |
| A, full | +78% | +84% | +73% | +76% | +78% | +78% |

**Continuation test (B2):**

| Cell | Before | Both market makers explore again | Market maker 1 alone explores again |
|---|---|---|---|
| A, none | +35.9%, ε 0.12 / 0.12 | +32.9% | +30.5%; ε of MM 1 falls to 0.002, of MM 2 rises to 0.24 |
| A, price only | +72.2%, ε 0.23 / 0.23 | +71.6% | +67.0%; ε of MM 1 0.010, MM 2 0.44 |
| A, full | +78.0%, ε 0.26 / 0.26 | +46.9% | +68.2%; ε of MM 1 0.015, MM 2 0.50 |
| M, none | +0.8%, ε 0 / 0 | +3.2% | 0.0%; ε 0.003 / 0.003 |

The control variant (keep learning, no new exploration) and the insider-alone variant change nothing in any cell.

### What it shows

**QB1: the λ channel disappears with profit-seeking market makers. Confirmed.**
- "Full" and "price only" give the same outcome under both update rules: S +10.2% and +10.2%; M +9.8% and +10.2%.
- Insider rent is −9% to −10% at both levels.
- In version A the same comparison moved λ by 23.5 points (S) and 4.5 points (M). The channel existed only because the version-A market maker minimised squared error.

**QB3: stale values come back, with the opposite sign.**
- Asynchronous market makers price far *above* the competitive range (+36% to +78%) and nearly always tie.
- Each could gain 0.12 to 0.26 per round by undercutting, so the outcome is not an equilibrium.
- When one market maker explores again alone, it finds the undercut: its ε drops to 0.002–0.015 and it takes the whole flow one step lower.
- When both explore again together, they climb back up (+33% and +72%; +47% in A × full). That is the same pattern as version A's "both learn" continuation.
- **The mechanism matches version A, but the sign flips.** During exploration the rival's λ is random, so a low λ often loses money and a high λ rarely trades. The values of undercutting are set then and never revised.
- **Effect on the insider:** it trades 33% to 48% less, so prices become much less informative (0.21 to 0.31, against 0.496). The insider earns 27% to 45% less than at Kyle.
- **Classification:** learning artifact. It is spurious collusion in the sense of Calvano et al. (2023), and the asynchronous counterpart of Asker, Fershtman & Pakes's finding.

**QB2: synchronous market makers with history settle one step above the competitive range.**
- **The outcome:** λ +10% (menu point 12), Δ_MM 0.13, insider rent −9% to −10%. It is the same with and without the insider seeing λ, and under S and M.
- **Punishment is visible.** After a one-round undercut, the rival drops to the undercut price the next round, and both return to +10% within about 5 rounds. That is the reward-and-punishment pattern Calvano et al. report.
- **But undercutting still pays.** ε is 0.005 to 0.015 per market maker. The one-round gain from undercutting at point 12 is 0.011, so the punishment removes some of it, but not all.
- **Certification (`Experiment4.md`) needs ε below 10% of the per-market-maker gain over competition** (0.046, so ε < 0.005). It fails in every cell.
- **Classification:** supra-competitive with a punishment response, but not an equilibrium of the learned strategies.
- **Caveat:** synchronous runs stop under the loose rule, which allows each greedy λ to wander by ±1 menu step. That is exactly the distance between point 12 and the upper competitive equilibrium (point 11), so some of the remaining ε may be runs caught one step from where they would settle.

**Without history, synchronous market makers are competitive** (S +2.9%, M +0.8%, ε 0), as theory says.

### Consequences for the project

1. **The underpricing and the λ channel of experiment 3 are specific to the squared-error market maker (version A).** With competing profit-seeking market makers, λ is at or above Kyle in every cell, and the insider earns less than at Kyle, not more.
2. **Stale values are the common thread.** They push λ down when the reward is squared error, and up when the reward is profit and the market makers compete. In both versions, synchronous updating removes them.
3. **The one supra-competitive outcome that is not a learning artifact** (synchronous market makers with history, one step above the competitive range) shows punishment but does not pass certification. It is small: Δ_MM 0.13 and an insider loss of about 10%.
4. **Experiment 4 should use rule M or S for its market makers,** so that insider collusion is not confounded with market-maker stale values in either direction.

---

## Re-check (2026-11-28): modal policy and one market maker re-exploring alone

**What ran:**
- Every cell with a synchronous agent was re-run on the same seeds.
- Each state's greedy action is tracked over the final 100,000 rounds, and the run is also evaluated at its **modal policy** (the most frequent greedy action), with the flip rate (`Experiment0.md`, 2.5). Learning is unchanged: every run reproduces its stored values exactly.
- On the four synchronous cells with history, the continuation variant "market maker 1 alone explores again" was added (`--variants mm1_alone_reexplores`).

**Snapshot vs. modal policy:**

| Cell | Winning λ, snapshot | Winning λ, modal | ε market makers, snapshot | ε, modal | Greedy-λ changes per 100,000 rounds |
|---|---|---|---|---|---|
| B1, S, none | +4.6% | +5.1% | 0 / 0 | 0 / 0 | 226 |
| B1, S, history | +10.1% | +10.1% | 0.007 / 0.008 | 0.008 / 0.009 | 15 |
| B2, S, none | +2.9% | +5.1% | 0 / 0 | 0 / 0 | 246 |
| B2, S, price only | +10.2% | +10.2% | 0.007 / 0.005 | 0.008 / 0.006 | 9 |
| B2, S, full | +10.2% | +10.2% | 0.014 / 0.015 | 0.015 / 0.017 | 8 |
| B2, M, none | +0.8% | +3.8% | 0 / 0 | 0 / 0 | 469 |
| B2, M, price only | +9.8% | +9.9% | 0.008 / 0.005 | 0.008 / 0.006 | 16 |
| B2, M, full | +10.2% | +10.2% | 0.010 / 0.011 | 0.010 / 0.011 | 0 |

- **Without history,** the market makers keep switching between the two competitive equilibria (points 10 and 11). The modal policy mostly picks the upper one, still inside the competitive range, with ε 0.
- **With history,** the greedy λ hardly moves (0 to 17 changes per 100,000 rounds), and the modal result equals the snapshot. **The caveat in the results above is resolved:** the +10% outcome is a stable policy, not a run caught one step from where it would settle.

**Market maker 1 alone explores again** (market maker 2 and the insider frozen):

| Cell | Before: profit per market maker, ties | After: profit MM 1 / MM 2 | Ties after | ε MM 1 / MM 2 after (modal) | Winning λ after |
|---|---|---|---|---|---|
| S, price only | 0.054 each, 100% | 0.061 / 0.039 | 52% | 0.0002 / 0.135 | +9.6% |
| S, full | 0.054 each, 100% | 0.069 / 0.033 | 42% | 0.0003 / 0.122 | +9.6% |
| M, price only | 0.055 each, 100% | 0.062 / 0.042 | 63% | 0.0001 / 0.098 | +9.4% |
| M, full | 0.055 each, 100% | 0.066 / 0.038 | 69% | 0.0001 / 0.088 | +9.2% |

- **Market maker 1 finds a better strategy every time.** In some states it undercuts and takes the flow; in others it stays above the rival. Its profit rises 13% to 28% and its own ε drops to about 0.
- **The rival is left far from its best response** (ε 0.09 to 0.14), and the winning λ falls only slightly (+9.2% to +9.6%).

**Conclusion for QB2.**
- **It holds up:** the one-step supra-competitive outcome under synchronous market makers with history survives the modal-policy check.
- **It is still not an equilibrium:** a market maker that re-learns alone finds a profitable deviation within one exploration phase.
- **Classification:** supra-competitive with a punishment response, not an equilibrium of the learned strategies, not certified. This confirms the earlier verdict with a stronger test.
