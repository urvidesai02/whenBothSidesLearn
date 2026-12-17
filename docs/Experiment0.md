# Experiment 0 and design reference

**Project:** When Both Sides Learn (CS598)
**Status:** Experiment 0 done (2026-11-21). Part 2 and Part 3 revised 2026-11-27 after experiment 3, and again 2026-11-28 after version B (changes marked **(B)**).
**Last updated:** 2026-11-29 (experiment 5 run)

This file is the reference while building. Part 1 is the full design of experiment 0. Part 2 holds the design rules that apply to every experiment. Part 3 records the decisions that settle them. Part 2 was revised on 2026-11-27, after experiment 3 showed that the update rule and what each agent remembers drive the results.

Each later experiment has its own design file: `Experiment1.md` to `Experiment5.md`. Those files cover only what is specific to that experiment and point back here for everything shared.

---

# Part 1: Experiment 0

## In one sentence

No agent learns in experiment 0. Both sides play the textbook Kyle strategies, and we record what "correct" looks like before any learning starts.

## What it is for

1. **Check the code.** If the simulator can't reproduce Kyle's formulas with perfect agents, every later result is meaningless.
2. **Compute the grid benchmark.** Learners can only pick from a menu of orders and prices (the grid), so they can't hit Kyle's exact numbers. We need the best they could possibly do on that menu. Otherwise rounding error looks like a finding.
3. **Measure the noise floor.** Perfect agents still get different average profits each run, just from luck in the random draws. Later, any difference smaller than this luck is not a result.

## The market in one round

1. Nature draws the asset value v and the noise traders' order u, independently.
2. The insider sees v and sends an order x.
3. The market maker sees only the total order y = x + u and sets the price p = λy.
4. Payoffs:
   - insider gets x(v − p)
   - noise traders get u(v − p)
   - market maker gets y(p − v)

Settings: σᵥ = 1, σᵤ = 1.

## Part A: check against Kyle's formulas (no grid)

Everything is continuous here: v ~ N(0, 1), u ~ N(0, 1), insider plays x = βv, market maker plays p = λy.

| Quantity | Kyle value |
|---|---|
| Insider trading intensity β | 1 |
| Price impact λ | 0.5 |
| Insider expected profit | 0.5 |
| Noise traders' expected loss | 0.5 |
| Market maker expected profit | 0 |
| Price informativeness, 1 − Var(v \| p)/σᵥ² | 0.5 |

**Checks**

- Simulated averages fall within 3 standard errors of the table.
- **Zero-sum identity:** every round, insider + noise traders + market maker profits sum to exactly 0, because money only moves between them. If this ever fails, there is a bug.
- Informativeness is measured as the squared correlation between v and p. In this model that equals 1 − Var(v | p)/σᵥ², so it should come out at 0.5.

## Part B: the grid benchmark

### Cutting v into 10 values (following Dou, Goldstein & Ji)

Dou et al. replace the normal value with 10 equally likely points. Each point is the midpoint of a slice holding 10% of the probability. We do the same with N(0, 1):

`v ∈ {±0.126, ±0.385, ±0.674, ±1.036, ±1.645}`, each with probability 0.1.

The cut-up version has a slightly smaller spread: σᵥ ≈ 0.938 instead of 1. Like Dou et al., we compute benchmarks with this σᵥ. The targets move:

| Quantity | Textbook Kyle | Kyle with cut-up v |
|---|---|---|
| β | 1 | 1.066 |
| λ | 0.5 | 0.469 |
| Insider expected profit | 0.5 | 0.469 |
| Price informativeness | 0.5 | 0.5 |

Linear Kyle is still the answer here, because the best λ and the best β only depend on averages of squares, not on the exact shape of the distribution. The market maker is still restricted to a linear price rule p = λy.

### The action menus

**Grid size: 15 points.** Calvano et al. (2020) and Dou et al. (2025) both use 15, so we use it as the baseline and stay directly comparable. A 31-point version is tested in experiment 3.

**Market maker's λ menu: 30 points from half to double Kyle λ, about 0.23 to 0.94.**

- It needs a lower limit, because at very small λ the insider wants enormous orders.
- Half-to-double gives the market maker the same room to price too low or too high. H1 needs both directions.
- This width is a modeling choice that theory can't pin down: the Kyle equilibrium is a single point and says nothing about how wrong a learner might be. We state it as an assumption in the report.
- Dou et al.'s price grid uses 31 points, so 30 is close.

**Insider's order menu: 15 points from 0.35× to 2.15× the Kyle order, separately for each value of v (mirrored for negative v).**

How this is grounded:

1. **The rule from the literature.** Calvano and Dou build each menu to cover every benchmark the agent might need, plus a 10% margin on each side. Dou's menu only covers two points, the competitive and the cartel order. That works because their market maker is a regression rule that always prices close to correctly, not a Q-learner.
2. **Applied to our game.** Our market maker learns, so its λ can be wrong. The order that matters for the insider is its best response to whatever λ the market maker is using right now, which is x = v/(2λ). So the menu covers the best response to every λ on the market maker's menu.
3. **The numbers.** Best responses to λ from 0.23 to 0.94 run from 0.5× to 2× the Kyle order. Adding the 10% margin gives 0.35× to 2.15×.
4. **Two-insider benchmarks fit inside.** Per insider, the competitive order is about 0.71× and the cartel order is 0.5× the Kyle order.

Why not Dou's tight menu: if the market maker sets λ too low, the insider should trade much more than Kyle says. A tight menu would block that response and hide the effect H1 is looking for. This is the one place we depart from the literature, and the report says so.

**Cost of the wider menu:** each step is about 0.13× the Kyle order. The point nearest the Kyle order sits at 0.993×, under 1% off. The two-insider benchmarks land about 4% from their nearest points. Experiment 3's 31-point cells test whether this rounding changes any conclusion.

### Computing the grid equilibrium (exact, no simulation)

Alternate two best-response steps until neither changes:

- **Market maker step:** given the insider's strategy, the best λ is E[xv] / (E[x²] + σᵤ²). Pick the nearest point on the λ menu.
- **Insider step:** given λ, the best order for each v is v/(2λ). Pick the nearest point on the order menu.

The result is the grid equilibrium. Experiments 1 to 3 are scored against it, not against textbook Kyle. Calvano et al. do the same thing: they compute the Nash price on their price grid, not the textbook one.

### The two-insider case

Do the same for two insiders, so experiment 4 has its targets ready. With cut-up v (Dou et al.'s formulas, I = 2):

| | Competitive | Cartel |
|---|---|---|
| λ | 0.442 | 0.469 |
| Order per insider (× one-insider Kyle order) | 0.71 | 0.5 |
| Price informativeness | 2/3 | 1/2 |

Compute the grid versions of both columns the same way as above.

**Experiment 4 uses its own grid: 31 orders and 60 λ values** (same ranges, finer steps). Two reasons, both found by experiment 0:

- On the 15-order grid, two competing insiders have more than one equilibrium (see "Checking each benchmark is unique" below), so there is no single competitive benchmark to score against. On the 31-order grid it is unique.
- On the 30-point λ menu, the competitive and cartel λ are only 1 step apart, so the market maker can barely tell them apart. On the 60-point menu they are 3 steps apart.

### Checking each benchmark is unique

A grid can have several equilibria. If it does, "distance from the benchmark" depends on which one you pick. So experiment 0 counts every equilibrium on every grid it uses, by exhaustive search rather than random starting points:

1. For each λ on the menu, the insiders' game splits into a separate small game for each value of v, because each value's profit adds up on its own. List every equilibrium of each small game.
2. Combine them across the 10 values, and keep only the combinations to which that same λ is the market maker's best response.
3. Report how many distinct outcomes (λ and total order) and how many distinct strategy profiles survive. Swapping the two insiders' labels counts as the same profile.

A benchmark is usable only if it is unique. The code also confirms that the equilibrium it reports is one of those the search found.

## Part C: the noise floor

Run the Part A and Part B strategies for 30 seeds and record how much each average moves from seed to seed. That spread is pure luck.

**Rough prediction:** per-round insider profit has a standard deviation of about 0.87. Averaged over 100,000 rounds, the luck is about ±0.005 (95% range). That is well below the 0.03 gap between competitive (0.47) and collusive (0.50) two-insider profit.

**Decision:** use a **100,000-round evaluation window** in every later experiment. It also matches the 100,000-round convergence window taken from Calvano et al.

**Caveat:** experiment 0 only measures luck. Learning agents also wobble because they keep exploring, so their spread will be bigger. Later experiments still need their own confidence intervals.

## Pass criteria

- [ ] Part A averages are within 3 standard errors of the Kyle table. (With four checks at 2 standard errors, at least one would fail by pure chance about 1 run in 5, so the code uses 3.)
- [ ] The zero-sum identity holds exactly in every round.
- [ ] The Part B grid equilibrium is found, one-insider and two-insider, and its gap from discretized Kyle is reported.
- [ ] Every benchmark an experiment uses is the only equilibrium on its grid.
- [ ] The Part C seed-to-seed spread matches the rough prediction (about ±0.005 at 100,000 rounds).

## Outputs to record

For each case (continuous, one-insider grid, two-insider grid), record:

- β (or the order per v) and λ
- insider, noise-trader and market-maker profits
- price informativeness
- the seed-to-seed standard deviation of each

These numbers are the targets for experiments 1 to 4. Save them to one results file that later experiments read.

---

# Part 2: Design rules for all experiments

**Revised 2026-11-27, after experiment 3.** Experiment 3 and three follow-up tests (`Experiment3.md`) showed that when both sides learn, λ settles below Kyle for three separate reasons:

1. **Stale values.** The market maker updates only the λ it plays, so its values for other λ go out of date.
2. **The λ channel.** The insider reacts to last round's λ.
3. **Insider bias.** The insider's own learning bias.

So the update rule and what each agent remembers are now factors to study, not fixed choices. Changes from the 2026-11-21 version are marked **(revised)** or **(new)**.

**Revised again 2026-11-28, after version B** (`ExperimentB.md`). With two competing market makers that keep their profit:
- **The λ channel disappeared.** It exists only for a market maker that minimises squared error.
- **Asynchronous market makers priced far *above* competitive** (+36% to +78%), instead of below. The cause is again stale values: each could have gained by undercutting, and one exploring alone found the undercut.
- **Synchronous market makers with history settled one menu step above the competitive range,** with a visible punishment pattern, but undercutting still paid.

So stale values in an asynchronous market maker move λ by tens of points in either direction, depending on its objective. That would swamp anything later experiments try to measure. Changes from this revision are marked **(B)**:
- market makers update synchronously in core cells (2.3);
- synchronous runs are judged by their most frequent policy, not a snapshot (2.5);
- the continuation test gains a variant where each agent explores again alone (2.7);
- two new rigor rules (2.8);
- experiment 4's cells (2.2).

## 2.1 Staging (revised)

Run in this order. Each stage starts only when the one before it passes.

| Exp | What happens | Design file |
|---|---|---|
| 0 | No learners. Benchmarks and noise floor. | this file |
| 1 | The insider learns against a market maker fixed at the grid-Kyle λ. **(revised)** Adds the calibration of the insider's synchronous learning rate (done: α = 0.001). | `Experiment1.md` |
| 2 | The market maker learns against an insider fixed at the grid-Kyle orders. | `Experiment2.md` |
| 3 | Both learn. **(revised)** Update rule × history (the mechanism grid), learning speed, robustness. | `Experiment3.md` |
| 4 | Extension: two learning insiders and a learning market maker. **(revised)** Same factors; collusion scored against the λ the market maker actually plays. | `Experiment4.md` |
| B | **(moved up)** Two competing market makers who each earn y(p − v); the lower λ wins the order flow. Tests whether the λ channel survives a market maker that cares about profit, not squared error. **Done 2026-11-28.** | `ExperimentB.md` |
| 5 | Stretch: DQN instead of tabular Q-learning. | `Experiment5.md` |

**Order from here (B):** version B and experiment 4 are done (2026-11-28); experiment 5 is done (2026-11-29).

**Why version B moved ahead of experiment 5.** The largest effect in experiment 3 (λ 25% below Kyle) only works because the market maker minimises squared error and is willing to lose money for more informative order flow. Version B tests that directly. DQN only asks whether the results depend on the algorithm.

## 2.2 Experiment grid (revised)

Fixed before running anything. Every cell is reported, including the uninteresting ones. Defaults: σᵥ = 1, σᵤ = 1, 15 orders and 30 λ values, 30 seeds, tabular Q-learning, exploration from 2.4. Update rules and history levels are defined in 2.3.

| Exp | What varies | Cells | Status (2026-11-27) |
|---|---|---|---|
| 0 | Both agents fixed at Kyle | 1 | Done |
| 1 | σᵤ (1, 2), after calibration sweeps. **(new)** Synchronous insider calibration | 2 + sweeps | Done (synchronous sweep 2026-11-27: α = 0.001) |
| 2 | σᵤ (1, 2) asynchronous; synchronous at σᵤ = 1 | 3 + sweeps | Done |
| 3, block 1: mechanism **(new)** | Update rule (A, S, M, I) × history (none, price only, full), ratio 1, 15 orders; plus 2 learning-rate controls | 14 | Done: exploratory runs (2026-11-27) and the confirmatory re-run on fresh seeds (2026-11-28) |
| 3, block 2: speed | Ratio (0.1, 1, 10) × grid (15, 31) × history (none, full), update rule A | 12 | Done |
| 3, block 2b: speed without precision **(new)** | The slower side updates on 1 round in 10 at the same α. Ratio (0.1, 10) × update rule (A, M) × history (none, full), 15 orders | 8 | Done (2026-11-28) |
| 3, block 3: robustness | Slower exploration × history (none, full), update rule A | 2 | Done |
| 4 **(revised, B)** | Two insiders, 31 orders and 60 λ values. Core: update rule M × history (none, price only, full), with the matching one-insider baselines. H3 control: market maker fixed at the competitive λ (history none and price only). Robustness: rule S × history (none, price only), with baselines; rule A × price only, with its baseline, to show the size of the stale-value artifact. Added while running: fixed market maker with synchronous insiders (none, price only) | 3 + 3 + 2 + 4 + 2 + 2 | **Run 2026-11-28.** Synchronous insiders are competitive (Δ_X 0.000 to 0.003); asynchronous-insider restraint is a stale-value artifact; nothing certified |
| B | B1: market makers learn, insider fixed (update rule A, S × history none, yes); B2: all three learn (A, S, M × none, price only, full) | 4 + 9 | Done (2026-11-28) |
| 5 | DQN, "full" and "price only" (ratio 1, 15 orders), after a single-learner pilot | 2 | **Run 2026-11-29.** The λ channel survives with DQN (full: λ −30%, rent +45%; price only: λ −2%); DQN is not at an equilibrium (approximate ε 0.02 to 0.05) |

**Applies to every two-sided cell:**
- the continuation test, wherever an agent updates asynchronously;
- NashConv over all states, not only the visited ones (2.7).

The σᵤ = 2 cells of experiments 1 and 2 check that results scale with σᵤ/σᵥ as theory says. If compute forces a cut, the report says which cell was dropped.

## 2.3 The agents

**Insider**
- Action: an order from its menu for the current v (Part 1).
- Reward: x(v − p).
- Because it picks an order separately for each v, it can learn a nonlinear strategy.

**Market maker (version A)**
- Action: λ from its menu.
- Reward: −(p − v)². Its best response is the competitive rule p = E[v | y], so zero expected profit comes from the reward, not from competition.
- It chooses λ before seeing y.

**Market maker (version B)**
- Two market makers post λ₁ and λ₂. The lower λ wins the flow and earns y(p − v). Zero profit must then emerge from competition.

### Update rules (new: a factor)

| Label | Insider | Market maker | Why |
|---|---|---|---|
| A | asynchronous | asynchronous | The main design of Calvano et al. and Dou et al. |
| S | synchronous | synchronous | Asker, Fershtman & Pakes's alternative; no stale values on either side |
| M | asynchronous | synchronous | Removes the market maker's stale values only. Closest to Dou et al., whose market maker is a regression rule that always prices from recent data rather than a Q-learner |
| I | synchronous | asynchronous | The reverse control |

- **Asynchronous:** an agent updates only the action it played.
- **Synchronous:** it also works out what every other action would have earned this round and updates all of them (2.4).
- **Why this is now a factor.** In experiment 3, an asynchronous market maker stopped playing the better λ values and their values went stale. That alone kept λ about 5% to 7% below its own best λ. Under M the gap closes.
- **Core cells use a synchronous market maker (B).**
  - From experiment 4 on, core cells use rule M (or S). Rules A and I appear only as robustness cells that measure the artifact.
  - The reason: in version B the same stale values pushed λ *up* by 36 to 78 points, against 5 to 21 points *down* in experiment 3. An asynchronous market maker's λ mostly reflects how it learned, not the market.
  - Insiders keep updating asynchronously in core cells, as in Calvano et al. and Dou et al. Their stale values are smaller and are measured against the one-insider baseline. *Experiment 4 showed this does not hold with two insiders:* two asynchronous insiders under-trade by 35% to 60% with history, a stale-value artifact that synchronous insiders do not show (`Experiment4.md`).

### History levels (revised: a factor; was decision 6)

| Level | Insider sees | Market maker sees | Discount δ |
|---|---|---|---|
| none | current v | nothing | 0 |
| price only | current v, last price bucket | last λ bucket, last price bucket | 0.95 |
| full | current v, last λ bucket, last price bucket | last λ bucket, last price bucket | 0.95 |

**What each level allows:**
- **None:** no agent can react to the past. Any departure from Kyle is learning bias, including Banchio & Mantegazza's spontaneous coupling, where two learners' estimation errors become correlated.
- **Price only:** insiders can still react to prices. That is the monitoring Green & Porter's collusion needs, so experiment 4 needs it. But the insider cannot react to the market maker's λ directly.
- **Full:** adds the channel experiment 3 found. A lower λ today makes the insider trade more tomorrow, which makes order flow more informative and lowers the market maker's squared error. With both sides synchronous this held λ 25% below Kyle; at "price only" it fell to 2%.

**Buckets (unchanged):**
- **λ buckets:** the λ menu split into 5 equal runs of neighbouring values (6 values each on the 30-point menu, 12 on the 60-point menu).
- **Price buckets:** 5 equal-probability buckets. The edges are the quintiles of the price under grid-Kyle play, computed once from the experiment 0 benchmark and then fixed.
- **Why 5 and 5:** at "full" it keeps the insider's table (10 × 5 × 5 states × 15 orders = 3,750 cells) about the size of Calvano's (225 states × 15 prices = 3,375 cells).

**Timing (unchanged):** agents never see this round's λ before acting. In Kyle the insider knows the pricing rule. Ours learns about it from last round's λ ("full") or only through prices ("price only"). If it saw the current λ, it would only need to best-respond to a posted number.

For comparison, Dou et al.'s insider state is {last price, last v, current v}, close to our "price only".

## 2.4 Learning algorithm

Tabular Q-learning with decaying ε-greedy exploration (Watkins & Dayan, 1992), matching Calvano, Colliard et al. and Dou et al. Exploration is random (ε-greedy), not mechanical; Calvano et al. (2023) show this choice affects whether collusion is genuine.

| Setting | Choice | Source |
|---|---|---|
| Learning rate α | Calibrated in experiments 1 and 2 (not Calvano's 0.15, see below). Asynchronous: 0.003 for both sides at ratio 1. Synchronous: 0.001 for both sides, each calibrated alone (experiment 2; experiment 1, step 3 **(new)**) | Calibration; Dou et al. (2025) use 0.01 in a noisy Kyle market |
| Discount factor δ | 0.95 with history ("price only" and "full"); 0 without | Calvano et al. (2020) and their appendix |
| Exploration | ε = exp(−βt), with β chosen per agent from its table size and α (see below) | Calvano et al. (2020) appendix, adapted |
| Starting Q-values | Each action's discounted payoff if the other side picks uniformly at random from its menu | Calvano et al. (2020); Dou et al. (2025) |
| Updating | **(revised)** A factor: A, S, M, I (2.3) | Asker, Fershtman & Pakes (2022, 2024) |

**Why not Calvano's α = 0.15: our rewards are noisy.** In Calvano's market, profit is a fixed function of the two prices. In ours, every round's payoff also depends on random noise-trader flow u and a fresh v. A quick pilot (5 seeds, agents without history, one side learning) showed what that does:

| Learner (opponent fixed at grid Kyle) | Setting | Result |
|---|---|---|
| Market maker | α = 0.15 | Settles 1 to 8 menu steps below the target λ; 4 of 5 seeds outside 10% |
| Market maker | α = 0.01 | All 5 seeds within 1 menu step of the target |
| Market maker | α = 0.001, same exploration | 3 of 5 seeds outside 10%: exploration ended before Q-values settled |
| Market maker | synchronous, α = 0.15 or 0.01 | Greedy λ keeps switching (12,000 to 72,000 times per 100,000 rounds); never settles |
| Insider | α = 0.15 | Trades 36% to 50% less than its best response |
| Insider | α = 0.01, β = 9 × 10⁻⁵ or 9 × 10⁻⁶ | Trades 9% to 20% less in most seeds |
| Insider | α = 0.003, β = 3 × 10⁻⁶ | Within 2% to 8% of its best response in all 5 seeds |

With a large α, one unlucky draw can make a good action look bad. Once exploration fades, that action is never tried again. So α and exploration are calibrated on the single-learner experiments 1 and 2 (bias-first rule, `Experiment1.md`), the leftover bias is measured, and the result is frozen for experiments 3 to 5.

**Exploration rule.** An agent makes about 1/β exploratory moves in total, so each table cell gets about 1/(β × cells) of them. Q-learning with step size α needs on the order of 1/α samples per cell to average out noise, so β = 1/(ν × cells) with ν = K/α, and K is set in calibration (K = 3). Table sizes:

| Agent and table | Cells |
|---|---|
| Insider, 15 orders: full / price only / none | 3,750 / 750 / 150 |
| Insider, 31 orders: full / price only / none | 7,750 / 1,550 / 310 |
| Market maker, 30 λ values: with history / none | 750 / 30 |
| Market maker, 60 λ values: with history / none | 1,500 / 60 |

The "visits per cell" formula assumes states are visited about evenly. It is our approximation of Calvano's measure, not their exact formula.

**Learning-rate ratio.** The ratio is α of the market maker divided by α of the insider. The faster side uses the calibrated α and the slower side is scaled down: ratio 0.1 means the market maker uses α/10, ratio 10 means the insider does.

**Speed without precision (new).** With a smaller α the slower side is also more precise, because each update averages more noise. Experiments 1 and 2 showed this matters. Block 2b separates the two:
- The slower side updates on only 1 round in 10, chosen at random, with the same α as the faster side.
- It gets a tenth of the updates, so it is slower, but each update is as noisy as the fast side's.
- Its ε decays per update, not per round, so it explores each cell as often as in the main cells.

**Synchronous updating, how it works.**
- **Market maker:** after the round it knows y and v, so it can compute −(λ′y − v)² for every λ′ and the next state each λ′ would have led to.
- **Insider:** from p, λ and its own x it can recover the noise u = p/λ − x and compute x′(v − λ(x′ + u)) for every x′.
- Both updates are exact.
- Synchronous runs never meet the strict convergence rule: neighbouring actions keep trading the lead. They use the loose rule (2.5).

**Known limitations.** 30 seeds (Calvano and Dou use 1,000 sessions) is smaller than the literature, and so is the round cap (Calvano allowed up to 1 billion). Both go in the report.

## 2.5 Convergence

- **Strict rule** (every agent asynchronous): every agent's greedy policy stays unchanged for 100,000 consecutive rounds, counted only after exploration is below 1% (Calvano et al.).
- **Loose rule** (any agent synchronous): every state's greedy action stays within ±1 menu step for 100,000 rounds, after exploration is below 1%. Label it as a different rule.
- **Judge synchronous runs by their most frequent policy (B).**
  - The loose rule lets a greedy action wander by one menu step. In version B that is exactly the distance between the upper competitive price and the supra-competitive one.
  - So a synchronous run is evaluated, and its ε computed, at its **modal policy**: in each state, the greedy action held most often over the final 100,000 rounds.
  - Also report the **flip rate**: how often the greedy action changed in that window.
  - A result that depends on a single menu step is stated for the modal policy, with the flip rate beside it.
- **Hard cap (revised):** 3 × the slowest agent's exploration time, **but at least 10 million rounds**. With the old cap, the no-history cell with a synchronous market maker had only 2.1 million rounds, and 26 of 30 runs hit it. A run that hits the cap is "not converged".
- **Converged is not the same as correct, or as best-responding.** In experiment 3 the asynchronous market maker met the strict rule while 5% to 7% below its own best λ. Check accuracy, the gap to each agent's own best action, and the tests in 2.7, not convergence alone.
- Report the share of seeds that converge. Never average non-converged runs into the main results; report them separately.
- **Report time to converge** (den Boer, Meylahn & Schinkel).
- If two-sided learning never converges, measure the period and amplitude of the cycles in β and λ. That is a finding, not a failure.

## 2.6 Measuring outcomes

After convergence, freeze exploration and run a 100,000-round evaluation window (from Part 1C).

- **β and λ vs. benchmark:** compare to the grid benchmark from experiment 0. The insider's learned slope is the least-squares slope of its greedy order on v, weighted by how often each state occurs.
- **Insider rents:** average insider profit vs. the benchmark profit.
- **Price informativeness:** the squared correlation of v and p, and 1 − E[Var(v | p)]/Var(v) estimated with 20 equal-count price buckets. For a nonlinear insider only the second is meaningful.
- **Market maker's gap to its own best λ (revised; was only for a nonlinear insider):**
  - Take the λ on its menu with the smallest average (p − v)² against the insider's actual play in the window. Report the learned λ's gap to it, in % and menu steps, for every cell.
  - Without history this is exactly its best response.
  - With history the market maker may rationally depart from it (the λ channel), so read it together with its ε (2.7).
- **Insider's gap to its own best order (new):** its order compared with the best order on its menu against the λ actually played, for each v.
- **History baselines:** the spread of each agent's greedy action across visited states (from experiments 1 and 2).

## 2.7 Testing equilibrium (revised)

Three checks, from weakest to strongest. Each tells a different kind of departure from Kyle apart from the others.

**1. Continuation test (new; every cell with an asynchronous agent).** Start from the converged Q-tables and continue the run in these ways:

| Variant | Insider | Market maker |
|---|---|---|
| Control | keeps learning, no new exploration | keeps learning, no new exploration |
| Market maker re-explores | frozen | explores again from ε = 1 |
| Insider re-explores | explores again from ε = 1 | frozen |
| Both learn, market maker re-explores | keeps learning | explores again from ε = 1 |
| **Each agent alone re-explores (B)** | one agent at a time explores again from ε = 1; every other agent frozen | |

- **Why the "alone" variant (B).** It is the cleanest check of whether an agent's action is its best response. In version B, one market maker exploring alone found the undercut (its ε fell from 0.12–0.26 to 0.002–0.015), while both exploring together climbed back to the high price.
- **With several agents of one kind** (two insiders, two market makers), run it for one of them; they are symmetric.

If an outcome moves when one agent re-explores against a frozen opponent, it was not that agent's best response. It was left over from how the agent learned. Runs are exactly reproducible from their seed, so the test re-runs the seed rather than storing Q-tables. Method and first results: `Experiment3.md`.

**2. NashConv over visited states (as before).** For each agent: freeze all the others, compute its best possible strategy exactly by value iteration, and record how much more it would earn per round than its learned strategy. That gain is the agent's ε; NashConv is the sum over agents (Lanctot et al., 2017). States are weighted by how often learned play visits them, so this checks **Nash equilibrium** of the learned strategies.

**3. NashConv over all states (new).** The same computation, reported for every state, not only those visited:
- the largest per-state gain;
- the average gain with all states weighted equally.

A large gain in a state that is never visited means the reaction holding the outcome together is not credible: if that state were reached, the agent would not follow through. This is the subgame-perfection check, needed for the λ channel (`Experiment3.md`). It needs the greedy policies, which are now stored in the results file.

**Classifying a departure from Kyle:**

| Result of the checks | Classification |
|---|---|
| Moves in the continuation test, or disappears when the agent concerned updates synchronously | Learning artifact (spurious, as Calvano et al. 2023 use the word) |
| Survives the continuation test, ε near 0 over visited states, large gains elsewhere | Nash equilibrium of the learned strategies, but not credible |
| Passes all three | Equilibrium within the grid |

Collusion screens, impulse response and certification with two insiders: `Experiment4.md`.

## 2.8 Rigor rules

1. **Fix the grid before running.** No picking interesting cells afterward.
2. **Validate first.** Experiments 1 and 2 must hit their benchmarks within 10% before anything else runs. If not, assume a bug.
3. **Separate "learning failed" from "learning found something else."** Check convergence, the gap to each agent's own best action, the continuation test and NashConv before calling anything a result. A lone insider already trades too little when α is too large (2.4), so experiment 1's leftover bias is the floor any later restraint must beat.
4. **Genuine vs. spurious.** Learners can reach high prices where collusion is impossible by design (Calvano et al., 2023), and more thorough exploration can make "seemingly collusive" Q-learners compete (Abada & Lambin, 2023; Abada, Lambin & Tchakarov, 2024). Any collusion-like result must survive the slower-exploration cells and the continuation test.
5. **Robustness (revised).** A finding that disappears when you change the grid size (15 vs. 31), exploration speed, starting Q-values or the algorithm (DQN) is an artifact. Update rule and history level are now factors: a finding is stated for the combinations where it holds.
6. **Controls.** Experiment 0 (no learning), the "none" history level, and the learning-rate controls in experiment 3.
7. **Uncertainty.** 30 seeds, means with 95% confidence intervals, every cell reported. A result smaller than the noise floor from experiment 0 is not a result.
8. **Scope claims to the grid.** Write "within these settings, Kyle holds when X and fails when Y", not "learning agents do Z". Grid coarseness itself changes competition (Cartea, Chang & Penalva on tick size; experiment 0 on the λ menu).
9. **Negative results count.** "Kyle survives here" is a finding.
10. **(new) Explanations found by looking at results are exploratory until confirmed on fresh seeds.** Questions Q1 to Q4 below were formed after seeing experiment 3. The whole mechanism block is therefore re-run on seeds it has never used, and the report labels which results are exploratory and which are confirmed.
11. **(new) Report causes separately.** For any departure from Kyle, say how much comes from stale values (update rule A vs. M), the λ channel ("full" vs. "price only") and the insider's own bias (experiment 1's floor), using the mechanism block. Do not report a single "two learners underprice" number.
12. **(B) A result that changes between an asynchronous and a synchronous market maker is attributed to stale values** unless a test shows otherwise. Claims about the market are made from cells with a synchronous market maker.
13. **(B) Punishment in the impulse response is not enough to certify collusion.** In version B the rival matched an undercut and prices returned within about 6 rounds, yet undercutting still paid (ε above the threshold). Certification needs every condition in `Experiment4.md`.
14. **(B) State which market-maker objective a result holds for.** The squared-error market maker (version A) and competing profit-seeking market makers (version B) gave opposite signs: λ below Kyle with insider rents, against λ at or above Kyle with insider losses.

## 2.9 Hypotheses and questions (revised)

**Stated before any learning runs (2026-11-21), with their status:**
- **H1:** a market maker that learns more slowly than the insider lets the insider earn rents above the benchmark. *Status:* not supported as stated. Rents rose with the ratio, and they came from the market maker not best-responding at every ratio. Re-tested with block 2b, where slower does not mean more precise (2026-11-28): still not supported. A slower market maker does not raise rents (under rule A they fall), while a slower insider raises them under rule A.
- **H2:** with both sides learning, β and λ cycle around the Kyle values instead of converging. *Status:* not supported; runs settle.
- **H3:** an adaptive market maker weakens the insider collusion Dou et al. find against a non-learning market maker, confirmed only if deviation tests show it. *Status:* **not supported (experiment 4).** There is no certified collusion against a fixed market maker to weaken: synchronous insiders are competitive there (Δ_X 0.000), and asynchronous insiders show the same artifact with a fixed or a learning market maker (Δ_X 2.00 at price only in both).

**Formed after experiment 3 (2026-11-27). Exploratory until confirmed on fresh seeds (rule 10); statuses from the confirmatory runs of 2026-11-28 (`Experiment3.md`, "Revised runs"):**
- **Q1 (stale values):** an asynchronous market maker sets λ below its own best λ because the values of λ it stopped playing are out of date. The gap closes under update rule M and in the continuation test. *Status: confirmed.* Asynchronous market makers sit 4% to 21% below their own best λ; re-exploring against a frozen insider closes the gap and removes the rent; synchronous market makers have ε ≤ 0.0002.
- **Q2 (λ channel):** with "full" history, a market maker that does not suffer from stale values still sets λ below its one-round best, because the insider trades more after a low λ. The effect disappears at "price only". *Status: confirmed.* Under M, λ goes from −8.0% (full) to −4.1% (price only), and the gap to its own best λ from −7.0% to +0.5%; under S, from −24.6% to −1.5%. At the modal policy (2026-11-28): M −8.4% → −4.5%, S −24.6% → −0.8%; a synchronous market maker without the channel has ε 0.0000 and, under S without history, lands exactly on grid Kyle.
- **Q3 (credibility):** is the λ channel credible (all-states NashConv), and does it survive a profit-seeking market maker (version B)? *Status: credibility answered.* It is a Nash equilibrium but not subgame perfect: the insider's reaction after a higher λ is not a best response (worst-state gain 0.0058 per round under S). *Version B (2026-11-28):* the channel does not survive. With two competing profit-seeking market makers, "full" and "price only" give the same λ (+10%) under both S and M (`ExperimentB.md`). *Experiment 5 (2026-11-29):* the channel survives a change of algorithm. With DQN on both sides, λ is 30% below Kyle at "full" and 2% below at "price only" (`Experiment5.md`).
- **Q4 (experiment 4):** measured against the λ the market maker actually plays, do two insiders restrain their orders more than one insider does, at "price only" and at "full"? Comparing the two levels separates insiders coordinating with each other from the λ channel. *(B: tested with a synchronous market maker, rule M.)* *Answer (experiment 4):* **no**, once learning artifacts are removed (synchronous insiders: Δ_X 0.000 to 0.003). Asynchronous insiders restrain a lot (Δ_X 0.36 to 2.0), but it fails every equilibrium check: ε up to 0.14, no punishment in the impulse response, and the restraint collapses when insider 1 alone explores again (M full: 1.22 → 0.31). At "full" the λ channel appears again (λ −13.4%).

**Version B (stated before its runs, 2026-11-28; `ExperimentB.md`):**
- **QB1:** the λ channel disappears with competing profit-seeking market makers. *Confirmed.*
- **QB2:** they price above the competitive range and pass certification. *Partly:* one menu step above (Δ_MM 0.13) with a punishment pattern, but undercutting still pays, so it is not certified.
- **QB3:** stale values return under rule A. *Confirmed, with the opposite sign* (λ far above competitive).

## 2.10 Code plan (revised)

One shared file plus one file per experiment (split from the original single `kyle.py` on 2026-11-22):

- `common.py`: settings, the market and grid menus, exact expected outcomes, informativeness measures, learning constants (δ, convergence window, exploration end, pass rule, `LOOSE_BAND`, `MAIN_SIGMA_U`), `exploration_times` and the bias-first rule (`bias_first`).
- `exp0.py` … `exp3.py`: each holds its own kernels, runner and command-line options. New experiments get a new `exp{N}.py`.
- Each experiment writes `experiment{N}_results.json` and has one plotting file, `vis{N}.py`, which saves `experiment{N}.png`.
- **Speed:** the learning loops use Numba, about 6 million rounds per second per core.

**Already in `exp3.py` (2026-11-27):**
- a separate update rule for each agent (`sync_i`, `sync_m`);
- the "price only" history level (`ins_lam`);
- the continuation test (`--continuation`).

**Already in `exp1.py` (2026-11-27):** the synchronous insider and the "price only" state (`--stage sync`).

**Added 2026-11-28 (`exp3.py`, items 1–7 below; `exp4.py`, item 8).**

1. **Name cells by their factors**, for example `upd=M,hist=price,ratio=1,n_x=15`. The exploratory cells keep their old names in the results file, for the record.
2. **Store the greedy policies** of both agents in the results file (revised cells). They are small integer tables. Q-tables are not stored, because runs are exactly reproducible from the seed; the continuation test now re-runs the seed with the same kernel as the main runs.
3. **NashConv over all states** in `exp3_nashconv`: per-state gains, their maximum and their equal-weight average.
4. **Speed without precision:** an option for the slower side to update on 1 round in 10, with ε decaying per update.
5. **Round cap** of at least 10 million rounds.
6. **Gap to the insider's own best order** (2.6).
7. **Fresh seeds for the confirmatory re-run** of block 1 (a new seed series, 9000 onward).
8. **`exp4.py`:** three learning agents, the λ-conditional collusion index Δ_X (using experiment 0's per-value equilibrium solver at each λ), the one-insider baseline cells on the 31 × 60 grid, and the fixed-market-maker control.
9. **(B) Modal policy and flip rate** for synchronous runs: track each state's greedy action over the final 100,000 rounds; evaluate and compute ε at the modal policy (2.5). *Done 2026-11-28 in `exp3.py` and `expB.py`* (no random draws, so stored runs reproduce exactly; results under `modal` in each run). Also in `exp4.py`.
10. **(B) Continuation variant "each agent alone re-explores"**: in the two-agent `exp3.py` the existing "market maker re-explores" and "insider re-explores" variants already freeze the other agent; `expB.py` has "market maker 1 alone" (the two market makers are symmetric) and now `--variants` to run only that one. `exp4.py` has "insider 1 alone" and "market maker alone".

Status: experiments 0, 1 (including the synchronous insider) and 2 pass. Experiment 3 ran its 16 original cells, 9 exploratory cells, and the revised runs (confirmatory block 1, its continuation test, block 2b) (`Experiment3.md`). Version B is run (`expB.py`, `ExperimentB.md`). Experiment 4 is run, with continuation test (`exp4.py`, `Experiment4.md`). Experiment 5 is run (`exp5.py`, `Experiment5.md`; DQN in PyTorch).

## 2.11 What experiment 0 found (updated 2026-11-21)

Every check passed. Things to carry into later experiments:

1. **Uniqueness.** One insider and the cartel have a single equilibrium on every grid. Two competing insiders on the 15-order grid do not: there are 2 outcomes (λ 0.4528 with profit 0.443, and λ 0.4286 with profit 0.452) and 513 strategy profiles. On the 31-order grids they are unique. This is why experiment 4 moved to 31 orders.
2. **The λ menu is the coarse part, not the order menu.** On the 30-point menu, steps are about 0.024, roughly 5% of Kyle λ, and the competitive and cartel λ are only 1 step apart. On the 60-point menu (experiment 4) the step is 0.012, they are 3 steps apart, and every grid λ is within 1.1% of theory.
3. **The collusion gap depends on the grid.** Cartel minus competitive total profit is 0.027 in theory and 0.014 on the experiment 4 grid. So Δ must always use the grid benchmarks for that exact grid, never the theory numbers.
4. **The gap is still detectable.** On the experiment 4 grid, 0.014 is about 4.6 seed-to-seed standard deviations at 100,000 rounds. Informativeness separates the two much more clearly: 0.674 competitive vs. 0.473 cartel.
5. **Rounding on the experiment 4 grid is small.** λ is within 1.1% of theory, the competitive order slope within 0.4%, and the cartel slope 6% below theory.
6. **Two informativeness measures.** With v on 10 values, the squared correlation (linear) and the exact 1 − E[Var(v | p)]/Var(v) (Bayes) differ slightly: 0.496 vs. 0.500 for one insider. The code reports both. The 20-bucket estimator for nonlinear strategies is biased low by under 0.01.
7. **Noise floor matches prediction.** Measured seed-to-seed spread is within 20% of the formula in every case.

---

# Part 3: Decisions

Decided 2026-11-21, following the review of current methods in the literature and a learning-rate pilot; updated 2026-11-22 after experiment 1 and 2026-11-27 after experiment 3. Change any of them here first, then in the experiment files.

| # | Question | Decision | Where it is used |
|---|---|---|---|
| 1 | Learning settings | **Revised:** Calvano's structure (δ = 0.95, ε = exp(−βt), ε-greedy), but α and β calibrated in experiments 1 and 2, because α = 0.15 failed the pilot in our noisy market | 2.4, `Experiment1.md`, `Experiment2.md` |
| 1a | Insider α (experiment 1 calibration) | **α = 0.003, K = 3**, by the bias-first rule: largest α with at least 90% of seeds passing and the whole 95% CI of the mean slope error within ±5%. The first rule picked α = 0.03, K = 30, which failed on fresh seeds | `Experiment1.md`, Results |
| 1b | Market maker α (experiment 2 calibration) | **Asynchronous α = 0.03, K = 30; synchronous α = 0.001, K = 3**, both by the bias-first rule. At ratio 1 experiment 3 uses α = 0.003 for both sides (the smaller calibrated value). Ratios 0.1 and 10 use α = 0.0003 for the slower side; calibrated 2026-11-22 for both sides, both pass | `Experiment2.md`, Results |
| 1c | Insider synchronous α **(new, 2026-11-27)** | **α = 0.001, K = 3**, by the bias-first rule (experiment 1, step 3, run 2026-11-27). Slope error −0.01%; α = 0.003 never settles. The same value the exploratory synchronous cells used | `Experiment1.md`, step 3 |
| 2 | State detail | 5 buckets for last λ, 5 for last price; β set from table size and the calibrated α | 2.3, 2.4 |
| 3 | Round cap | **Revised:** 3× the slowest agent's exploration time, at least 10 million rounds; report time to converge | 2.5 |
| 4 | Starting Q-values | Payoff if the other side picks uniformly at random | 2.4 |
| 5 | Deviation test | **Revised:** continuation test, NashConv over visited states and over all states, plus a Calvano-style impulse response with two insiders | 2.7, `Experiment3.md`, `Experiment4.md` |
| 6 | Does the insider see last round's λ? | **Revised 2026-11-27: studied as a factor** (history levels none, price only, full). Experiment 3 showed it creates the λ channel. It never sees this round's λ | 2.3 |
| 7 | Updating mode | **Revised 2026-11-27: studied as a factor** (A, S, M, I), no longer a robustness check. **Revised 2026-11-28 (B):** from experiment 4 on, core cells use a synchronous market maker (rule M; S as robustness); rule A only as a robustness cell measuring the stale-value artifact | 2.3, `Experiment3.md`, `Experiment4.md`, `ExperimentB.md` |
| 8 | Exploration robustness | One slower-exploration setting (β ÷ 4) in experiment 3 | 2.2, `Experiment3.md` |
| 9 | Market maker's best-response gap **(new)** | Reported in every cell, with its ε. Insider rents count as more than a learning artifact only if the market maker is close to its own best response, or the departure is explained by the λ channel | 2.6, 2.7 |
| 10 | Slower vs. more precise **(new)** | Block 2b slows a side by letting it update on 1 round in 10 at the same α, so speed and precision are separated | 2.4, `Experiment3.md` |
| 11 | Exploratory vs. confirmed **(new)** | Questions found after seeing results are re-tested on fresh seeds; the report labels which is which | 2.8, 2.9 |
| 12 | Order of extensions **(new)** | Version B before experiment 5. **Done:** version B and experiment 4 run 2026-11-28; experiment 5 run 2026-11-29 | 2.1 |
| 13 | Experiment 4 collusion measure **(new)** | Scored against the λ the market maker actually plays (Δ_X), with matching one-insider cells as the baseline; Δ_I and Δ_π kept for comparison with Dou et al. | `Experiment4.md` |
| 14 | Judging synchronous runs **(B)** | At the modal policy over the final 100,000 rounds, with the flip rate reported; the loose rule only decides when to stop | 2.5 |
| 15 | Continuation test **(B)** | Adds "each agent alone re-explores" | 2.7 |
| 16 | Market-maker objective in experiment 4 **(B)** | Version A (one market maker minimising squared error), because H3 compares with Dou et al., whose market maker prices by regression. Version B results are stated alongside: the objective changes the sign of the market maker's error. Four agents (two insiders, two competing market makers) are out of scope | `Experiment4.md`, `ExperimentB.md` |


---

## Sources

- Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335. Closed-form benchmarks.
- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial intelligence, algorithmic pricing, and collusion. *American Economic Review*, 110(10), 3267–3297 ([online appendix](https://aeaweb.org/doi/10.1257/aer.20190623.appx)). 15-point grid with a 10% margin, benchmarks computed on the grid, convergence rule, learning settings, exploration matched to table size.
- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2023). Algorithmic collusion: Genuine or spurious? *International Journal of Industrial Organization*, 90, 102973 ([repository](https://cris.unibo.it/handle/11585/952593)).
- Abada, I., & Lambin, X. (2023). Artificial intelligence: Can seemingly collusive outcomes be avoided? *Management Science*, 69(9), 5042–5065 ([record](https://econpapers.repec.org/RePEc:inm:ormnsc:v:69:y:2023:i:9:p:5042-5065)).
- Abada, I., Lambin, X., & Tchakarov, N. (2024). Collusion by mistake: Does algorithmic sophistication drive supra-competitive profits? *European Journal of Operational Research*, 318(3), 927–953 ([record](https://faculty.essec.edu/research/14992-collusion-by-mistake-does-algorithmic-sophistication-drive-supra-competitive-profits)).
- Asker, J., Fershtman, C., & Pakes, A. (2022). Artificial intelligence, algorithm design, and pricing. *AEA Papers and Proceedings*, 112, 452–456 ([AEA](https://www.aeaweb.org/doi/10.1257/pandp.20221059)); and (2024) The impact of artificial intelligence design on pricing, *Journal of Economics & Management Strategy*, 33(2), 276–304.
- Banchio, M., & Mantegazza, G. (2023). Artificial intelligence and spontaneous collusion. [arXiv:2202.05946](https://arxiv.org/abs/2202.05946).
- den Boer, A. V., Meylahn, J. M., & Schinkel, M. P. Artificial collusion: Examining supracompetitive pricing by Q-learning algorithms. *Management Science* ([DOI](https://pubsonline.informs.org/doi/10.1287/mnsc.2024.08557)).
- Cartea, Á., Chang, P., & Penalva, J. (2022). Algorithmic collusion in electronic markets: The impact of tick size. SSRN 4105954 ([PDF](https://smallake.kr/wp-content/uploads/2022/12/SSRN-id4105954.pdf)).
- Cont, R., & Xiong, W. (2024). Dynamics of market making algorithms in dealer markets: Learning and tacit collusion. *Mathematical Finance*, 34(2), 467–521 ([Oxford repository](https://ora.ox.ac.uk/objects/uuid:38c0a628-d6cc-4160-be23-9337a1c02951)).
- Colliard, J.-E., Foucault, T., & Lovo, S. (2022). Algorithmic pricing and liquidity in securities markets. [CEPR Discussion Paper 17606](https://cepr.org/publications/DP17606).
- Deng, S., Schiffer, M., & Bichler, M. (2025). Exploring competitive and collusive behaviors in algorithmic pricing with deep reinforcement learning. [arXiv:2503.11270](https://arxiv.org/abs/2503.11270v1).
- Dou, W. W., Goldstein, I., & Ji, Y. (2025). AI-powered trading, algorithmic collusion, and price efficiency. [NBER Working Paper 34054](https://econpapers.repec.org/paper/nbrnberwo/34054.htm) ([paper PDF](https://www.iese.edu/wp-content/uploads/2025/01/1.-paper-Dou-et-al.pdf)). 10-point value grid, benchmarks with discretized σᵥ (0.938), 15-point order menu with a 10% margin, 31-point price grid, state, learning settings, profit-based Δ.
- Friedrich, P., & Teichmann, J. (2020). Deep investing in Kyle's single period model. [arXiv:2006.13889](https://arxiv.org/abs/2006.13889). Both sides trained with deep networks in the one-shot Kyle model.
- Green, E. J., & Porter, R. H. (1984). Noncooperative collusion under imperfect price information. *Econometrica*, 52(1), 87–100.
- Lanctot, M., et al. (2017). A unified game-theoretic approach to multiagent reinforcement learning. [arXiv:1711.00832](https://arxiv.org/abs/1711.00832). NashConv.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.

All derived numbers (0.938, 1.066, 0.469, 0.442, menu ranges, noise estimates, exploration speeds) were computed for this design and should be re-checked by the code.
