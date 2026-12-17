# Experiment 5: deep reinforcement learning (stretch)

**Project:** When Both Sides Learn (CS598)
**Status:** Run 2026-11-29 (pilot, then the two cells, 30 seeds each). Results at the end of this file.
**Last updated:** 2026-11-29 (coded and run). Earlier: 2026-11-28 (after version B: report the market maker's gap to its own best λ in both directions; runs after experiment 4)

Shared rules (agents, state, learning settings, convergence, measures, rigor) are in `Experiment0.md`, Part 2. This file covers only what is specific to experiment 5.

## In one sentence

Replace tabular Q-learning with DQN for both sides in one experiment-3 configuration, to see whether the findings depend on the algorithm.

## Why this experiment

- **The algorithm can change the answer.** Deng, Schiffer & Bichler find that PPO and DQN generally end up closer to the competitive (Nash) outcome than tabular Q-learning. If our experiment-3 results vanish with DQN, they are a property of tabular Q-learning, not of two-sided learning.
- **Friedrich & Teichmann** trained both Kyle agents with deep networks and reached Kyle. DQN with history and the learning-rate set-up is the bridge between their result and ours.
- **Deep RL is what practitioners use.** Cont & Xiong use a decentralized multi-agent deep RL (actor-critic) method for market makers.

## Setup

| Item | Choice |
|---|---|
| Agents | Both insider and market maker use DQN |
| Actions | The same menus as experiment 3 (15 orders, 30 λ values), so the grid benchmarks still apply |
| Inputs | Insider: v, last λ, last price, as numbers rather than buckets. Market maker: last λ, last price. Deep networks don't need the buckets |
| Configuration | Ratio 1, 15-order grid, "full" history (one cell); a second cell at "price only" if time allows, to see whether the λ channel appears with DQN |
| Seeds | 30 if compute allows; otherwise at least 10, with the reduced count stated in the report |
| DQN details | Standard: experience replay, target network, Huber loss, ε-greedy. Network size, learning rate and replay size set in a short pilot on experiment 1's set-up (insider alone), then frozen |

**Noisy rewards matter here too.** The experiment 1 and 2 pilot showed noisy rewards bias tabular learners. Experience replay averages over many past rounds, which may reduce that bias. Report DQN's single-learner accuracy from the pilot alongside the two-sided result.

## What to measure

The same as experiment 3's cells, compared side by side with the matching tabular cells in experiment 3's block 1 (ratio 1, 15 orders, same history level).

- **Compare with both update rules A and S.** DQN sits between them. Like an asynchronous learner it only learns from actions it took. But experience replay re-uses past rounds, and the network shares what it learns across neighbouring actions, so stale values should matter less.
- **Report the market maker's gap to its own best λ.** This shows whether DQN avoids the stale-value artifact. Version B showed the artifact can push λ up as well as down depending on the objective, so report its sign as well as its size.

**NashConv is approximate here.** The exact method needs a finite state set. Map DQN's greedy action onto the bucketed states (at each bucket's middle values), then run the same value iteration. Label the result as approximate.

## Pass or stop

- No pass rule.
- **If the DQN pilot can't recover experiment 1's benchmark within 10%,** stop and report that, rather than running the two-sided cell.

## Optional extension

PPO in place of DQN, the method Deng, Schiffer & Bichler found most competitive. Same configuration and measures.

## Outputs

- `experiment5_results.json`
- `vis5.py` → `experiment5.png`: DQN vs. tabular, side by side for each experiment-3 measure.

## Literature used here

- Deng, Schiffer & Bichler (2025): DQN and PPO vs. tabular Q-learning in pricing.
- Friedrich & Teichmann (2020): deep networks on both sides of Kyle.
- Cont & Xiong (2024): deep RL market makers.
- Lanctot et al. (2017): NashConv.

Full references: `Experiment0.md`, Sources.

---

## Implementation notes (code: `exp5.py`, plots: `vis5.py`; written 2026-11-29)

| Topic | What the code does |
|---|---|
| Library | PyTorch (CPU). All seeds of a cell train at once as independent networks (batched matrix products): each seed has its own weights, replay buffer, optimizer state and random draws |
| Network | Two hidden layers of 64 units (ReLU); one output per action (15 orders or 30 λ values) |
| Inputs | Insider: v, last λ (as λ / grid-Kyle λ − 1) and last price, at "full"; v and last price at "price only". Market maker: last λ and last price at both levels. All scaled to about unit size |
| DQN | Experience replay (100,000 rounds), batch 64, one update every 4 rounds after 5,000 warm-up rounds, soft target network (τ = 0.005), Huber loss, Adam |
| Discount | δ = 0.95, as in the tabular history cells. Q is kept in per-round units: target (1 − δ) r + δ max Q_target(s′) |
| Exploration | ε = exp(−βt), reaching 1% halfway through training, as in the tabular cells; training continues with ε → 0 |
| Length | 2 million rounds per run, then a 100,000-round greedy evaluation window |
| Measures | The tabular measures (`exp3.py`'s `_outcome`), computed on the networks' actual play in the evaluation window |
| Approximate NashConv | Each network's greedy action is read on the bucketed states (5 λ buckets × 5 price buckets), with each bucket represented by the mean λ or price seen in it during evaluation (its middle value if unvisited). The same exact value iteration as `exp3.py` then runs on those tables. `projection_agree_*` reports how often the table's action equals the network's actual action in the evaluation window |
| Settled? | `policy_moved_*`: the share of visited states whose bucket-table action changed between 90% of training and the end |
| Seeds | Pilot 40000–40009; "full" 41000–41029; "price only" 42000–42029 |

**Commands**

```
python exp5.py --stage pilot --agent insider --setting h64_lr1e-4   # one per agent and setting
python exp5.py --stage pilot_merge
python exp5.py --stage main --levels full                           # and --levels price, in parallel
python exp5.py --stage merge
python vis5.py
```

## Results (2026-11-29)

### Pilot: one DQN learner, the other fixed at grid Kyle (10 seeds, inputs and δ as in the "full" cell)

Settings were tried in a fixed order; the first whose insider pilot passed was frozen. The stop rule above is about the insider (experiment 1's benchmark). The market maker's pilot is reported alongside.

| Setting | Insider alone: slope vs. grid Kyle | within 10% | Market maker alone: λ vs. grid Kyle | within 10% | Policy still moving at the end (insider / MM) |
|---|---|---|---|---|---|
| lr 1e-3 | +8.9% [0.0%, +17.7%], range −9% to +39% | 5/10 | +11.2% [−7.6%, +30.0%], range −36% to +66% | 3/10 | 83% / 90% of states |
| lr 3e-4 | −8.5% [−11.3%, −5.8%], range −14% to 0% | 5/10 | +4.9% [−12.9%, +22.7%], range −46% to +51% | 3/10 | 75% / 100% |
| **lr 1e-4 (chosen)** | **−3.2% [−6.7%, +0.3%]**, range −10% to +6% | **9/10** | +2.1% [−6.5%, +10.7%], range −19% to +27% | 6/10 | 82% / 86% |

- The third setting (lr 1e-4) was added after lr 1e-3 failed and before lr 3e-4 ran.
- **The insider passes the stop rule** at lr 1e-4, but not experiment 1's stricter bias-first rule (its 95% CI reaches −6.7%, beyond ±5%).
- **The DQN market maker is much less accurate than the tabular one alone** (experiment 2 passed its 10% rule). Only 6 of 10 seeds are within 10%, and the spread is wide in both directions.
- **The policies do not settle.** In most visited states the greedy action at the end differs from the one at 90% of training. The likely reason: with δ = 0.95 the target puts 95% of the weight on the network's own estimate of the next state's value, and that estimate varies with the history inputs (last λ, last price) by noise. Errors in it count 19 times as much as the one-round reward (0.95 / 0.05), while the true gaps between neighbouring actions are small. This is a hypothesis; it was not tested separately.

### Both sides learn with DQN (30 seeds per cell, setting lr 1e-4)

Tabular columns are experiment 3's block 1 (fresh seeds), synchronous cells at their modal policy.

| Measure | Full: DQN | Full: tabular A / M / S | Price only: DQN | Price only: tabular A / M / S |
|---|---|---|---|---|
| λ vs. grid Kyle | **−30.4%** [−35.7%, −25.2%] | −9.4% / −8.4% / −24.6% | **−2.0%** [−8.4%, +4.4%] | −8.8% / −4.5% / −0.8% |
| λ range across seeds | −51% to +1% | | −36% to +30% | |
| Market maker's gap to its own best λ | **−23.6%** [−28.5%, −18.8%] | −6.2% / −7.2% / −20.8% | +2.2% [−4.5%, +8.9%] | −3.9% / −0.3% / −0.8% |
| Insider slope vs. grid Kyle | +44.9% | +6.4% / +2.3% / +34.7% | −1.5% | +1.5% / −10.0% / 0.0% |
| Insider's gap to its own best order | −0.8% (range −20% to +16%) | −2.8% / −3.0% / −2.1% | −3.5% (range −38% to +31%) | −7.1% / −10.0% / 0.0% |
| Insider rent | **+45.2%** [+34.4%, +55.9%] | +9.5% / +7.8% / +32.6% | −0.4% [−7.0%, +6.2%] | +6.7% / +1.7% / +0.8% |
| Price informativeness (linear) | 0.650 | 0.520 / 0.503 / 0.640 | 0.472 | 0.491 / 0.441 / 0.497 |
| ε insider / market maker (visited states) | 0.030 / 0.049 (approximate) | A 0.007 / 0.006; M 0.010 / 0.000; S 0.0001 / 0.0000 | 0.039 / 0.024 (approximate) | A 0.020 / 0.006; M 0.014 / 0.000; S 0.0000 / 0.0001 |
| Policy still moving at the end (insider / MM) | 89% / 90% of visited states | | 78% / 97% | |
| Bucket tables agree with the networks' actual actions (insider / MM) | 86% / 84% | | 89% / 87% | |

### What it shows

1. **The λ channel survives the change of algorithm, and is larger with DQN.**
   - At "full", the DQN market maker sets λ 30% below grid Kyle and 24% below its own one-round best λ.
   - The insider trades 45% more than at Kyle and earns 45% more.
   - This holds in almost every seed: λ is below −5% in 29 of 30 seeds.
   - At "price only" the same DQN agents average close to Kyle (λ −2%, rent −0.4%).
   - This is the same pattern as tabular rule S (−24.6% → −0.8%), so it is not a property of tabular Q-learning.
   - Unlike under tabular S, the low λ is not an equilibrium here: the DQN market maker could gain by switching (point 3).
2. **DQN does not show the stale-value artifact on average.** Tabular rule A underprices at both levels (about −9%); DQN at "price only" does not. A plausible reason is that experience replay and the shared network keep re-using past rounds, so values do not go stale. That reason was not tested separately. On average, DQN at "price only" looks like a synchronous learner, not an asynchronous one.
3. **DQN is not at an equilibrium, and it is noisy.**
   - Approximate ε is 0.024 to 0.049 per round for both agents, above tabular rule A and far above rule S (≤ 0.0001). Each agent could gain by switching.
   - The policies were still changing at the end.
   - Individual seeds are spread widely, especially at "price only" (λ from −36% to +30%). This matches the market maker's weak pilot.
   - So "close to Kyle at price only" holds for the average, not for each run.
4. **Relation to Deng, Schiffer & Bichler.** They find DQN generally closer to the competitive outcome than tabular Q-learning. Here that holds only at "price only", and only on average. With the λ channel available ("full"), DQN departs from Kyle more than any tabular rule.

### Limitations

- One network size and one training length (2 million rounds). The learning rate was picked in a 3-setting pilot; the market maker's pilot did not reach the 10% rule (6 of 10 seeds).
- NashConv is approximate. It is computed on bucket tables that match the networks' actual actions in 84% to 89% of rounds. The model checks (expected vs. simulated payoffs) agree within 0.003.
- The policies had not settled, so results are a snapshot at the end of training, averaged over 30 seeds.
- PPO (the optional extension) was not run.
