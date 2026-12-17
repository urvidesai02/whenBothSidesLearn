# When Both Sides Learn: Learning Market Makers vs. Learning Informed Traders in a Repeated Kyle Market

## Abstract

Kyle's (1985) model explains how an insider's private information reaches prices, assuming both the insider and the market maker are fully rational. In practice, both sides increasingly trade through learning algorithms. I simulate a repeated, discretised Kyle market in which both learn by Q-learning, and I check every outcome against exact benchmarks and exact equilibrium tests on the same grid. The market maker's price impact λ settles below Kyle for three separate reasons: stale values under bandit feedback, a feedback loop through the insider's memory of last round's λ, and a small insider bias. With none of the three, learning recovers Kyle exactly. The market maker's objective decides the sign of the error, two insiders only look like they collude, and the feedback loop survives deep RL. None of my three original hypotheses held up; the main contribution is a way to separate genuine equilibria from artifacts of learning.

## 1. Project definition

Kyle's model takes for granted that both sides already know the equilibrium. I ask what happens when the informed trader and the market maker have to learn it by trial and error. Do they reach the Kyle outcome? Who captures the information rents, and how much information reaches prices? With two informed traders, do they learn to collude?

Each round is a one-period Kyle game. A new asset value v and noise-trader flow u ~ N(0, σᵤ²) are drawn. The insider sees v and submits an order x. The market maker sees only the total flow y = x + u and sets the price p = λy, where λ, the price impact, is how far the price moves per unit of flow. The insider earns x(v − p). In version A, one market maker minimises (p − v)², whose best response is the competitive rule p = E\[v | y\]; in version B, two market makers post λ₁ and λ₂, and the lower λ wins the flow and earns y(p − v). The unique linear equilibrium has x = βv with β = σᵤ/σᵥ and λ = σᵥ/(2σᵤ): half of v's variance reaches the price, and the insider's expected profit σᵥσᵤ/2 equals the noise traders' expected loss.

The game is strategic in four ways. Information is incomplete: v is the insider's private type, so the stage game is a Bayesian game and Kyle's solution is a perfect Bayesian equilibrium (PBE). The insider hides in the noise, since every unit it trades moves the price against it, while the market maker screens by choosing how strongly price reacts to flow. Play is repeated, so agents that remember last round can reward and punish, which makes tacit collusion possible (the folk theorem); two insiders see only the price, so any collusion between them faces imperfect monitoring, as in Green & Porter (1984). Finally, the agents do not know the game, so whether they learn from the action they played (bandit feedback) or from every action (full feedback) becomes a strategic factor in its own right. Table 1 links the project to the course.

Table: How the project relates to the course topics.
| Course topic | Where it appears in the project |
| --- | --- |
| Game theory | Bayesian stage game; Nash vs. PBE; repeated-game collusion and the folk theorem |
| Learning in games | Q-learning agents; bandit vs. full feedback |
| Auctions and mechanism design | Competing market makers auction for the order flow (lowest λ wins); the market maker's objective is a design choice |
| Information elicitation and prediction markets | Squared error is the quadratic (Brier) scoring rule; a market maker that pays to make flow more informative acts like a subsidised market-scoring-rule maker |
| Cryptocurrency | Automated market makers set price impact by formula and lose to informed traders; here the market maker learns instead |

## 2. Novelty, importance and related work

Market rules, surveillance and antitrust law assume that collusion needs agreement or communication, yet learning algorithms reach supra-competitive outcomes with neither. Liquidity and efficiency guarantees are derived at the equilibrium of rational agents; if learners settle elsewhere, prices carry a different amount of information and rents shift between insiders, market makers and noise traders, who are usually retail investors. Electronic dealers already quote by algorithm, and crypto market makers set price impact by formula, so how such a market maker learns, and what it is rewarded for, directly decides who pays whom. What excites me is that λ is not just a textbook parameter: trading desks estimate it every day. Table 2 summarises the closest prior work.

Table: Prior work on learning agents in markets.
| Study | Who learns | Finding |
| --- | --- | --- |
| Kyle (1985) | Nobody (rational) | Closed-form benchmark for λ, β, rents and informativeness |
| Calvano et al. (2020, 2023); Abada & Lambin (2023) | Sellers | Q-learners sustain supra-competitive prices; some of this "collusion" is spurious and vanishes with more exploration |
| Asker, Fershtman & Pakes (2022, 2024) | Sellers | Bandit-feedback learners reach high prices; full-feedback learners compete |
| Banchio & Mantegazza (2023) | Bidders | Memoryless learners coordinate through correlated estimation errors |
| Colliard, Foucault & Lovo (2022) | Dealers | Learning dealers handle adverse selection but charge a markup |
| Dou, Goldstein & Ji (2025) | Informed traders | Learning speculators collude and reduce price efficiency against a fixed market maker |
| Friedrich & Teichmann (2020) | Both, one shot | Deep networks reach Kyle in the single-period game |
| Deng, Schiffer & Bichler (2025) | Sellers | Deep RL ends closer to competitive than tabular Q-learning |

This project differs in four ways. Both sides learn, in a repeated market, so insider "collusion" is tested against a market maker that can react. Every outcome is tested directly for being an equilibrium or an artifact, using exact benchmarks, exact best responses and re-exploration. The update rule and the market maker's objective are experimental factors rather than fixed choices, and they turned out to decide the results. And the experiments uncover three mechanisms: a feedback loop in which the market maker keeps λ low to make flow more informative, a sign flip that depends on its objective, and two-insider "collusion" that is a side effect of learning.

## 3. Data: how it was generated

There is no external dataset; all data comes from simulating the market, as is standard in this literature, because the question is how agents behave in a known game. Every number comes from Python code I wrote (NumPy for tabular learning, PyTorch for DQN), with fixed seeds so that any run can be reproduced. Each round draws v from 10 equally likely values (the midpoints of 10% slices of N(0, 1), as in Dou et al., giving σᵥ ≈ 0.938) and u ~ N(0, 1), lets each agent act ε-greedily on its state, computes the price and payoffs, and updates both agents.

The market maker picks λ from 30 values between half and double Kyle (0.23 to 0.94), and the insider picks one of 15 orders between 0.35× and 2.15× the Kyle order for each v; with two insiders the menus have 60 and 31 points. Because learners cannot hit Kyle's continuous values, experiment 0 computes exact benchmarks on the same grid: λ = 0.469, β = 1.066, insider profit 0.469 and informativeness 0.5; with two insiders the competitive λ is 0.442 and the cartel λ 0.469. An exhaustive search confirmed that each benchmark is the unique equilibrium of its grid.

Every cell uses 30 seeds, more than 2,000 tabular runs in all. A tabular run lasts about 5 to 170 million rounds and a DQN run 2 million. After learning, play is frozen and evaluated over 100,000 rounds; experiment 0 put the pure-luck noise in that window at ±0.005 in insider profit, well below the 0.03 gap between competitive and cartel profit. Exact expected payoffs matched the simulated averages within ±0.001 in every tabular cell.

## 4. Models, techniques and algorithms

The main learner is tabular Q-learning (Watkins & Dayan, 1992), set up as in Calvano et al. (2020). Each agent keeps a table of action values and, after each round, updates

Q(s, a) ← Q(s, a) + α \[ r + δ maxₐ′ Q(s′, a′) − Q(s, a) \]

It explores with probability εₜ = exp(−βt), where β = α / (3 × number of cells) gives each cell about 3/α exploratory visits. The usual α = 0.15 failed a pilot in this noisy market, so experiments 1 and 2 calibrated α with a "bias-first" rule (95% CI of the bias within ±5%, at least 90% of seeds within 10%).

The most important choice turned out to be how agents update (Table 3). Under bandit feedback an agent updates only the action it played; under full feedback it updates every action with the reward it would have earned, which is possible here because each alternative's payoff can be computed from the order flow. Asker et al. (2022) show this decides whether pricing algorithms compete, and it was the most important factor here too. Agents have one of three memory levels: none (δ = 0), "price only" (last price bucket) or "full" (last price and last λ bucket), with δ = 0.95 whenever there is memory; only agents with memory can reward or punish.

Table: Update rules, with calibrated learning rates α.
| Rule | Insider | Market maker |
| --- | --- | --- |
| A | bandit (α = 0.003) | bandit (α = 0.03) |
| S | full (α = 0.001) | full (α = 0.001) |
| M | bandit | full |
| I | full | bandit |

For experiment 5 I replaced the tables with a deep Q-network (Mnih et al., 2015): two hidden layers of 64 units, Adam, a 100,000-round replay buffer and a soft target network, trained for 2 million rounds. A three-setting pilot picked the learning rate 10⁻⁴.

An agent that stops changing has not necessarily found anything good, so convergence alone counts for nothing here. Every outcome is checked in five ways: (1) against the exact grid benchmark; (2) by its gap to the agent's own best action, which separates a mistake from a rational response; (3) by NashConv ε (Lanctot et al., 2017), each agent's exact per-round gain from best-responding, over visited states (Nash) and all states (subgame perfection); (4) by a continuation test, in which one agent re-explores while the other is frozen; and (5) for collusion, by the index Δ_X = (X_comp − X)/(X_comp − X_cartel), measured against the λ actually played, plus an impulse response. I call an outcome collusive only if Δ_X beats its single-learner floor, ε is below 10% of the collusive gain, and it survives the continuation test. Full-feedback agents flip between near-equal neighbours, so for them I report the modal policy.

## 5. Experimental design

The experiments are built so that each departure from Kyle can be traced to one cause (Figure 1). Each side first learns alone, which calibrates it and measures its bias; then both learn; then one thing changes at a time.

*Diagram: experiment plan*

The proposal stated three hypotheses. H1: a market maker that learns more slowly than the insider lets it earn excess rents. H2: β and λ cycle instead of converging. H3: an adaptive market maker weakens the insider collusion Dou et al. find against a fixed one. Experiment 3 raised four further questions (Q1–Q4 in Table 5), which I treated as exploratory until I had confirmed them on fresh seeds.

## 6. Results

### 6.1 Each side alone recovers Kyle

A lone insider facing a market maker fixed at Kyle trades 3.4% too little under bandit feedback (95% CI −3.9% to −2.9%), with all 30 seeds within 10%, and its slope doubles exactly when noise doubles (ratio 2.000); full feedback removes the bias. A lone market maker is right on average (λ −2.4%) but scattered, landing on the exact menu point in only 23% of seeds; with full feedback 90% do. Calibration mattered more than I expected: my first rule picked α = 0.03 for the insider, which then failed on fresh seeds (73% within 10%).

### 6.2 Both learn: λ settles below Kyle, for three reasons

*Chart: lambda*

With both sides learning, λ is below Kyle in every tabular cell and the insider earns more than at Kyle (Figure 2, Table 4). Three different causes are at work.

Table: Market maker's gap to its own best λ, insider rent and market maker's ε (experiment 3, confirmatory block).
| Rule | MM's gap to its own best λ (none / price only / full) | Insider rent vs. Kyle (none / price only / full) | MM's ε, full memory |
| --- | --- | --- | --- |
| A (both bandit) | −6.6% / −3.9% / −6.2% | +7.4% / +6.7% / +9.5% | 0.0055 |
| M (MM full feedback) | −0.2% / −0.3% / −7.2% | +0.2% / +1.7% / +7.8% | 0.0002 |
| S (both full feedback) | 0.0% / −0.8% / −20.7% | 0.0% / +0.8% / +32.6% | 0.0000 |
| I (MM bandit, insider full) | −20.8% / −11.3% / −13.4% | +34.0% / +18.4% / +21.8% | 0.018 |

The first cause is stale values. Under rules A and I, the bandit-feedback market maker sits 4–21% below its own best λ. It learned the value of higher λs against an earlier, still-exploring insider and then stopped playing them, so those values were never revised. When it re-explores against a frozen insider, the gap closes (A, full: −6.2% → −0.1%) and the extra rent disappears (+9.5% → +1.1%). Exploring more slowly made this worse, so it is not the under-exploration artifact of Abada & Lambin (2023).

The second cause is a feedback loop through the insider's memory of last round's λ. Without stale values (rules M and S), λ is still −8.4% and −24.6% below Kyle at full memory, but only −4.5% and −0.8% once λ is removed from the insider's state. Re-exploring does not move it, so here the low λ is a genuine best response. The third cause is the insider's own under-trading, which accounts for the remaining −4.5% under M with "price only". With none of the three (rule S, no memory), learning lands exactly on grid Kyle, with NashConv 0.0000.

### 6.3 How the feedback loop works

In 27 of 30 seeds under rule S with full memory, the market maker plays the same low λ (0.356, 25% below Kyle) in every state, and the insider trades 1.32× the Kyle order after it but only about 1.05× after any higher λ. The market maker is rewarded for accuracy, not profit, and an aggressive insider makes flow more informative. Raising λ to its one-round best would cut this round's error by about 0.03 but raise next round's by about 0.12. So the market maker accepts losses (−0.26 per round, against +0.016 at Kyle) for informativeness of 0.64 instead of 0.50, just as a subsidised market-scoring-rule maker pays to elicit information.

This is a Nash equilibrium of the learned strategies (ε of 0.0001 and 0.0000 on visited states) but not a subgame-perfect one. After a higher λ the market maker returns to the low λ anyway, so the insider's cautious reaction is not a best response, costing it 0.0058 per round in the worst state. Learning never removes it because those states are never visited: it is the classic non-credible threat that PBE rules out.

### 6.4 The market maker's objective flips the sign (version B)

*Chart: flip*

With two profit-seeking market makers, the feedback loop vanishes: "full" and "price only" give the same λ (S: +10.2% for both). Stale values return with the opposite sign (Figure 3). Bandit-feedback market makers price 36–78% above competition and could each gain 0.12–0.26 per round by undercutting, which one of them discovers as soon as it re-explores alone. The cost lands on price discovery: the insider trades 33–48% less and informativeness falls to 0.21–0.31. Full-feedback market makers with memory settle one step above competition (+10%, Δ_MM 0.13) and even show a punishment pattern, dropping to the undercut price for about five rounds after a deviation. Undercutting still pays, though (ε 0.005–0.015, above the 0.005 threshold), so I cannot certify this as collusion. Without memory, as theory predicts, they compete.

### 6.5 Two insiders only look like they collude

*Chart: insiders*

Full-feedback insiders are exactly competitive (Δ_X 0.000–0.003, ε ≤ 0.0003), whether the market maker learns or not (Figure 4). Bandit-feedback insiders restrain strongly, but the restraint fails every test. Each could gain 0.011–0.14 per round by deviating, against the 0.0007 allowed; a deviation triggers no punishment (the partner actually trades 25% *less*); and when insider 1 re-explores alone, Δ_X collapses from 1.22 to 0.31. A single bandit-feedback insider under-trades by only 5–9%, so the restraint is a side effect of learning next to another learner, not a cartel.

### 6.6 Deep RL and learning speed

DQN makes the feedback loop stronger: with full memory λ is 30.4% below Kyle (95% CI −35.7% to −25.2%) and the insider earns 45.2% more than at Kyle, while with "price only" λ is close to Kyle on average (−2.0%). DQN is not at an equilibrium, however (approximate ε 0.02–0.05, policies still changing). On learning speed, a slower market maker did not raise the insider's rent once precision was held fixed (block 2b), and under rule A it lowered it. On cycles, 473 of 480 runs converged.

## 7. Hypotheses and evaluation

Table 5 summarises the verdicts. None of the original hypotheses survived, but each failure showed something about how the agents learn.

Table: Hypotheses and questions: verdicts and key evidence.
| Claim | Verdict | Key evidence |
| --- | --- | --- |
| H1: a slower market maker gives the insider excess rents | Not supported | Rents rose when the insider was slower; with precision fixed, a slower market maker lowers rents under rule A |
| H2: β and λ cycle | Not supported | 473 of 480 runs converged |
| H3: an adaptive market maker weakens insider collusion | Not supported | No certified collusion even against a fixed market maker |
| Q1: stale values lower λ | Confirmed | Gap closes on re-exploration; absent under full feedback |
| Q2: a feedback loop keeps λ low | Confirmed | S: −24.6% vs. −0.8%; DQN: −30.4% vs. −2.0% |
| Q3: is the loop credible, and does it survive profit-seeking market makers? | Nash, not subgame perfect; does not survive | Worst-state gain 0.0058; vanishes in version B |
| Q4: do two insiders restrain more than one? | No | Full-feedback insiders: Δ_X 0.000–0.003 |

The evaluation itself has several layers. The code was checked by matching exact and simulated payoffs and by confirming that NashConv is 0 at known equilibria. The learners were validated in experiments 1 and 2 before any two-sided run. Every effect had to exceed both the noise floor and the single-learner bias. Explanations formed after seeing the data were re-tested on fresh seeds.

## 8. Advantages and limitations

The main strength is exactness: because the menus are finite, benchmarks, best responses and NashConv are computed rather than estimated, so a 5% departure from Kyle can be traced to a cause. Changing one factor at a time is what separated three causes that look identical in the raw outcome, and the resulting battery of tests can be reused in any algorithmic-collusion study; here it reclassified both apparent insider collusion and apparent market-maker collusion as side effects of learning.

The limitations are real. The λ menu is coarse (each step is about 5% of Kyle), so the −24.6% outcome is exactly five steps and magnitudes are partly set by the grid. With 30 seeds and runs of at least 10 million rounds, against about 1,000 sessions and up to a billion rounds in Calvano et al. and Dou et al., small effects such as Δ_MM 0.13 remain uncertain. Agents remember only one round, so collusion that needs longer memory could be missed, and the market maker can only choose a linear price rule. Full feedback assumes counterfactual payoffs are known, which is natural for a market maker but requires the insider to know λ, so rule S is a best case rather than a description of real traders. The DQN results are preliminary: one architecture, policies that had not settled, and an approximate NashConv. Finally, the comparison with Dou et al. is not a replication, since the exploration schedule and noise differ. Natural improvements are finer menus, more seeds for the decisive cells, longer memory, and more stable deep RL (double DQN, PPO).

## 9. Changes since the proposal

The project changed considerably, mostly because early results pointed somewhere I had not planned to look (Table 6).

Table: Changes since the proposal, and why.
| Proposal | Final project | Why |
| --- | --- | --- |
| Main factor: learning-rate ratio | Update rule (A, S, M, I); ratio kept as blocks 2 and 2b | Stale values drove the results, and a slower learner was also more precise |
| Calvano et al.'s α = 0.15 | α calibrated per agent and rule | α = 0.15 failed the pilot |
| History: yes / no | Three memory levels | Needed to isolate the feedback loop |
| Collusion screen on informativeness | Δ_X against the λ played, plus certification | λ moves when the market maker learns |
| Freeze-and-deviate check | Exact NashConv, continuation tests, impulse responses | Credibility had to be measured |
| Version B as an optional extension | Fully run | The loop depended on the market maker's objective |
| Experiment 4: 2 configurations | 16 cells with controls | An artifact had to be separated from collusion |
| Experiment 5: DQN and PPO | DQN only | Compute ran out |

The main bottleneck was compute. Everything ran on a 2-core CPU with no GPU, and a slow-insider cell needs about 173 million rounds per run, which set the 30-seed standard, limited DQN to 2 million rounds and ruled out PPO. Full-feedback learners never meet Calvano's strict convergence rule, which required a looser rule and modal-policy reporting, and DQN training was unstable, with two of three learning rates failing the pilot.

## 10. Conclusion and future work

When both sides of a Kyle market learn, the Kyle outcome survives only when agents learn from every action and do not remember last round's λ. Stale values from bandit feedback push λ down for a squared-error market maker, up for competing profit-seekers, and make two insiders look like a cartel, yet none of these outcomes is an equilibrium. The feedback loop is a genuine Nash equilibrium, but it rests on an untested threat and exists only because the market maker is rewarded for accuracy rather than profit. For market design, the lesson is that the reward given to an algorithmic market maker and the feedback its learner receives decide outcomes, and that collusive-looking results should not be called collusion until they pass equilibrium and re-exploration tests. Next, I would like to derive the feedback-loop equilibrium analytically, replicate Dou et al.'s settings with these tests, and study learned pricing curves for crypto automated market makers.

## References

- Abada, I., & Lambin, X. (2023). Artificial intelligence: Can seemingly collusive outcomes be avoided? *Management Science*, 69(9), 5042–5065.
- Asker, J., Fershtman, C., & Pakes, A. (2022). Artificial intelligence, algorithm design, and pricing. *AEA Papers and Proceedings*, 112, 452–456.
- Asker, J., Fershtman, C., & Pakes, A. (2024). The impact of artificial intelligence design on pricing. *Journal of Economics & Management Strategy*, 33(2), 276–304.
- Banchio, M., & Mantegazza, G. (2023). Artificial intelligence and spontaneous collusion. [arXiv:2202.05946](https://arxiv.org/abs/2202.05946).
- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2020). Artificial intelligence, algorithmic pricing, and collusion. *American Economic Review*, 110(10), 3267–3297.
- Calvano, E., Calzolari, G., Denicolò, V., & Pastorello, S. (2023). Algorithmic collusion: Genuine or spurious? *International Journal of Industrial Organization*, 90, 102973.
- Colliard, J.-E., Foucault, T., & Lovo, S. (2022). Algorithmic pricing and liquidity in securities markets. [CEPR Discussion Paper No. 17606](https://cepr.org/publications/DP17606).
- Deng, S., Schiffer, M., & Bichler, M. (2025). Exploring competitive and collusive behaviors in algorithmic pricing with deep reinforcement learning. [arXiv:2503.11270](https://arxiv.org/abs/2503.11270).
- Dou, W. W., Goldstein, I., & Ji, Y. (2025). AI-powered trading, algorithmic collusion, and price efficiency. [NBER Working Paper No. 34054](https://econpapers.repec.org/paper/nbrnberwo/34054.htm).
- Friedrich, P., & Teichmann, J. (2020). Deep investing in Kyle's single period model. [arXiv:2006.13889](https://arxiv.org/abs/2006.13889).
- Green, E. J., & Porter, R. H. (1984). Noncooperative collusion under imperfect price information. *Econometrica*, 52(1), 87–100.
- Kyle, A. S. (1985). Continuous auctions and insider trading. *Econometrica*, 53(6), 1315–1335.
- Lanctot, M., et al. (2017). A unified game-theoretic approach to multiagent reinforcement learning. *Advances in Neural Information Processing Systems*, 30. [arXiv:1711.00832](https://arxiv.org/abs/1711.00832).
- Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. *Nature*, 518, 529–533.
- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.
- Watkins, C. J. C. H., & Dayan, P. (1992). Q-learning. *Machine Learning*, 8, 279–292.
