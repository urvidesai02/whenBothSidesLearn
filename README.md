# When Both Sides Learn

**Learning market makers vs. learning informed traders in a repeated Kyle market.**
CS598 final project, Rutgers University–New Brunswick, December 2026.

Kyle (1985) shows how an insider's private information enters prices when the insider and the market maker are fully rational. This project asks what happens when both sides learn instead. An insider and a market maker learn by Q-learning (and DQN) in a repeated, discretised Kyle market. Every outcome is checked against exact grid benchmarks and exact equilibrium tests (NashConv by value iteration, continuation tests, impulse responses).

The final report is in [`paper/`](paper/When_Both_Sides_Learn_Final_Report.pdf).

## Main findings

- **λ settles below Kyle, for three separate reasons:**
  - stale values under bandit (asynchronous) feedback;
  - a feedback loop through the insider's memory of last round's λ (−24.6% under full feedback);
  - a small insider bias.

  With none of the three, learning recovers grid Kyle exactly (NashConv 0.0000).
- **The feedback loop is a Nash equilibrium of the learned strategies but not subgame perfect.** It rests on a non-credible threat.
- **The market maker's objective decides the sign of the error.** With two profit-seeking market makers the loop vanishes, and stale values push λ *above* competition (+36% to +78%).
- **Two insiders only look like they collude.** Their restraint appears only under bandit feedback and fails every certification test.
- **The feedback loop survives deep RL.** With DQN, λ is 30.4% below Kyle.

## Repository layout

| Path | Contents |
| --- | --- |
| `common.py` | Shared Kyle-market simulator, grids and Q-learning kernels (Numba) |
| `exp0.py` … `exp5.py`, `expB.py` | One script per experiment (see table below) |
| `vis0.py` … `vis5.py`, `visB.py` | Plots each experiment's results to `experiment*.png` |
| `experiment*_results.json` | Saved results for every cell and seed, as used in the report |
| `docs/Experiment*.md` | Full design, pass/stop rules and results for each experiment |
| `paper/` | Final report (`.docx`, `.pdf`), its source text (`report.md`), figure script (`figs.py`) and build script (`build.js`) |

| Script | Experiment |
| --- | --- |
| `exp0.py` | Exact grid benchmarks, equilibrium uniqueness, noise floor |
| `exp1.py` | Insider learns alone (market maker fixed at Kyle); calibration |
| `exp2.py` | Market maker learns alone (insider fixed at Kyle); calibration |
| `exp3.py` | Both learn: update rule × memory × learning speed; continuation tests |
| `expB.py` | Version B: two competing profit-seeking market makers |
| `exp4.py` | Two insiders; collusion index Δ_X and certification |
| `exp5.py` | DQN on both sides (PyTorch) |

## Running

```bash
pip install -r requirements.txt
python exp0.py          # benchmarks; every later experiment reads experiment0_results.json
python exp1.py          # then exp2.py, exp3.py, expB.py, exp4.py
python exp5.py --stage pilot --agent insider   # DQN stages: pilot, pilot_merge, main, merge
python vis3.py          # plot any experiment
```

Each script reads and writes its files in its own folder, and results merge, so long experiments can run in pieces (for example `python exp3.py --cells NAME`). Run `python exp3.py --list` (or the same for `exp4.py` and `expB.py`) to see the cells, learning rates and run lengths. Every run uses fixed seeds, so results reproduce exactly. Full runs are long: some tabular cells need about 170 million rounds per seed.

Tested with Python 3.13, NumPy, SciPy, Numba, Matplotlib and PyTorch (CPU); `requirements.txt` lists the versions.

## References

The main references are:
- Kyle (1985), *Econometrica*;
- Calvano et al. (2020), *AER*;
- Dou, Goldstein & Ji (2025), NBER WP 34054;
- Asker, Fershtman & Pakes (2022).

The full list is in the report.
