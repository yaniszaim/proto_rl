# ProtoRL: regime-aware prototype policies

Interpretable reinforcement learning under hidden regimes. The goal is an agent that:
1. infers the hidden regime from data;
2. acts through an exact combination of real reference cases;
3. performs close to the Bayes-optimal agent.

The project extends ProtoHedge (ICAIF 2025) from a single library of reference cases to one library per regime, combined by the stakes-and-information weighting rule (SIW).

- **Project overview** (for supervisors): `proposal/regime_prototype_proposal_v3.pdf`
- **Experiment plan** (every experiment justified against the goal): `proposal/experiment_plan.pdf`
- **Decision log** (frozen choices): `docs/decision_log.md`

## Repository layout

```text
src/protorl/
  envs/        benchmark environments with hidden regimes (switching linear-quadratic cells)
  filters/     the regime tracker: exact HMM filter producing the belief b_t
  references/  answer keys: regime-known oracle (Riccati + constrained DP), Bayes-optimal belief DP, one-step E0
  actors/      prototype libraries (exact attribution) and combination rules (AVG, STK, QMDP, MAP, TS, SIW)
  eval/        scenario tapes (shared randomness), rollouts, metrics
  utils/       manifests and I/O
configs/       cell definitions (i1_cells.yaml) and the frozen version written by I1
scripts/       one script per experiment (run_i1_benchmark.py, reproduce_table1.py, ...)
tests/         mathematical and protocol tests (filter = brute-force Bayes, reconstruction, rule reductions, ...)
results/       small summaries per experiment (bulky arrays are git-ignored)
docs/          decision log, reference papers (docs/papers/)
proposal/      proposals, plans, brainstorm, and the exploratory checks that preceded the package
```

## Running

Use a Python with numpy, scipy, pandas, pyyaml, scikit-learn and pytest; torch is needed from experiment I4 on. For example, the base Anaconda environment, or `pip install -e ".[dev,rl]"`.

```sh
python -m pytest                          # all tests (about 20 s)
python scripts/reproduce_table1.py        # I0 acceptance check (a few minutes)
python scripts/run_i1_benchmark.py        # I1 answer key for every cell (about 30 min on 8 cores)
```

## Data policy

`deephedging moveable prototypes copy/` (the earlier ProtoHedge code, about 15 GB) is git-ignored. Its `Data/` folder contains licensed WRDS (OptionMetrics, CRSP) files that must never be committed or shared. Results that depend on it store only summaries.
