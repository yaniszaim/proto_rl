# ProtoRL: regime-aware prototype policies

Interpretable reinforcement learning under hidden regimes. The goal is an agent that:
1. infers the hidden regime from data;
2. acts through an exact combination of real reference cases;
3. performs close to the Bayes-optimal agent.

The project extends ProtoHedge (ICAIF 2025) from a single library of reference cases to one library per regime, combined by the stakes-and-information weighting rule (SIW).

- **Project overview** (for supervisors): `proposal/regime_prototype_proposal_v3.pdf`
- **Experiment plan** (every experiment justified against the goal): `proposal/experiment_plan.pdf`
- **Decision log** (frozen choices): `docs/decision_log.md`
- **Theory draft** (propositions P1–P6 with proofs): `docs/theory/propositions.pdf`
- **Gate A brief** (two-page summary of the foundation stage): `docs/gate_a/gate_a_brief.pdf`

## Repository layout

```text
src/protorl/
  envs/        benchmark environments with hidden regimes (switching linear-quadratic cells)
  filters/     the regime tracker: exact HMM filter producing the belief b_t
  references/  answer keys: regime-known oracle (Riccati + constrained DP), Bayes-optimal belief DP, one-step E0
  actors/      prototype libraries (exact attribution), combination rules (AVG, STK, QMDP, MAP, TS, SIW),
               the belief-space library (G-BEL) and the trainable PyTorch actors (torch_prototypes.py)
  agents/      TD3 with a pluggable actor (td3.py, regime known) and with the regime hidden and a rule
               inside the learner (td3_belief.py); PyTorch, imported only where needed
  eval/        scenario tapes (shared randomness), rollouts, metrics
  utils/       manifests and I/O
configs/       cell definitions (i1_cells.yaml) and the frozen version written by I1
scripts/       one script per experiment (run_i1_benchmark.py, reproduce_table1.py, ...)
tests/         mathematical and protocol tests (filter = brute-force Bayes, reconstruction, rule reductions, ...)
results/       small summaries per experiment (bulky arrays are git-ignored)
docs/          decision log, theory draft (docs/theory/propositions.pdf), reference papers (docs/papers/)
proposal/      proposals, plans, brainstorm, and the exploratory checks that preceded the package
```

## Running

Use a Python with numpy, scipy, pandas, pyyaml, scikit-learn and pytest; torch is needed from experiment I4 on. For example, the base Anaconda environment, or `pip install -e ".[dev,rl]"`.

```sh
python -m pytest                          # all tests (about 20 s)
python scripts/reproduce_table1.py        # I0 acceptance check (a few minutes)
python scripts/run_i1_benchmark.py        # I1 answer key for every cell (about 20 min on 8 cores)
python scripts/run_i2_diagnosis.py        # I2 diagnosis with ideal libraries, grades the predictions (about 45 min)
python scripts/check_i3_propositions.py   # I3 numerical checks of the propositions; writes docs/theory/numbers.tex
python scripts/run_i4_learning_check.py   # I4 TD3 learning check with the regime known (about 1.5 h)
latexmk -pdf -cd -outdir=../build docs/theory/propositions.tex   # theory draft (then copy to docs/theory/)
```

Each script writes `results/<experiment>/SUMMARY.md` (human-readable), CSV tables and a `manifest.json` (code version, settings, seeds). Per-episode arrays go to `results/<experiment>/episodes/` and are git-ignored. `run_i2_diagnosis.py --analyze-only` re-grades saved episodes without recomputing them.

## Data policy

`deephedging moveable prototypes copy/` (the earlier ProtoHedge code, about 15 GB) is git-ignored. Its `Data/` folder contains licensed WRDS (OptionMetrics, CRSP) files that must never be committed or shared. Results that depend on it store only summaries.
