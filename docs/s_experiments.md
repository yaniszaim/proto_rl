# The S experiments: the complete plan

Updated 2026-11-24. The binding protocols are the decision-log entries of 2026-11-23 and 2026-11-24
(`docs/decision_log.md`), written before any S run. How to run it all: `cluster/README.md` (one upload, one command,
one download). The paper split (A: method, B: applied newsvendor, C: finance) is decided after the results.

## What each step is, what it fixes, and what decides it

| Step | Fixes | Paper | What runs | Pre-registered checks |
|---|---|---|---|---|
| S1 robots without privileged information | L6, L7, L1 | A | label-free libraries with a filter learned during training; EM scoring filter; stakes estimated from rewards; HalfCheetah and Ant; development seeds 0–2 choose the filter's warm-up by a fixed rule, then seeds 110–119 | S1-1 SIW beats the best learner; S1-2 SIW beats MAP and averaging (hard worlds) |
| S2 stronger baselines | L8 | A | six learner families (TD3 and SAC belief learners, recurrent TD3, VariBAD-style) × five configurations each, tuned on seeds 0–2 by a fixed rule, then seeds 110–119; Ant gets meta-RL learners; VariBAD with the authors' settings and budget, with a reproduction check on its own benchmark | S2-1 SIW beats the best tuned learner (hard); S2-2 no tuned learner beats SIW (lit/easy); S2-R VariBAD reproduces |
| S3 more robot worlds | L9, L1 | A | actuator reversal (mirror world at scale), slippery floor, hidden target speed; labelled libraries, learned dynamics filter where the regime shows only in the physics | S3-rev-1/2 averaging trapped, SIW escapes; S3-fric SIW not worse; S3-vel SIW not beaten |
| S4 separation theorem | L15, L16 | A | analysis, not a cluster run | — |
| S5 R12 on fresh data | L10, L5, L12 | B | R12 unchanged on two M5 panels no experiment touched | S5-1 … S5-5 |
| S6 machine-learning baselines | L11 | B | LightGBM (censored pinball), an LSTM with a censored likelihood, Chronos zero-shot, in R12's closed loop | S6-1/2 ours beats the best ML baseline; S6-3 ours beats the best of all |
| S7 regimes on the best forecaster | L3 | B | the best S6 forecaster (fixed rule) as the level, our regime libraries on its errors, K = 1 and 4 | S7-1 K = 4 beats K = 1; S7-2 beats the forecaster alone |
| S8 explanations | L17 | B (A) | deletion and stability tests for our orders, LightGBM with TreeSHAP, and SIW's cases against a network's attributions | S8-1 deletion ratio ≥ 5 |
| S9 runtime | L18 | B, A | time per decision, memory and refit time at scale; the GPU speed-up | descriptive |
| S10 process | L19, L20 | all | a clean copy of the code reruns R12's primary cell and A2's hard-world rules on the cluster; OSF text, anonymised log, release and AI disclosure are documents | R12 cell totals within 0.1% |
| S11 hedging | L14 | C | not approved; not in this run | — |

## How the GPUs are used

- **Network training runs on the GPUs.** That covers libraries, learners, recurrent and VariBAD agents, SAC, the
  LSTM forecaster and Chronos. Measured on the laptop with one thread, a TD3 update takes 3.8 ms and a recurrent
  update about 130 ms, against 0.06–0.28 ms for a physics step. The networks are the slow part.
- **Physics, filters, rules and the newsvendor methods stay on the CPU cores** of the GPU nodes. We don't switch to
  GPU physics, because that would change the benchmark.
- **Several small jobs share one GPU.** `run_all.sh` measures how many, on the first free GPU.
- **Every record names its device.** Within one experiment every arm runs on the same kind of device.

## The job graph

`scripts/make_s_jobs.py` writes it to `configs/lanes/S_gpu.txt` (793 jobs) and `S_cpu.txt` (277), longest runs
first. The development → selection → confirmation chains are dependencies: a selection waits for its development
jobs to finish, successfully or not, and a confirmation waits for its selection. Every grade runs at the end with
whatever finished.

The same graph ran end to end on the laptop at smoke scale before the upload. That smoke run checked the wiring
only; its numbers mean nothing.

## Needs from you, outside the run

- **S10:** OSF registrations need your account. I prepare the text from each decision-log entry. A rerun by someone
  you choose is stronger than mine.
- **S8:** a study with inventory planners needs your institution's ethics approval. It is not part of this run.
