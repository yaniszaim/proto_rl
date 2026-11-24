# The S experiments: plan, status and how they run on the CBS GPUs

Written 2026-11-23. This file holds the designs. Each experiment's binding protocol is its decision-log entry
(`docs/decision_log.md`), written before it runs. The paper split (A: method, B: applied newsvendor, C: finance) is
decided after the results; every S experiment is useful to at least one paper.

## Where things stand

| Step | Fixes | Paper | Code | Runs on | Status |
|---|---|---|---|---|---|
| S1 robots without privileged information | L6, L7, L1 | A | `scripts/s1_no_privilege.py` | GPU (training), CPU (scoring) | ready: development round (seeds 0–2) |
| S2 stronger robot baselines | L8 | A | `scripts/s2_baselines.py`, `agents/sac_vec.py` | GPU | ready: development round, our own learners. Official VariBAD and a switching method: your choice (below) |
| S3 more robot worlds | L9, L1 | A | to write next | GPU, CPU | designed (below) |
| S4 separation theorem | L15, L16 | A | maths, then a numeric check | — | designed (below) |
| S5 fresh-data test | L10, L5, L12 | B | `scripts/s5_fresh_panel.py` | CPU | ready: confirmatory, pre-registered; panels built and checked |
| S6 machine-learning baselines | L11 | B | to write next | GPU (deep, Chronos), CPU | designed (below) |
| S7 regimes on a strong forecaster | L3 | B | after S6 | CPU | designed (below) |
| S8 explanations | L17 | B (A) | to write next | CPU | designed (below) |
| S9 runtime at scale | L18 | B, A | `scripts/s9_runtime.py`, `scripts/gpu_bench.py` | CPU, GPU | ready |
| S10 process | L19, L20 | all | documents | — | started (this file, the cluster runbook) |

You run everything on the grid yourself (`cluster/README.md`). Claude never connects to it: it prepares the code,
the job lists and the commands, and analyses the results you bring home.

Job lists (`python scripts/make_s_jobs.py`): `configs/lanes/s1_dev_gpu.txt` (12), `s1_dev_cpu.txt` (12, waits for
training), `s2_dev_ant_gpu.txt` (90), `s2_dev_cheetah_gpu.txt` (90), `s5_cpu.txt` (67), `s9_cpu.txt` (2). Every job
writes its record last, so a restarted runner skips finished work. One list is run by one runner only.

## How the GPUs help, and where they do not

Measured on the laptop, one thread: a TD3 update takes 3.8 ms, an Ant-v5 step 0.28 ms and a HalfCheetah-v5 step
0.06 ms. Training time is mostly network updates, which is what a GPU speeds up. Physics (MuJoCo), filters, the rules
and the newsvendor methods stay on CPU cores. We do not switch to a GPU physics engine, because that would change the
benchmark. So the cluster helps in two ways:

- **GPUs** for every network: case libraries, learners, recurrent and VariBAD-style agents, SAC, and in S6 the deep
  forecaster and the pretrained one. Several small jobs share one GPU. `scripts/gpu_bench.py` measures the speed-up
  and how many jobs per GPU still scale, on the first GPU we use, before anything is launched.
- **Many CPU cores** on the GPU nodes for scoring and the newsvendor (S5, S7, S8, S9).

Within one experiment every arm runs on the same kind of device (GPU runs are not bit-reproducible), and every record
names its device. With the CPU default the code is bit-identical to before (`tests/test_device.py`).

First wave (the table in `cluster/README.md`): S1 development and S2 development on researchgpu04/05 (A40s); S5 and
S9 on CPU workers. If the speed-up is in the expected range (3–5x per job, several jobs per GPU), the first wave takes
about a day of wall-clock time. The laptop would have needed 3–7 weeks for S1–S3.

## S1 — robots without privileged information (paper A)

The audit of 2026-11-18 found SIW was given three things on the robots: regime labels in training, the exact filter,
and stakes from the reward formula. S1 removes all three at once, on hard HalfCheetah and hard Ant.

- **Libraries:** learned with the regime hidden (M3's routed training), with the filter itself learned during training
  (EM on the signals seen so far, refitted every 50k/100k transitions, each refit aligned to the last). No label, no
  known noise or switching rate.
- **Scoring filter:** EM on exploration with random blends of the libraries (E3's design).
- **Stakes:** estimated from rewards. Each library acts alone; its reward rate in each fitted regime is weighted by
  the smoothed regime posteriors. Libraries are matched to regimes by those rates, never by labels.
- **Tuning and rules:** κ (and the horizon H on Ant) is chosen by SIW's own development return. HalfCheetah uses SIW
  over whole library actions (as M3 found); Ant uses horizon SIW (as A2).
- **References:** the same libraries with the exact filter and formula stakes show what the privileges were worth.
- **Learners:** the earlier ones (A5, A1, A2) are scored again on S1's tape. The belief learners keep the exact
  belief, which makes the comparison conservative for us. S2's tuned learners join at confirmation.
- **The one modelling choice left** is the number of regimes. Held-out likelihood over R = 1…6 is reported as a check.
- **Development** (seeds 0–2) compares two warm-ups of the training filter. It decides whether filter-free training
  makes running gaits, on Ant especially. If it does not, the fallback is training with the exact filter and
  testing without privileges, disclosed as such.
- **Confirmation:** seeds 110–119, a fresh tape, pre-registered after development.

## S2 — stronger robot baselines (paper A)

- **Learner families:** the exact-belief network and case library (TD3 as before, and SAC), recurrent TD3, and
  VariBAD-style. On HalfCheetah and, new, on Ant (the first meta-RL learners there).
- **Tuning:** five configurations per family (c0 = the setting used so far: learning rates, reward scale for the 8×
  penalty, sequence length, decoder window, KL weight, latent size), chosen on development seeds 0–2 by mean
  development return in the hard world. SIW gets 5–6 κ values; the learners now get as many configurations.
- **Budgets:** recurrent agents on HalfCheetah also at 3× (1.8M steps).
- **Confirmation:** seeds 110–119 on S1's frozen test tape, paired with SIW.
- **Your choice: the published code of two outside methods.**
  - The methods: the authors' official VariBAD (github.com/lmzintgraf/varibad; its licence is still to be checked)
    and one method built for regimes that switch within an episode.
  - The issue: the project's rule so far is that third-party code is not executed, which is why R7 reimplemented
    HDPO.
  - Option 1, their code: a pinned version, read in full first, with our switching tasks ported to its interface
    (2–4 days). You run it on CBS in its own environment. It learns on-policy, so it needs its published budget
    (tens of millions of steps), reported beside the equal-budget results.
  - Option 2, my faithful reimplementations, tested here.
  - Option 3, neither: S2 then rests on the six families above.

## S3 — more robot worlds (paper A)

All on HalfCheetah, labelled libraries (X3's design), the same learners as S2, development seeds 0–2, then seeds 110–119.

- **C-Rev, actuator reversal (torques a → −a in regime 1).**
  - This is the mirror world at scale: the two regimes' best policies are negatives of each other, so averaging
    under a 50/50 belief outputs zero torque. Zero torque reveals nothing, because the dynamics are the same in both
    regimes.
  - The regime shows only in the dynamics. The filter is learned: per-regime linear-Gaussian models of the next joint
    velocities. SIW's information term uses the same models (for two regimes, the exact mixture information for the
    Mahalanobis distance of the predicted responses).
  - Prediction: averaging stays at standstill; SIW escapes; the size of the gap is the robot-scale test of the
    turn-off result.
- **C-Mass, a hidden mass or friction change.** The gaits differ mildly and every action is informative. The theory
  predicts no turn-off, so SIW ≈ stakes blend ≈ the belief network. This checks that SIW does not hurt when
  information is free.
- **C-Vel, a hidden target speed** (the literature's Cheetah-Vel), with a noisy reward signal and the exact filter.
  The prediction is that every belief-using agent ties. This shows we do not over-claim.
- Development chooses the world parameters (mass factor or friction, target speeds, signal noise) and freezes them
  before confirmation.

## S4 — a separation theorem (paper A)

A lower bound on the cost per regime switch for any policy that depends continuously on the belief, near a turn-off,
built from Proposition 2's waiting rate Λ. Against it, an upper bound for SIW above its escape threshold (Proposition
4): SIW leaves the 50/50 belief in a bounded expected time, while a continuous rule waits about log(1/δ)/Λ per
switch. A numeric check follows, in the style of P12.
Outcome uncertain; if it fails, the paper keeps Propositions 1–5 and the measured waiting rates. This is my time, not
compute, and runs alongside S1–S3.

## S5 — R12 on fresh data (paper B; pre-registered)

- **Design:** R12's frozen method, baselines, tuning protocols, checks and grader.
- **Panels:** two M5 panels that no experiment has touched.
  - 600 item × store series, R5's eligibility, outside R4, R5 and every item × state that R9 sampled.
  - 600 item × state aggregates, outside R9's 600 and containing none of R4's or R5's series.
  - No overlap with earlier panels (checked).
- **Predictions:** in the decision log (S5-1 to S5-5).
- **Other fresh data:**
  - FreshRetailNet-50K (CC BY 4.0, real stockout flags) has about 90 days per series, too short for the 60-day
    burn-in plus scoring. It is kept for a later realism check of the censored filter.
  - Favorita daily data would need your Kaggle account and a licence check.

## S6 — machine-learning baselines (paper B)

- **Three forecasters,** each ordering at its predicted cr-quantile:
  - LightGBM on censored histories with the newsvendor (pinball) loss (R4c's recipe), which is also the end-to-end
    learner;
  - a deep forecaster with a censored likelihood (DeepAR-style negative binomial, on GPU);
  - a pretrained forecaster used zero-shot (Chronos-Bolt, on GPU; the weights are downloaded once).
- **Equal-information protocol** as R12: the same burn-in, only sales after it. Refit every 28 days on past data
  only, with R12's look-ahead and censoring checks.
- **Pooling:** unlike ours, they may pool across series. We state this.
- **Tuning and test:** hyperparameters are tuned on R12's old panels or validation periods, never on S5's fresh
  panels. The test is pre-registered on the fresh panels and reported on the five old ones.

## S7 — regimes on a strong forecaster (paper B, after S6)

The best S6 forecaster replaces our level tracker. Regime libraries are fitted to its errors, with the stakes order.
It is compared with that forecaster alone and with one library. This tests whether regimes add anything beyond modern
forecasting (L3). It is pre-registered after S6's tuning.

## S8 — explanations (paper B, a robot part for A)

- **Deletion tests:** remove the cases an order names; the order must move as its weights say.
- **Stability:** the named cases on neighbouring days.
- **A comparison with SHAP** explanations of the LightGBM baseline (faithfulness and stability by the same
  measures).
- **On the robots:** the deletion test against the network on (state, belief).

A study with inventory planners would fix L17 fully. It needs your institution's ethics approval (4–8 weeks); your
call.

## S9 — runtime (papers B and A; descriptive)

- **Robots:** time per decision of SIW and the fixed rules with the real libraries.
- **Newsvendor:** time and memory per series for 100 and 1,000 series, extrapolated linearly to 50,000.
- **GPU speed-up** per job on each GPU type.
- **First reading** (laptop, quick mode, under heavy load): Ant's horizon SIW 1.9 ms per decision for one episode,
  0.7 ms batched over 100; HalfCheetah's SIW 0.56 ms single, 10–71 µs batched.

## S10 — process (all papers)

- **Public, time-stamped registrations:** OSF, from your account. I prepare the text from each decision-log entry.
- **An anonymised decision log** for reviewers.
- **A rerun** of two or three headline results from a clean copy of the code. I can do this; a rerun by someone you
  choose is stronger.
- **A code release** without licensed data.
- **The AI-use disclosure** both venues ask for: a draft.

## S11 — hedging (paper C; not approved)

About 3–4 days and 50 CPU-hours. Not started.
