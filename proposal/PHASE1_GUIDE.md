# Phase 1 guide: the immediate steps (I0–I5, Gate G1)

Working checklist for the first phase of `EXPERIMENT_PLAN_v2.md`, written in plain terms. The plan's window was 14 October – 3 November. Coding starts on 18 October, so either keep Gate G1 on 3 November by treating I5 as optional, or move G1 to about 6 November.

## What Phase 1 is for

Before training any learning agent, we make sure the foundation is solid:

1. **A ruler.** Test problems where we know the best possible score, so "close to the best" can be measured (I1).
2. **A correct diagnosis.** Proof, using perfect ingredients, that we understand *when and why* the obvious way of combining notebooks fails, and that our rule fixes it (I2).
3. **The reasons.** Short proofs that explain the diagnosis (I3).
4. **Working tools.** Confirmation that the learning algorithm can fill the notebooks well in an easy setting (I4).
5. **An early look at real data.** Whether ProtoHedge's real-data advantage depends on the market regime (I5).

All of this sits on a clean, tested code base where every method is compared fairly (I0).

---

## I0. Set up the workshop: code base, tests, fair evaluation

**In one sentence:** organize the code so that every method is tested on exactly the same scenarios, with automatic checks that the maths is right.

**Why:** every result in the paper is a comparison ("our rule beats averaging"). A comparison is only trustworthy if both methods face the same test scenarios, use the same tools and get the same budget. The moving-prototype project showed how easily unequal conditions create fake improvements.

**How it helps the goal:** every later step runs on this code. If the foundation is wrong, every result is wrong.

**Tasks:**
- [ ] Keep the copied folder (`deephedging moveable prototypes copy/`, about 15 GB, with its own `.git`) out of this repo's git: add it to `.gitignore`. Its `Data/` contains licensed WRDS files, which must never be committed or pushed.
- [ ] Create the package `src/protorl/` with the folders listed in the plan (envs, references, filters, actors, algos, eval), plus `configs/`, `scripts/`, `tests/`, `results/`.
- [ ] Move the brainstorm checks into it: the Riccati oracle, the belief dynamic programme, the combination rules and SIW.
- [ ] Reuse from the copied code instead of rewriting:
  - prototype selection: `build_payload_from_feature_matrix` and `validate_prototype_payload` in `prototype_extraction_torch.py`;
  - bounded actions: `softclip_torch.py`;
  - paired statistics: `paired_moving_block_bootstrap` and `seed_aware_paired_block_bootstrap` in `paper_study_torch.py`.
- [ ] Build "scenario tapes": pre-generated starting states, regime paths and noise for every evaluation episode, shared by all methods.
- [ ] Seed rules: development seeds 0–9; confirmation seeds from 1000, untouched until the end.
- [ ] Automatic tests:
  - the regime tracker (filter) matches brute-force enumeration of every possible regime path;
  - every action equals the blend of its reference actions (error below 1e-6) and stays within its bounds;
  - SIW equals stakes weighting when the information bonus is zero, or when actions do not affect what is learned;
  - averaging with one regime equals a single notebook;
  - MAP breaks ties deterministically.
- [ ] One command regenerates Table 1 of the proposal.

**Done when:** all tests pass and Table 1 regenerates from the package.

---

## I1. Build the answer key: 8 test problems with exact best-possible solutions

**In one sentence:** create 8 small simulated problems that switch between two hidden regimes, and compute, for each, the best score any agent could reach.

**What the 8 problems vary** (2 × 2 × 2):

| Question | Option A | Option B |
|---|---|---|
| How does the agent find out the regime? | **Only by acting.** Like a shower, you learn which way is hot only by turning the knob. | **Passively.** Like a weather report, you learn it whatever you do. |
| Do the two regimes want the same kind of action? | Same direction, different amounts | Opposite directions |
| Are mistakes equally costly? | Equal stakes | One regime's mistakes cost 4× more |

Each combination switches on a different failure, like a diagnostic panel in which each test checks one thing.

**Two answer keys per problem:**
- **Oracle:** the best agent if it could *see* the regime. A closed formula (coupled Riccati), checked against a brute-force grid.
- **Bayes-optimal:** the best agent that *cannot* see the regime and must guess it, as ours must. Computed by dynamic programming over (state, belief, time). This is the real ceiling for our agent.

**Why:** "performs close to the best possible agent" means nothing unless the best possible is known. This also sets us apart from ProtoSAC, which only compares returns against SAC.

**How it helps the goal:** it is the ruler for every later result.

**Tasks:**
- [ ] One simulator with knobs: xₜ₊₁ = 0.92xₜ + gain·aₜ + drift + noise; cost = weight·x²ₜ₊₁ + 0.05a²ₜ. "Only by acting" means the regimes differ in gain; "passively" means they differ in drift.
- [ ] The regime is observed only through the state's movement, never through the cost. Otherwise the cost would give the regime away.
- [ ] Stakes = how sharply cost rises when the action is off-target (weight·gain² + 0.05); set the cost weight to reach equal or 4× stakes.
- [ ] Extend the Riccati formula and the belief dynamic programme from `brainstorm_checks/` to include drift and cost weights.
- [ ] Accuracy: refine every grid until the answer changes by less than 0.5%; check the oracle against the brute-force grid.
- [ ] Calibrate each problem so that guessing matters but isn't hopeless. Bayes should be 10–40% worse than the oracle, and the regime should become clear 3–15 steps after a switch. Record any problem that can't meet these targets rather than forcing it.
- [ ] Keep the proposal's three original problems (E1-S, E1-A, E1-M) as extra cases, and add the one-step problem E0.

**Done when:** a table lists each problem's settings and its oracle, Bayes and no-control costs, all verified.

---

## I2. The diagnosis: ideal notebooks, predictions written in advance

**In one sentence:** give the agent perfect notebooks and perfect regime guesses, and see which way of blending the notebooks works in which problem, exactly as predicted.

**Why:** with perfect ingredients, any difference comes *only* from the blending rule. This tests our central explanation (averaging ignores stakes and can freeze) without any learning noise. Writing the predictions *before* running makes it a real test rather than a story told afterwards.

**Blending rules compared:**
- averaging by probability;
- stakes weighting;
- QMDP;
- follow the most likely regime (MAP);
- random draw by probability (Thompson);
- our SIW;
- one notebook over (state, belief).

**Predictions** (written now):

| Problem type | What should happen |
|---|---|
| Regime learned passively, equal stakes | Every rule about equally good, within 5% of Bayes; MAP a bit worse |
| Regime learned passively, unequal stakes | Stakes weighting and SIW beat averaging; MAP worst |
| Learned only by acting, opposite directions | Averaging freezes (more than 50% worse). Stakes weighting freezes too when stakes are equal, and may partly escape when they are unequal. MAP and SIW within 10%; Thompson escapes but less well (about 20%) |
| Learned only by acting, same direction | Every rule within about 5% |
| All problems | SIW within 10% of Bayes |

**No peeking:** SIW has one knob, the weight of the information bonus. Choose it on the three practice problems (E1-S, E1-A, E1-M), freeze it, and only then test on the eight problems. Also try the scale-free version of the knob, and keep whichever carries over better.

**How it helps the goal:** this becomes the paper's core insight (Section 3 and its headline heatmap). It also shows that SIW deserves the learning experiments that follow.

**Tasks:**
- [ ] Notebooks = the oracle's best action for each regime; the guesses come from the exact regime tracker.
- [ ] Run every rule on all problems (plus the three practice problems) on the same scenario tapes.
- [ ] Extra checks: regime persistence (switching rarely or often), noise level, and wrong starting guesses.
- [ ] Heatmap: rows = rules, columns = problems, colour = % worse than Bayes. Add a table of predictions against outcomes.

**Done when:** the predictions hold in at least 7 of 8 problems and SIW is within 10% of Bayes everywhere. If a prediction fails, stop and rethink the explanation before any learning.

---

## I3. The maths: short propositions and proofs

**In one sentence:** prove *why* the diagnosis comes out the way it does.

**What to prove:**
1. **Stakes rule.** When mistakes cost different amounts, the best blend weighs each regime by probability × stakes. SIW without the bonus does exactly that (for the simple cost shape we use).
2. **Freezing.** In the symmetric shower case, "turn left" and "turn right" average to "don't turn". Not turning reveals nothing, so the guess stays 50/50 forever. Any rule that treats the two regimes symmetrically does this; MAP and SIW escape only because they break the tie.
3. **A floor on the error.** Any rule that blends in proportion to the guess must make at least a certain error, which can be computed from the answer key.
4. **When the bonus switches off.** If acting doesn't change what you learn (passive problems), the information bonus does nothing, and SIW becomes plain stakes weighting.
5. **Optional:** near 50/50, averaging learns very slowly; MAP doesn't.

**Why:** experiments show *that* it happens; proofs show *why it must* happen. Reviewers trust a clear reason, and the supervisors asked for methodological depth.

**How it helps the goal:** it turns observations into general statements, and these become the paper's "why" section.

**Done when:** the proposition statements and proofs are drafted, each checked against the numbers from I1–I2.

---

## I4. Tool check: can TD3 fill the notebooks when the regime is known?

**In one sentence:** train the agent with the RL algorithm (TD3) in the easy setting where it is *told* the regime, and check that it learns nearly perfect notebooks.

**Why:** later, if the agent performs badly, we need to know whether the blending rule is at fault or the learning machinery. Testing the machinery in an easy setting separates the two, like checking that a car's engine runs on a dry road before testing it on ice.

**How it helps the goal:** it gives us a trusted, frozen training recipe for Phase 2, where the regime is hidden.

**Tasks:**
- [ ] Write a minimal TD3: two critic networks, a replay buffer, target networks, exploration noise. It is new code; the copied code trains ProtoHedge with pathwise Deep Hedging gradients, not RL.
- [ ] Build the notebook actor as in ProtoHedge: real past states as anchors, chosen by clustering (reuse the prototype extraction code), each with a learned, bounded action; one notebook per regime.
- [ ] Settings: 200k steps, 5 seeds, the four "only by acting" problems; try 4, 8 and 16 cases per notebook and three similarity temperatures.
- [ ] Compare with the oracle and with a plain neural-network actor.
- [ ] Check that the learned actions at the anchor states resemble the oracle's actions.

**Done when:** notebooks with 8 cases each come within 5% of the oracle in all four problems. If not, fix training (scaling, temperature, learning rate, anchor coverage) before Phase 2.

---

## I5. Early real-data peek: does ProtoHedge's advantage depend on the regime?

**In one sentence:** label each real test episode from your empirical paper as calm or volatile, and check whether ProtoHedge's advantage over Deep Hedging differs between the two.

**Why:** it is a cheap early signal for the finance part.
- If the advantage depends on the regime, regime-aware ProtoHedge on real data is well motivated.
- If not, the finance section should rely more on the simulated markets.

**How it helps the goal:** it gives a motivation figure and shapes the real-data experiment (L3).

**Where the data are:** the per-episode paired test outcomes of the empirical paper are in `~/deephedging/.deephedging_real_runs/submission_rerun_scientific_v4/<liability>/<TICKER>_full_grid_800_epochs/`: `paired_test_liability_offsets.npz`, with dates in `fixed_episode_metadata.csv`. (The copied folder's `paper_confirmation_v2` is the moving-prototype confirmation: 4 tickers, 2025 test, also with per-episode realized volatility. It is useful as a second check.)

**Tasks:**
- [ ] Fit a 2–3 regime HMM on daily returns and realized volatility from the training years only (up to 2018), so there is no look-ahead.
- [ ] Give each test episode (2022–2024) the regime the HMM assigns at its start date, using only past data.
- [ ] Compare the paired ProtoHedge-minus-Deep-Hedging results by regime, with the existing block bootstrap (block length 20).
- [ ] Write down the regime definition *before* looking at the comparison.

**Done when:** a figure and a one-paragraph conclusion, either "regime matters" or "it doesn't".

---

## Gate G1: is the foundation solid?

| Check | Pass if |
|---|---|
| Answer key (I1) | Every problem's best-possible scores are verified (grids converged, oracle checked) |
| Diagnosis (I2) | Predictions hold in at least 7 of 8 problems, and SIW is within 10% of Bayes everywhere |
| Tools (I4) | TD3-trained notebooks come within 5% of the oracle when the regime is known |

- **If the diagnosis fails:** rethink the explanation with the supervisors before going further.
- **If the tools fail:** fix training first.
- **Bring to the supervisors:** the heatmap, the answer-key table and the draft proofs.

## Suggested order from today

| Days | Work |
|---|---|
| 1–4 | I0: package, tests, porting the checks, `.gitignore` for the copied folder |
| 3–9 | I1: simulator, answer keys, accuracy checks, calibration |
| 8–14 | I2 (diagnosis) and I4 (TD3) in parallel; TD3 can train while I2 runs |
| Throughout | I3: proofs, as I1–I2 confirm each statement |
| 12–15 | I5, if time allows |
| ~Day 15 | Gate G1 |

**What you will have at the end of Phase 1:**
- a tested code base;
- an answer key for 8+ problems;
- the paper's core figure;
- a draft theory section;
- a working TD3 recipe;
- a real-data motivation figure.
