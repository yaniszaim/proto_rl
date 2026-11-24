# Decision log

Every choice that later results depend on is recorded here *before* the runs that test it. Never edit an entry after seeing the result it was meant to test; add a new dated entry instead.

## 2026-10-20 — I0/I1 conventions

1. **Observation convention.** In the benchmark cells, the regime is observed only through state transitions. Per-step costs are a training signal, not an observation, both for the agent's filter and for the Bayes reference. Reason: with unequal cost weights, an observed cost would reveal the regime exactly.
2. **Stakes.** A regime's stakes are its action curvature. In the frozen-library experiments these are the regime-known values D_i(t) = S_i(t) g_i² + ρ from the Riccati solution. The myopic version is k_i = h_i g_i² + ρ, and "equal" and "unequal (4×)" stakes are set with this myopic version.
3. **Factorial cells** (`configs/i1_cells.yaml`):
   - **Action-dependent:** g = (0.35, 0.20) for same direction, (0.35, −0.35) for opposite.
   - **Exogenous:** common gain 0.35, with d = (0.05, 0.15) for same direction and (0.10, −0.10) for opposite.
   - **Stakes:** set h₁ to reach k₁ = k₀ or 4k₀.
4. **Calibration targets.**
   - The Bayes-versus-oracle gap must lie in **[10%, 60%]** of the oracle cost. This was originally [10%, 40%]. It was widened *before* the frozen run, after a smoke test on tiny grids showed that the action-dependent, opposite-direction cells have an inherent gap of about 50%: a wrong guess pushes the state the wrong way. The purpose of the box is unchanged: uncertainty must matter, but the task must not be hopeless. No method comparison had been run.
   - The detection delay must lie in [3, 15] steps.
   - Calibration uses MAP over ideal libraries as a fast proxy for the Bayes agent. The final Bayes values are reported, and cells outside the targets are flagged "boundary" rather than forced.
5. **Seeds.**
   - Calibration tape: 10 000. Evaluation tape: 10 001 (shared by every method within a cell).
   - Development training seeds 0–9; confirmation seeds from 1 000 000, untouched until the confirmation stage.
6. **Grids.**
   - Bayes reference, base grid: nx = 201 on [−5, 5], 51 belief points, 41 actions, 12 quadrature nodes.
   - Accuracy check: nx = 301, 81 belief points, 61 actions, 16 nodes.
   - Regime-known validation DP: nx = 401, 201 actions, 16 nodes.

## 2026-10-20 — I1 outcome (frozen before any method comparison)

- **Noise levels** (`configs/i1_cells_frozen.yaml`): AS-E/U 0.10, AO-E/U 0.25, XS-E/U 0.10, XO-E 0.15, XO-U 0.125. The development worlds keep the proposal's values: E1-S 0.15, E1-A 0.30, E1-M 0.15.
- **Final Bayes-versus-oracle gaps** (the price of not knowing the regime): AO 38–48%, XO 12–14%, XS 7–8%, AS about 3%.
  - The XS cells were labelled "calibrated" from the MAP proxy, but their final Bayes gap is slightly below the 10% target: the proxy overstates the gap when the regime is revealed passively.
  - The AS cells cannot reach the target at any noise level; when the regimes agree on direction, the regime barely matters.
- **Roles:** AO and XO are the primary "regime matters" worlds; AS and XS are control worlds where the regime matters little. They are kept, not redesigned, as the plan prescribes.
- **Accuracy:**
  - The clipped-Riccati oracle matches the constrained DP within 0.1% (the largest gap is dev_E1-A, +0.06%, where actions saturate on about 20% of steps).
  - The refined Bayes grid changes costs by at most about 0.5% (grid value: AS-E 0.51%, every other cell ≤ 0.40%).
- **Official Bayes reference** for later experiments: the refined-grid solution (`bayes_fine_mean` in `results/i1/answer_key.csv`). The base grid is used only where speed matters, and it is at most about 0.5% worse.

## 2026-10-21 — I2 (A2) pre-registration, before running

- **Predictions and the grading rules** are in `configs/i2_predictions.yaml`, written before the run; they follow `experiment_plan.pdf` section A2. Success = at least 7 of 8 worlds pass all their clauses, and SIW has REC ≤ 10% in every world.
- **SIW's information weight is chosen on the development worlds only:**
  - constant λ from {0, 0.05, 0.1, 0.2, 0.5, 1, 2}, and dimensionless κ from {0.25, …, 16};
  - choose by the smallest worst-case REC across E1-S, E1-A, E1-M;
  - the primary form is whichever of the two has the smaller worst-case development REC (ties go to constant λ). Both forms are reported on the eight benchmark worlds.
- **The single library over (state, belief) (G-BEL)** is built in its ideal form: cases on a fixed (x, belief) grid of 6×3 = 18 or 12×5 = 60 points, with attached actions equal to the Bayes agent's action at t = 0. It tests whether a smooth case blend can represent the Bayes policy at all.
- **Reference:** the refined-grid Bayes agent, re-run on the shared evaluation tape (seed 10001, N = 4000), so differences can be paired episode by episode.
- **Robustness sweeps** on AO-E (information mechanism) and XO-U (stakes mechanism): persistence T_ii ∈ {0.9, 0.95, 0.98, 0.995}, noise ×{0.5, 1, 2}, and starting beliefs (0.7, 0.3) and (0.95, 0.05). These use the base-grid Bayes reference, which is at most about 0.5% from the refined one.
- *Addendum, before running:* the G-BEL temperatures are half the squared grid spacing in each coordinate, so neighbouring cases get weight e⁻² ≈ 0.14. For 6×3 cases this gives τ_x = 0.32 and τ_b = 0.125; for 12×5, τ_x = 0.066 and τ_b = 0.031.

## 2026-10-21 — I4 (A4) learning check, pre-registered before running

- **Condition Z:** the agent is told the true regime. Each regime has its own library: K real cases chosen as k-means medoids of the warm-up states visited in that regime (labels are allowed in this condition), with learned bounded actions u = tanh(θ). The decision weights are one-hot on the true regime.
- **Fixed TD3 recipe** (`TD3Config` defaults in `src/protorl/agents/td3.py`):
  - critics: twin 2×128;
  - updates: actor every 2 critic updates, target smoothing 0.2 clipped at 0.5, exploration noise 0.1, batch 256, learning rate 3e-4;
  - training: 200k environment steps including 10k uniform-random warm-up, one gradient update per transition, Polyak 0.005, γ = 0.99;
  - episodes: truncated at the horizon with bootstrapping. Time is left out of the state because the stationary oracle is within 0.001% of the time-varying one.
- **Temperature selection, development worlds only:**
  - K = 8, τ ∈ {0.1, 0.25, 0.5};
  - worlds dev_E1-S and dev_E1-A, seeds 5 and 6;
  - τ* = the smallest mean REC against the oracle (ties go to 0.25).
- **Benchmark runs:**
  - worlds AO-E, AO-U, AS-E and AS-U;
  - prototype actor with K ∈ {4, 8, 16} at τ*, plus the MLP actor (2×128), seeds 0–4.
- **Evaluation:**
  - the final iterate on the shared evaluation tape (seed 10001, N = 4000), paired against the regime-known oracle;
  - learning curves on a separate development tape (seed 11, N = 500), for monitoring only, with no checkpoint selection.
- **Success, from the plan:**
  - mean REC ≤ 5% over seeds for K = 8 in all four worlds;
  - MLP ≤ 3%;
  - the learned policy close to the oracle's, measured as the mean absolute action difference over x ∈ [−1.5, 1.5], reported with no threshold.
- **I3 note:** the λ ablation for SIW in AO-E (`scripts/check_i3_propositions.py`) is a post-hoc illustration of Proposition P6 on the I2 evaluation tape. It is not used to choose anything; λ* stays the value frozen on the development worlds.

## 2026-10-21 — I2 (A2) outcome

- **Information weight**, frozen on the development worlds before any benchmark run:
  - dimensionless κ* = 1, worst development REC +2.2%;
  - constant λ* = 1, worst development REC +2.3%;
  - primary form: κ (smaller worst case), as the pre-registered rule prescribes. The full grid is in `results/i2/lambda_selection.csv`.
- **Pre-registered grading** (`results/i2/predictions_check.csv`): 7 of 8 worlds pass all their clauses, and SIW is within 10% of Bayes in every world. The success criterion is met.
- **The one failed clause:** AO-U, "MAP within 10%". MAP is +14.4% above Bayes (±0.8%).
  - The prediction assumed MAP only suffers from turn-off; it also suffers from stakes blindness.
  - In AO-U the regime it ignores can carry 4× the stakes, and Proposition P1(b) gives MAP's one-step penalty as (b_ignored · k_ignored)² Δμ² / Σ b k.
  - SIW, which weights by stakes, is +2.8% (κ form) and +1.5% (λ form) there.
  - The prediction is reported as failed. It is not revised.
- **Exact predictions confirmed episode by episode** on the 4,000-episode tape:
  - In AO-E, averaging and stakes weighting cost exactly what no control costs (max difference 1e-14); QMDP agrees to 1e-9.
  - In the four passive worlds, SIW equals stakes weighting (max difference 5e-11).
- **Single belief-space library (G-BEL, ideal cases).**
  - With 60 cases it is within about 3% of Bayes in the six worlds where the regimes agree or are revealed passively.
  - It is still +10.5% in AO-E and +52.9% in AO-U, where the regime is revealed only by acting; with 18 cases it is +109% and +74% there.
  - The two-library design with SIW is within 2.8% everywhere.
- **No change** was made to rules, predictions or grading after seeing results. The heatmap layout was adjusted after the run (cosmetic only), and the analysis was regenerated from the saved per-episode costs with `--analyze-only`.

## 2026-10-21 — I5 (A5) real-data regime reanalysis, pre-registered before computing any regime-conditional result

- **Data.**
  - The empirical study's frozen outputs (`submission_rerun_scientific_v4`): paired test outcomes of the two validation-selected ProtoHedge models against Deep Hedging, for 10 underlyings, European and Asian calls, and 3 seeds.
  - Test episodes start between 2022-02-01 and 2024-12-31.
  - Daily total returns of each underlying come from the study's cleaned spot files. These are licensed: read locally, never committed.
- **Regime model:**
  - for each underlying, a 2-state Gaussian HMM on daily log total returns;
  - fitted by EM (10 random starts, best likelihood) on dates up to 2018-12-31 only, the study's training period;
  - "volatile" is the state with the larger variance.
- **Label.** The forward-filtered (causal) probability of the volatile state on each test episode's start date, using returns up to and including that date. The episode is volatile if this probability exceeds 0.5.
- **Outcome.**
  - Per-episode liability offset (higher is better), candidate minus Deep Hedging.
  - Metrics are computed per seed and then averaged, as in the study: the mean difference and the CVaR5 difference within each regime, and the volatile-minus-calm contrast.
- **Inference.**
  - A paired circular block bootstrap over the test episodes in time order: block length 20 and 2000 replicates, as in the study, with 95% percentile intervals.
  - Reported per underlying, and pooled as the average over underlyings with the same block draws for all of them.
- **Decision rule, from the plan.** A pooled contrast whose interval excludes zero counts as clear regime dependence, which motivates regime-aware hedging. Otherwise the result is null, and the finance section leans on simulated markets.
- **Committed outputs.** Only aggregate statistics (`results/i5/`).

## 2026-10-21 — I5 (A5) outcome

- **Regime models are sensible.**
  - Equities and sector ETFs have calm-state volatility of 10–29% a year and volatile-state volatility of 27–74%; for TLT the figures are 10% and 19%.
  - Both states are persistent, with daily stay probabilities of 0.92–0.99.
  - 2,591 of the 6,977 test episodes start in the volatile state.
- **Pre-registered result.**
  - *European calls:* clear regime dependence of ProtoHedge's tail advantage over Deep Hedging, for both validation-selected models. For the mean-selected model, the CVaR5 advantage is +0.027 [0.013, 0.037] in calm periods, +0.008 [−0.006, 0.022] in volatile periods, and the contrast is −0.018 [−0.029, −0.004]. For the CVaR-selected model the contrast is −0.011 [−0.020, −0.001].
  - *Asian calls:* no clear dependence.
  - *Mean differences:* no regime dependence anywhere.
- **Sensitivity, post hoc and not part of the decision rule.**
  - XLE (energy, 2022) contributes much of the European contrast. Without XLE the mean-selected contrast is −0.008 (no interval computed); the median over underlyings is −0.011, and 7 of 10 underlyings have a negative contrast.
  - For Asian calls, removing XLE moves the contrast to about zero.
- **Reading.** ProtoHedge's single library keeps its tail-risk edge in calm markets but largely loses it in volatile ones. This is moderate real-data motivation for regime-specific libraries (stage D), stated with the XLE caveat.

## 2026-10-21 — I2 robustness sweeps, and a post-hoc check of P6

- **Pre-registered sweeps** (not part of the success criterion), on AO-E and XO-U: persistence 0.9–0.995, noise ×0.5 and ×2, and starting beliefs 0.7 and 0.95.
  - SIW is within 3.2% of Bayes in every variant but one.
  - Stakes weighting and SIW stay within 0.6% in all XO-U variants.
  - In AO-E, averaging stays 117–302% above Bayes in every variant, including informative starting beliefs (+153%, +177%), as P5 predicts.
- **The exception: AO-E with noise ×2 (σ = 0.5).** The primary SIW form (κ* = 1) is trapped there, +146%, the same as averaging. Proposition P6 predicts this: the dimensionless form can escape only if κ > κ_crit = σ²/(2g²ā²), which is 1.02 at this noise level.
- **Post-hoc check** (`scripts/posthoc_p6_noise2.py`, `results/i3/noise2_posthoc.json`; not used to choose anything):

  | Setting | Threshold | Result |
  |---|---|---|
  | κ = 1 | κ_crit = 1.02 | +146% (trapped) |
  | κ = 2 | κ_crit = 1.02 | +1.3% |
  | λ = 0.5 | λ_crit = 0.83 | +146% (trapped) |
  | λ = 1 | λ_crit = 0.83 | +3.1% |

  The thresholds predict exactly which settings are trapped.
- **Lesson for stage B, recorded here before any stage-B run:** express the information weight relative to its P6 threshold (for example κ = ν·κ_crit with ν fixed in advance) rather than as a raw number. The threshold depends only on σ, g and ā, which a learned model also estimates. Any such change will be pre-registered and chosen on development worlds.

## 2026-10-21 — Stage B (B1) development notes, before any pre-registered B1 run

- **Infrastructure added** (no protocol yet):
  - hidden-regime TD3 (`agents/td3_belief.py`), with the critic seeing the belief;
  - rules applied inside the learner, with decision weights taken without gradient (`actors/torch_rules.py`);
  - SIW's information term read from a per-world (p, a) table, within 1e-3 of exact quadrature;
  - stakes read from the critic by a second difference at a certain belief.
- **One 40k-step code-check run touched a benchmark world** (AO-E, SIW, critic stakes): +87% above Bayes. No design decision is taken from it. From here on, B1 design choices are made on the development worlds only.
- `combine_siw` was refactored into `siw_weights` plus the action. It was verified to be bit-identical to the version used in I2 (11 worlds, 4 weights, 500 states).

## 2026-10-21 — I4 (A4) outcome and Gate A

- **Temperature**, chosen on the development worlds: τ* = 0.25. Mean REC against the oracle was +1.29%, against +1.45% for τ = 0.1 and +4.45% for τ = 0.5.
- **Primary criterion met.** With K = 8 cases per regime, the learned libraries are within 5% of the regime-known oracle in all four worlds (mean of 5 seeds):

  | World | Mean REC | Worst seed |
  |---|---|---|
  | AO-E | +1.27% | +1.5% |
  | AO-U | +2.23% | +3.2% |
  | AS-E | +1.39% | +3.0% |
  | AS-U | +2.45% | +3.8% |

  The learned policy is within 0.02–0.07 of the oracle's action on average.
  - K = 4 is too few (+3.2% to +6.7%). K = 16 is no better than K = 8.
  - Learning curves plateau by 100–160k steps.
- **Secondary criterion not met.** The MLP actor (2×128, same recipe) is +2.2–2.3% in three worlds but +6.3% in AO-U, with large seed variance (worst seed +13%); its last iterate fluctuates.
  - Action before stage B2: tune the MLP baseline on the development worlds, with the same budget as the prototype actor, so the neural comparison is fair rather than flattering.
- **Gate A: pass.** The answer key is verified (A1), the diagnosis holds (A2: 7/8 worlds, SIW within 2.8% everywhere), and TD3 learns near-oracle libraries with the regime known (A4). The theory (A3) and the real-data check (A5) are done. Proceed to stage B.
- **Stage B development, on the development world E1-S only** (exploratory, before pre-registration). TD3 with SIW inside the actor and the regime hidden (κ = 1, K = 8, τ = 0.25):
  - with exact model stakes: +2.0% (±0.3%) above Bayes after 200k steps;
  - with stakes read from the critic (second difference): unstable, +20% to +75% through 150k steps (stopped).
  - Before the B1 pre-registration, decide how stakes are obtained: exact model curvature, or a curvature estimator that is validated first on the development worlds.

## 2026-10-22 — B1 (M1) pre-registration, before any B1 run

- **Protocol:** `configs/b1_protocol.yaml`, committed before the run. Summary:
  - **Information weight.** κ = ν·κ_crit(world) with κ_crit = 2σ²/((g₀−g₁)²ā²); this is P6's threshold, written for any pair of gains. ν is chosen from {1.5, 2, 3, 4, 6, 8, 12} with ideal libraries on the development worlds only, crossed with noise ×{0.5, 1, 2}: the smallest worst-case REC wins, and ties within 0.1 points go to the smaller ν. This implements the stage-B lesson logged on 2026-10-21.
  - **Stakes:** the exact model curvature D_i. Stakes read from the critic were unstable on E1-S, so they are kept only as an ablation (SIW, key worlds, seeds 0–1). Using the model is consistent with stage B, where the belief also comes from the exact model; in stage C both will come from the fitted model.
  - **Recipe:** frozen from A4 (TD3 defaults, 8 cases per regime, τ = 0.25).
- **Runs:**
  - rules SIW, averaging and MAP trained with the regime hidden;
  - key worlds AO-E, AO-U, XO-E and XO-U with seeds 0–4;
  - control worlds AS-E, AS-U, XS-E and XS-U with seeds 0–2;
  - SIW alone on AO-E with doubled noise, seeds 0–4.
- **Scoring:** the shared tape (seed 10001, N = 4000), paired against the I2 Bayes runs. Seed means come with 95% t-intervals, plus the fidelity of each library used alone with the regime known.
- **Success, from the plan.** All three must hold:
  1. SIW is within 10% of Bayes in every key world, with the upper interval end ≤ 15%;
  2. averaging-trained libraries are above 30% in AO-E and AO-U;
  3. MAP's mean REC exceeds SIW's by at least 3 points in at least 3 of the 4 unequal-stakes worlds.
- **Also predicted:** SIW within 10% in AO-E with doubled noise, and within 5% in every control world.
- **Pipeline check:** a smoke run (12k steps per run) checked the pipeline. Its numbers are not results and inform no choice.

## 2026-10-22 — B1 (M1) outcome

- **Information weight.** Chosen on the development worlds: ν* = 12, the top of the pre-registered grid; worst development REC +2.3%. The low-noise mirror variant (E1-S, σ ×0.5) drives the choice: it reaches +2.0% at ν = 12 against +4.6% at ν = 8, and every other variant is flat for ν ≥ 3. P6 explains this: with κ = ν·κ_crit, SIW escapes at b = ½ exactly when |μ| > ā/√ν, whatever the noise, and in low noise the state, and hence μ, stays small.
- **Pre-registered success criterion: NOT MET.** Prediction 3 fails.

  | Prediction | Result | Values |
  |---|---|---|
  | 1. SIW near Bayes in key worlds | **holds** | AO-E +2.0%, AO-U +4.0%, XO-E +4.2%, XO-U +7.3%; all upper interval ends ≤ 9.3% |
  | 2. Averaging fails where acting reveals the regime | **holds** | AO-E +158%, AO-U +128% |
  | 3. MAP loses where stakes differ | **fails** (2 of 4 worlds, 3 needed) | MAP − SIW: AO-U +12.2 and XO-U +4.3 points, but XS-U −5.1 and AS-U +0.6 |
  | Doubled noise in AO-E | **holds** | SIW +6.8%, against +146% for the frozen κ = 1 in A2 |
  | Control worlds | **fails** | AS-E +1.1% and AS-U +1.4%, but XS-E +20.0% and XS-U +79.5% |

- **Diagnosis of the control failure.** This is a learner failure, not a rule failure, and it is post hoc.
  - In XS-E and XS-U every rule is far from Bayes (averaging +20% and +50%, MAP +34% and +74%).
  - Each library used alone with the regime known is +91% to +277% above the oracle.
  - Cause: the cases are medoids of warm-up states, where actions are random and the state drifts, spread over [−0.54, 2.28]. The oracle keeps the state within [−0.17, 0.17], so only 1 of 8 cases covers the operating region, and the low-noise XS worlds punish small errors heavily.
  - A4 validated the recipe only in the action-revealed worlds, so this gap went unseen. It also blurs the MAP-versus-SIW comparison in XS-U.
- **Other observations.**
  - SIW and MAP detect switches in 3.4 steps in the AO worlds, against 8–17 for averaging.
  - Stakes read from the critic (ablation) remain unstable: +13% to +77%.
- **The verdict is recorded as NOT MET and will not be revised.** Any rerun with a corrected recipe is a new pre-registered experiment (B1b), reported as such.
- **Next.**
  - Fix case coverage on new development worlds of the passive kind; none exist yet, so they will be logged before use.
  - The candidate fix follows ProtoHedge's practice: draw cases from states visited by a sensible policy, here by refreshing the cases from the agent's own recent states partway through training.
  - Then extend the A4 learning check to all eight worlds, and only then pre-register B1b.

## 2026-10-22 — Fixing case coverage: development worlds and diagnostic, before any run on them

- **New development worlds, passive kind** (`configs/dev_cells_passive.yaml`), added because no passive development world existed:
  - dev_X-S: g = 0.30 in both regimes, d = (0, 0.12), σ = 0.12;
  - dev_X-SU: the same with 4× stakes;
  - dev_X-O: d = (0.08, −0.08).
  
  Their parameters differ from every benchmark world. They are used only to develop the learning recipe.
- **Candidate fix: case refresh** (`TD3Config.refresh_steps`; the default is off, so A4 and B1 stay reproducible). At the chosen steps, the cases are re-drawn as medoids of the last 20k visited states, and each new case starts at the old library's recommendation there, so the policy is kept.
- **Diagnostic** (`scripts/dev_case_refresh.py`):
  - regime known, as in A4;
  - recipes: no refresh, refresh at 50k, refresh at 40k/80k/120k;
  - the three passive development worlds, plus dev_E1-S and dev_E1-A to check that the fix does no harm;
  - seeds 0 and 1.
  
  A recipe is adopted only if it fixes the passive development worlds without hurting the action-revealed ones. It is then frozen and checked in an extended A4 run on all eight worlds before B1b is pre-registered.
- *Interim, 2026-10-22, during the diagnostic.*
  - With the regime known and the old recipe, the passive development worlds learn well: +1.8% to +3.9% against the oracle. Yet their warm-up cases cover the operating region about as poorly as in XS (1–2 of 8 cases, against 0–1). So case coverage alone does not explain the B1 failure.
  - **Next diagnostic:** the A4 learning check, which A4 should have covered, on the four passive benchmark worlds (XS-E, XS-U, XO-E, XO-U), with the frozen A4 recipe and seeds 0–2. It selects and tunes nothing. It only locates the failure: either learning fails even with the regime known (a recipe problem), or only when the regime is hidden (a stage-B training problem). Any fix will still be developed on development worlds.

## 2026-10-22 — The A4 recipe fails in the passive worlds even with the regime known

- **Diagnostic result** (`results/dev_a4_passive/`): the A4 learning check with the frozen recipe, regime known, seeds 0–2. Mean REC against the oracle: XS-E +11.7% (worst seed +17.7%), XS-U +37.2% (+57.0%), XO-E +6.2% (+8.1%), XO-U +13.1% (+14.4%).
  - So the B1 control-world failure is a learning-recipe problem, not a stage-B training problem.
  - **A4's pass is therefore limited to the four action-revealed worlds it tested.** This is recorded as a scope limit of A4; it does not revise A4's own verdict.
- **The case-refresh diagnostic is inconclusive.** On the first passive development worlds, which learn well with every recipe, refreshing changes REC by −0.9 to +1.4 points, with no consistent direction. Those worlds do not reproduce the failure.
- **New development worlds that should reproduce it** (`configs/dev_cells_passive.yaml`, logged before use): dev_X-S2 and dev_X-S2U (d = (0.06, 0.14), σ = 0.10) and dev_X-O2 (d = (0.09, −0.09), σ = 0.10).
- **Recipe diagnostic** (`scripts/dev_recipe_passive.py`, regime known, seeds 0–1). Recipes:
  - R0: K = 8, no refresh;
  - R1: K = 8, refresh at 40k/80k/120k;
  - R2: K = 16, no refresh;
  - R3: K = 16 with refresh.
  
  They run on the three new worlds, plus dev_E1-S and dev_E1-A for R2 and R3 (R0 and R1 there are known from the previous diagnostic).
- **Selection rule, fixed now:**
  - a recipe is eligible only if its mean REC is ≤ 3% in both dev_E1-S and dev_E1-A (no harm where learning already works);
  - among eligible recipes, choose the smallest worst-case mean REC over the three new worlds, with ties within 0.5 points going to the simpler recipe (order R0, R2, R1, R3);
  - if R0 already passes (≤ 5% in all three new worlds), the new worlds do not reproduce the failure, and nothing is adopted.
- **Then:** an extended A4 check on all eight worlds with the chosen recipe (5% bar), and only then the B1b pre-registration.

## 2026-10-22 — Recipe R1 adopted; extended A4 check and B1b pre-registered, before running either

- **Recipe diagnostic** (`results/dev_recipe_passive/`, regime known). Mean REC against the oracle on the new low-noise passive development worlds (X-S2, X-S2U, X-O2):

  | Recipe | X-S2 | X-S2U | X-O2 |
  |---|---|---|---|
  | R0: K = 8, no refresh (old recipe) | +12.6% | +41.4% | +4.5% |
  | R1: K = 8, refresh at 40k/80k/120k | +2.1% | +2.1% | +3.1% |
  | R2: K = 16, no refresh | +1.7% | +7.9% | +1.6% |
  | R3: K = 16, refresh | +1.6% | +2.6% | +2.0% |

  - These worlds reproduce the benchmark failure (XS-E +11.7%, XS-U +37.2% with R0).
  - All recipes are eligible, with ≤ 3% on dev_E1-S and dev_E1-A.
  - Worst cases: R0 41.4%, R1 3.08%, R2 7.95%, R3 2.65%. R1 is within 0.5 points of R3, so the rule picks the simpler recipe: **R1 is adopted**.
- **Extended A4 check (A4b), pre-registered:**
  - recipe R1, regime known, K = 8, τ = 0.25, seeds 0–2, all eight benchmark worlds;
  - pass if the mean REC against the oracle is ≤ 5% in every world (the A4 bar, now applied to every world);
  - B1b starts only if A4b passes.
- **B1b, pre-registered** (`configs/b1b_protocol.yaml`):
  - the B1 protocol rerun with recipe R1;
  - ν* = 12 is reused, because it was chosen with ideal libraries, which the recipe does not affect;
  - no critic-stakes ablation;
  - the same worlds, rules, seeds, scoring, predictions and success criterion as B1.
- **Reporting:** B1 stays recorded as NOT MET. B1b is reported as a separate, corrected experiment, together with the reason for the correction.

## 2026-10-22 — A4b outcome: fails narrowly; B1b not started, as pre-registered

- **A4b** (recipe R1, regime known, 3 seeds; `results/a4b/`). Mean REC against the oracle:

  | World | A4b with R1 | Old recipe (A4 or the passive check) | Within 5%? |
  |---|---|---|---|
  | AO-E | +1.7% | +1.3% | yes |
  | AO-U | +2.4% | +2.2% | yes |
  | AS-E | +1.9% | +1.4% | yes |
  | AS-U | +2.9% | +2.5% | yes |
  | XO-E | +3.8% | +6.2% | yes |
  | XO-U | +4.9% | +13.1% | yes |
  | XS-E | +3.6% | +11.7% | yes |
  | XS-U | **+5.7%** (worst seed +8.5%) | +37.2% | **no** |

- **Verdict: FAIL** by the pre-registered rule (≤ 5% in every world).
  - R1 removes most of the passive-world gap.
  - It costs 0.1–0.5 points in the action-revealed worlds.
  - It leaves XS-U, low noise with 4× stakes, 0.7 points over the bar.
- **As pre-registered, B1b was not started.** Running it anyway, iterating the recipe again, or re-scoping the stage-B claims is a protocol decision. It is left to the researcher, and is not taken after seeing this result.
- **Decision (researcher, 2026-10-22), before any B1b run:** run B1b despite A4b's narrow miss, with the caveat written into `configs/b1b_protocol.yaml`. With R1 and the regime known, XS-U's libraries are 5.7% from the oracle, so the `siw_controls` prediction may fail there for learning reasons. All other predictions and the success criterion are unchanged. Comparisons between rules remain informative, because all rules share the same learner.

## 2026-10-22 — B1b outcome

- **Pre-registered success criterion: NOT MET.** Prediction 3 fails again.

  | Prediction | Result | Values |
  |---|---|---|
  | 1. SIW near Bayes in key worlds | **holds** | AO-E +1.9%, AO-U +2.7%, XO-E +2.8%, XO-U +5.7%; upper interval ends ≤ 8.4% |
  | 2. Averaging fails where acting reveals the regime | **holds** | AO-E +106%, AO-U +101% |
  | 3. MAP loses where stakes differ | **fails** (1 of 4 worlds) | MAP − SIW: AO-U +11.3 points, but XO-U +0.3, XS-U −1.7 and AS-U +0.6 |
  | Doubled noise in AO-E | **holds** | SIW +1.7% |
  | Control worlds | **fails, as the caveat anticipated** | AS-E +2.3%, AS-U +1.8%, XS-E +3.1%, XS-U +9.1% |

- **The recipe fix worked.**
  - The passive worlds are now +2.6% to +9.1% for every rule, against +20% to +80% in B1.
  - Library fidelity improved accordingly (XS-E about 5–6%, XS-U 14–16%).
- **What the two runs (B1, B1b) jointly establish.**
  1. With learned libraries and the regime hidden, SIW is within 6% of Bayes in every key world and within 10% in every world, the worst being XS-U at 9.1%.
  2. Averaging, the original proposal's rule, fails where only acting reveals the regime (100–158%).
  3. The threshold-relative information weight holds across noise levels.
  4. The stakes penalty of MAP, clear with ideal libraries (A2: 4.9–7.7 points in XO-U, XS-U and AS-U), does not survive learning outside AO-U. With learned libraries MAP is within about 2 points of SIW there, within seed noise.
- **Reading.** The practical value of stakes weighting is concentrated where the regime is revealed only by acting and the stakes differ (AO-U: MAP +14.0% against SIW +2.7%). In passive or same-direction worlds the belief is usually confident, uncertain periods are short, and learning noise swamps the small one-step stakes penalty.
- **Post-hoc observation, not pre-registered:** SIW is the only rule within 10% of Bayes in every world. Worst cases are SIW +9.1% (XS-U), MAP +14.0% (AO-U), averaging +106% (AO-E). It may be stated in the paper only as a post-hoc observation, unless confirmed on the confirmation seeds (stage E).
- **Not changed:** B1's and B1b's verdicts both stand as NOT MET. The paper will report the stakes-penalty prediction as failing with learned libraries outside AO-U.

## 2026-10-22 — D2 (L1) pre-registration, before any full D2 run

- **Protocol:** `configs/d2_protocol.yaml`.
  - The world switches volatility between 15% and 35% (daily persistence 0.98, 20 daily steps, 20-day burn-in for the tracker). The liability is a short at-the-money call with 2 bp costs.
  - **Agents** (nine): regime-aware ProtoHedge with stakes weighting (SIW reduces to it here), averaging, MAP and a true-regime reference; single-library ProtoHedge with and without the belief; Deep Hedging without the belief, with it, and with the true regime.
  - **Training:** the empirical study's CVaR objective and model selection, Adam with lr 1e-3, full batch, 400 epochs, seeds 0–2. The epoch budget comes from timing alone.
- **Success, from the plan.** All three must hold:
  1. less tail risk than single-library ProtoHedge;
  2. less tail risk than averaging;
  3. CVaR5 within 10% of Deep Hedging given the belief.
  
  Both comparisons use a paired bootstrap over test paths.
- **Note written now:** after B1b, prediction 2 may fail, because this world is passive (trades do not move prices). It is kept as the plan states it.
- **Before this entry:** only smoke runs and a 20-epoch timing run. They inform nothing except the epoch budget.

## 2026-10-22 — D2 outcome: not met; the market lacks decision value for regime knowledge, and the learners undershoot analytic hedging

- **Pre-registered success criterion: NOT MET** (`results/d2/`, 3 seeds, 400 epochs, 20,000 test paths). Test CVaR5 of the liability offset, higher is better:
  - stakes −0.0731 against single-library ProtoHedge −0.0666: the difference is −0.0065 [−0.0070, −0.0060], so regime-aware ProtoHedge has more tail risk;
  - stakes against averaging −0.0727: −0.0004 [−0.0008, −0.0001];
  - against Deep Hedging with the belief (−0.0627): stakes is 16.6% worse, beyond the 10% allowance.
- **Regime information helps no learned agent.** Deep Hedging without it is the best of the nine (−0.0577), ahead of Deep Hedging with the true regime (−0.0601). ProtoHedge with the true regime (−0.0764) is worse than without (−0.0666).
- **Diagnosis, post hoc, no training involved:** delta hedging on the same test paths. CVaR5:

  | Delta hedge using | CVaR5 |
  |---|---|
  | true-regime volatility | −0.0529 |
  | belief-weighted volatility | −0.0539 |
  | fixed 35% | −0.0528 |
  | fixed 25% | −0.0577 |
  | fixed 15% | −0.0677 |
  | no hedge | −0.1816 |

  1. **This market gives regime knowledge almost no decision value.** A conservative fixed volatility is as good as knowing the regime for the tail objective. D2 was not calibrated for this, unlike the I1 worlds.
  2. **Every learned agent is worse than simple delta hedging.** The best learned agent equals fixed-25% delta hedging, and the ProtoHedge variants are 26–45% worse than the best analytic hedge. The learning recipe (400 epochs, 8–16 cases) is not adequate here.
- **The verdict stands as NOT MET.** Before any rerun, D2 needs two pre-registered steps:
  - a hedging learning check, where learners must reach analytic delta-hedging quality with the regime known (like A4);
  - a market calibration, where knowing the regime must be worth a stated margin over the best regime-blind analytic hedge (like I1).
  
  The choice of market is left to the researcher.

## 2026-10-22 — D2 redesign, liquidity regimes: calibration shows little decision value at realistic costs

- **Researcher's choice after D2:** liquidity (trading-cost) regimes. Code: `finance/liquidity_world.py`. The cost regime is signalled passively by a noisy quoted spread, and the tracker is the exact filter on the quotes.
- **Calibration, before any learning** (`scripts/d2_liquidity_calibration.py`, `results/d2_liquidity_calibration/`): delta hedging with a no-trade band, tuned on training paths and scored on test paths (1 bp cheap regime, 20 days, 20% volatility).

  | Expensive-regime cost | Per-regime bands over the best single band, CVaR50 | CVaR5 |
  |---|---|---|
  | 20 bp | +0.5% | −0.1% |
  | 50 bp | +2.0% | −0.8% |
  | 100 bp | +4.4% | −8.5% |

  - Bands chosen from the belief equal the oracle bands, so the spread identifies the regime well.
  - Exploration only: the value becomes material only at extreme settings, where the expensive regime calls for stopping hedging altogether. Examples: 300 bp, 60 days and 10% volatility gives +25.8% (CVaR5 +37.8%); 300 bp over 20 days gives +18.6%, but −26% in CVaR5.
- **Reading.** When regimes change only the intensity of a single continuous choice (the band width, with a flat optimum), a compromise policy loses little. Regime knowledge pays when regimes call for qualitatively different actions, which is the paper's own mechanism (the opposite-action worlds).
- **No learning comparison was run on this market.** The next market choice is the researcher's.

## 2026-10-22 — D2 redesign, correlation-sign regimes: calibration, and the market chosen before any learning

- **Researcher's choice:** cross-hedging under correlation-sign regimes (`finance/correlation_world.py`).
  - The hedger is short an at-the-money call on E, which cannot be traded, and hedges with a proxy H.
  - Calm regime: positive E–H correlation, H volatility 10%. Stressed regime: negative correlation, H volatility 20%.
  - The minimum-variance hedge flips sign with the regime, so the regimes call for opposite actions.
  - Revelation is passive (from co-movements), so SIW is stakes weighting with k ∝ σ_H².
- **Calibration** (analytic hedges, no learning, 20,000 test paths). Gain over the best regime-blind hedge, which is no hedge, as CVaR50 / CVaR5:

  | Correlations (calm, stressed) | Oracle | Stakes | Averaging | MAP |
  |---|---|---|---|---|
  | (0.6, −0.4) | +2.6 / +12.8% | +1.1 / +8.9% | +0.0 / +7.9% | −0.9 / +7.8% |
  | (0.8, −0.6) | +9.2 / +25.6% | +5.9 / +19.2% | +4.8 / +17.8% | +3.8 / +17.5% |
  | (0.9, −0.8) | +17.9 / +40.6% | +13.0 / +31.9% | +12.1 / +30.6% | +11.4 / +30.3% |

  - In every case the analytic ordering is stakes > averaging > MAP, as P1 predicts with unequal stakes, though the margins are small (1–2 points).
- **Chosen market:** (0.8, −0.6), where regime knowledge is clearly worth something at strong but plausible correlations. (0.6, −0.4) is kept as a realistic sensitivity check. No learning has been run on this market.
- **Next, before any comparison:** a hedging learning check with the regime known. The learners must reach the analytic oracle cross-hedge within a stated margin (as in A4), and the training recipe is fixed there. Then the D2 comparison is pre-registered.

## 2026-10-22 — D2 (correlation regimes) pre-registration: learning-check gate plus comparison, before any learning run

- **Protocol:** `configs/d2_corr_protocol.yaml`.
  - The market is the calibrated (0.8, −0.6) one. The nine agents are as in D2.
  - Recipe: 16 cases per regime library (32 for single libraries); the study's CVaR objective and model selection; 800 epochs, the study's budget; seeds 0–2.
- **Gate (learning check), graded first:** regime_oracle and dh_regime must reach CVaR50 within 5% of the analytic oracle cross-hedge (−0.0398) on the shared test paths. If either fails, the comparison is reported as uninterpretable and the recipe is revised.
- **Comparison, graded only if the gate passes** (the plan's three D2 criteria): stakes beats single-library ProtoHedge and averaging in CVaR5, with paired bootstrap intervals above 0, and is within 10% of Deep Hedging given the belief.
- **Note written now:** the analytic stakes-over-averaging margin is only about 1.7 points of CVaR5, so prediction 2 may fail.
- **Design choice, stated plainly:** the gate and the comparison run together to save about 1.8 hours. The gate is graded before the comparison is looked at.

## 2026-10-22 — D2 (correlation regimes) outcome: gate passed, criterion met; the combination rule barely matters, and a ProtoSAC-style single library is slightly better

- **Gate passed.** With the regime known, CVaR50 against the analytic oracle cross-hedge (−0.0398): regime_oracle −0.0409, 2.8% off; dh_regime −0.0399, 0.3% off.
- **Pre-registered success criterion: MET.** Test CVaR5:

  | Agent | CVaR5 |
  |---|---|
  | regime-aware ProtoHedge, stakes weighting | −0.1111 |
  | single-library ProtoHedge | −0.1195 |
  | regime-aware, averaging | −0.1112 |
  | Deep Hedging with the belief | −0.1119 |

  1. Stakes beats single-library ProtoHedge: +0.0084 [+0.0077, +0.0091], about 7% less tail risk.
  2. Stakes beats averaging: +0.0001 [+0.0001, +0.0002]. This is significant only because the comparison is paired over 20,000 paths; practically it is nil.
  3. Stakes is within 10% of Deep Hedging with the belief, and in fact slightly better.
- **Exploratory, not graded:**
  - MAP ties stakes (−0.0000).
  - **The single library with the belief as an extra coordinate (ProtoSAC-style) is better than regime-aware stakes:** −0.1088, difference −0.0023 [−0.0027, −0.0020].
  - Knowing the true regime would help more: ProtoHedge −0.1035, Deep Hedging −0.0956.
  - Learned belief-based agents remain behind the analytic belief-based cross-hedge (−0.111 against −0.097).
- **Reading.**
  - In a calibrated market where regime knowledge pays, the belief is what reduces tail risk: about 7% against your single-library ProtoHedge.
  - With learned libraries the combination rule matters little in this passive world, consistent with B1b.
  - The per-regime library structure itself shows no performance advantage over a single library given the belief. Here its case for the paper is interpretability (separate regime playbooks), not performance.

## 2026-10-23 — B2 (M2) pre-registration, before any B2 run

- **Protocol:** `configs/b2_protocol.yaml`. Four baselines against SIW, regime hidden, all with the B1b recipe, tape and seeds:
  - a network given (state, belief);
  - a network on the last 15 states and actions, with no tracker;
  - a ProtoSAC-style single library of 16 cases over (state, belief), with case refresh;
  - SIW's two libraries combined by a learned gate.
  
  SIW, averaging and MAP come from B1b.
- **Deviation from the plan:** the history network replaces the recurrent network the plan names. Recurrent TD3 needs sequence replay; a fixed 16-step window spans 3–5 tracker detection delays. The ProtoSAC-style library is trained with the same TD3 learner, not SAC, so it isolates the actor architecture.
- **Tuning:** the two networks get 7 configurations of (actor learning rate, width) on development worlds (dev_E1-S, dev_E1-A, dev_X-S2; seeds 5–6). The choice is the smallest worst-case REC; ties within 0.5 points go to the default. Seven is the number of configurations the prototype recipe received.
- **Success, from the plan:** in every world, SIW is at most 5 points above the best of the network-given-belief, history and gate baselines.
- **Theory-based prediction:** the single library is at least 5 points worse than SIW in AO-U. This follows from A2, where a single belief-space library with 60 ideal cases stayed at +53% in AO-U.
- **Reported in every world either way:** the single library's REC minus SIW's.
- **Rule-agent code path:** verified unchanged by the trainer generalisation (identical cost to the last digit before and after).

## 2026-10-23 — C1 (M4) pre-registration, before any C1 run

- **Protocol:** `configs/c1_protocol.yaml`.
  - The regime model (A, g_z, d_z, σ, T) is fitted from 100 exploratory episodes (uniform random actions), either supervised (least squares with labels) or unsupervised (EM, 5 starts, chosen by held-out likelihood on 50 episodes) (`filters/switching_regression.py`).
  - SIW is trained with B1b's recipe, using the fitted world for the tracker, the information weight (ν = 12 times the fitted world's κ_crit) and the stakes. The true dynamics are unchanged.
  - Key worlds, seeds 0–4. Scored against the true-model Bayes agent.
- **Success, from the plan.** All required:
  - in AO-E and AO-U, the supervised tracker keeps ≥ 90% of SIW's improvement over averaging (B1b, exact tracker), and the unsupervised one ≥ 80%;
  - EM recovers the model (g within 0.05, σ within 0.02) in ≥ 4 of 5 starts in every key world.
- **Exploratory sensitivity:** 20 fitting episodes in AO-E and AO-U, seeds 0–1.
- **Reporting detail:** fitted regimes are put in the true order (a relabelling that gives the agent no information), so that switch-detection metrics compare beliefs with the right regime. A smoke run showed swapped labels otherwise corrupt those metrics.

## 2026-10-23 — B3 (M3) pre-registration, before any B3 run

- **Protocol:** `configs/b3_protocol.yaml`. SIW-trained and averaging-trained libraries (B1b recipe), key worlds, seeds 0–1, models saved. Four measures on the shared tape:
  - exactness: the maximum gap between each action and the sum of its case contributions;
  - fidelity: each library used alone with the regime known;
  - compactness: N_eff = 1/Σ(c_i w_ik)²;
  - a trace figure around a switch in AO-E.
- **Success, from the plan.** All required:
  - reconstruction error below 1e-6;
  - SIW libraries within 10% of the oracle in every key world;
  - averaging-trained libraries at least 5 points less faithful than SIW's in AO-E and AO-U;
  - at most 3 effective cases per decision on average.
- **Expectation stated in advance:** B1b already measured library fidelity (SIW 2.1–8.9%, averaging 20–31% in AO-E and AO-U), so the two fidelity checks are expected to hold. Exactness and compactness are new.

## 2026-10-23 — B2 (M2) outcome: criterion met; the ProtoSAC-style library fails where acting reveals the regime

- **Tuning, development worlds only:**
  - network given the belief: lr 1e-4, width 64 (worst development REC +3.8%);
  - history network: lr 1e-3, width 128 (worst development REC +80.7%).
- **Pre-registered success criterion: MET.** SIW minus the best of the belief network, the history network and the gate, per world: AO-E −0.1, AO-U −0.3, XO-E −0.3, XO-U +0.2, AS-E +0.8, AS-U −0.6, XS-E −1.6, XS-U +1.9 points.
- **Theory-based prediction: MET.** The ProtoSAC-style single library is 25.1 points worse than SIW in AO-U (+27.9% against +2.7%; predicted ≥ 5). It is also 12.8 points worse in AO-E.
- **Reported either way, single library minus SIW in the other worlds:** −3.8 to +1.3 points, so comparable in the passive and same-direction worlds, consistent with D2.
- **Other baselines:**
  - the tuned network given the belief is +1.9% to +7.2% in every world, as good as SIW;
  - the learned gate over SIW's libraries is +2.0–3.0% in AO worlds but +8.3% to +14.2% in passive worlds;
  - the history network without a tracker is +12.8% to +60.9%.
- **Reading.**
  - SIW costs nothing in performance against the best black-box agent given the same belief.
  - Where the regime is revealed only by acting, the per-regime-libraries-plus-SIW design succeeds and a single belief-space library (ProtoSAC-style) fails, as the turn-off theory predicts.
  - Elsewhere the two architectures are comparable.
  - The regime tracker is essential: raw history alone falls far short.

## 2026-10-23 — C1 (M4) outcome: criterion met; the threshold-relative weight breaks in near-passive fitted worlds

- **Pre-registered success criterion: MET.**
  - In AO-E and AO-U, SIW with the fitted model keeps 99.8–100.4% (supervised) and 99.7–99.9% (unsupervised) of its improvement over averaging. REC is +2.0% to +3.0%, against +1.9% to +2.7% with the exact tracker.
  - EM recovers the model in 5 of 5 starts in every key world.
  - The fitted parameters are within about 1% of the truth from 100 exploratory episodes.
  - With only 20 episodes (exploratory), AO-E and AO-U stay at +1.6% to +3.2%.
- **Ungraded finding, diagnosed post hoc:** in XO-E and XO-U, SIW with a fitted model is +18% to +20%, against +2.8% and +5.7% with the exact tracker.
  - The cause is the information weight, not the tracker. κ = ν·κ_crit with κ_crit = 2σ²/((g₀−g₁)²ā²).
  - In a passive world the true gains are equal, and the code treats that case separately. The fitted gains differ by about 0.001, so κ_crit, and hence κ, explodes: 2.7×10⁶ to 2.1×10⁸, against about 3 in the AO worlds.
  - SIW then amplifies negligible differences in information between candidate actions and distorts its actions.
  - The tracker itself is fine: detection delays and misses match the exact tracker.
- **Consequence for the method.** The threshold-relative weight needs a cap. When actions barely change what is learned, probing has no value, and SIW should reduce to stakes weighting, as P4 says it does exactly when the gains are equal.
- **Fix, to be pre-registered before running:** cap κ at κ_max, chosen on development worlds that include near-passive fitted variants. Then rerun C1 in the passive key worlds (C1b), with the AO worlds as a check that nothing else changes. C1's verdict stands as recorded.

## 2026-10-23 — C1b pre-registration (cap on the information weight), before any C1b run

- **Protocol:** `configs/c1b_protocol.yaml`. The rule becomes κ = min(ν·κ_crit(fitted world), κ_max), with ν = 12.
- **Choosing the cap:** κ_max is chosen from {3, 10, 30, 100, 1000, none} on development worlds only (E1-S, E1-A, E1-M, X-S2, X-O2), with ideal libraries and models fitted as in C1. The choice is the smallest worst-case REC; ties within 0.1 points go to the largest cap.
- **Rerun:** C1's learning runs in XO-E and XO-U, both trackers, seeds 0–4. AO-E and AO-U are unchanged by construction (κ ≈ 3).
- **Prediction:** with the cap, SIW with a fitted model is within 3 points of SIW with the exact tracker in XO-E and XO-U, for both trackers.

## 2026-10-23 — B3 (M3) outcome: not met by 0.1 points; exact, compact explanations; averaging distorts its libraries

- **Pre-registered success criterion: NOT MET.** One of four checks fails narrowly.
  - **Exactness, passes:** every action equals the sum of its case contributions to 2.4×10⁻⁷.
  - **Fidelity of SIW's libraries, fails:** AO-E +1.9%, AO-U +2.2% and XO-E +5.0% are within the 10% bar, but XO-U is +10.1%. XO-U is the passive, unequal-stakes world where learning precision was already weakest (A4b +4.9%, B1b fidelity +8.9%).
  - **Averaging distorts its libraries, passes:** averaging-trained libraries are 18.2 points (AO-E) and 26.3 points (AO-U) less faithful than SIW's. They are 20–29% off the oracle, because averaging needs distorted libraries to gather information, as predicted.
  - **Compactness, passes:** 2.1–2.6 effective cases per decision, with 87–100% of decisions using at most 3 cases.
- **Trace figure** (`results/b3/trace_AO-E.png`): after a switch, the belief and SIW's weight move to the new regime's library within about 4 steps, and each action is carried by one or two identifiable real cases.
- **The verdict stands as NOT MET**, with the margin stated.

## 2026-10-23 — C1b outcome: the cap fixes the near-passive failure; criterion met

- **Cap selection, development worlds with ideal libraries and fitted models.**
  - With no cap, the passive development worlds fail: dev_X-O2 +108%, dev_X-S2 +16.6%.
  - Every cap from 3 to 1000 gives a worst case of +2.3%, set by dev_E1-S, which no cap affects.
  - The tie rule picks the largest: **κ_max = 1000**.
- **Rerun, pre-registered success criterion: MET.** SIW with a fitted model and the capped weight, against the exact tracker (B1b), with C1's uncapped result in brackets:

  | World | Supervised | Unsupervised | Exact tracker |
  |---|---|---|---|
  | XO-E | +2.8% (C1: +19.5%) | +2.3% (C1: +19.7%) | +2.8% |
  | XO-U | +4.1% (C1: +18.3%) | +4.0% (C1: +18.2%) | +5.7% |

- **The SIW rule is now** κ = min(ν·κ_crit, 1000), with ν = 12, for all later stages. In every earlier run with the exact tracker, κ was at most about 14, so those runs are unchanged by the cap.

## 2026-10-24 — D3 (real data) design check: correlation regimes in a SPY/TLT cross-hedge

- **Researcher's choice:** a real-data test of the correlation-sign mechanism, using the 2022 stock–bond correlation flip.
  - Data: CRSP daily prices, read locally; only aggregates are committed.
  - The SPY–TLT correlation is −0.41 in 2005–2018 and −0.41 in 2019–2021, but +0.09 in 2022–2024.
  - The 63-day correlation is positive on 13% of training days and 59% of test days.
- **What an HMM fitted on 2005–2018 tracks** (`MultiGaussianHMM`).
  - The standard 2-state model splits by volatility: correlations −0.48 when volatile and −0.29 when calm, both negative. In 2022 it mostly reports the volatile regime, the wrong reading for the hedge. Three states give the same picture.
  - A correlation-only model, whose states share variances, finds −0.48 and −0.01. Its belief in the near-zero regime rises from at most 0.25 in every earlier year to 0.56, 0.48 and 0.36 in 2022–2024. So it detects the shift out of sample.
  - This is the real-data form of C2: fitting by likelihood finds the regimes that explain the data (volatility), not the one that matters for the decision (correlation sign).
- **Analytic calibration** (`scripts/d3_calibration.py`, `results/d3_calibration/`). A short at-the-money 20-day SPY call hedged with TLT, using the minimum-variance cross-hedge with causal estimates.
  - Not hedging beats the regime-blind cross-hedge in every period: CVaR5 +9.8% (train), +5.7% (validation), +16.3% (test). With |ρ| ≈ 0.4 the TLT hedge removes little variance and adds tail losses when bonds rally in crises. Even the look-ahead correlation hurts, because minimum variance is not minimum tail risk for an option.
  - Test 2022–2024, CVaR5 against the regime-blind hedge:

    | Correlation used | CVaR5 change |
    |---|---|
    | volatility HMM | −1.4% |
    | correlation-only HMM | +8.2% |
    | trailing 63-day correlation | +22.3% (also beats no hedge) |
    | no hedge | +16.3% |

- **Reading.** The correlation regime signal is real and detectable out of sample. But TLT is too weak a hedge for an SPY option, so regime-aware gains here would mostly come from hedging less. No learning comparison was run on this design. The next real-data design is the researcher's choice.

## 2026-10-24 — D3 (plan's design) calibration plan: volatility regimes on the option panel, before computing it

- **Researcher's choice after the SPY/TLT check:** the plan's D3 design.
  - Each real option is hedged with its own underlying, on the study's ten-underlying panel (`NEW_PANEL_DECISION_V2`).
  - Volatility regimes come from A5's model: per underlying, a 2-state Gaussian HMM on CRSP daily log returns, fitted on 2005–2018, with the causal filter. The belief at a decision step uses returns up to and including that day.
- **What the trained hedgers do** (SPY, seed 1234, validation 2019–2021; the study's saved models):
  - Both trade almost only the spot; mean absolute listed-call position is 0.007 (Deep Hedging) and 0.036 (ProtoHedge), because option trades cost about 10% of the option's price.
  - Deep Hedging holds +1 spot almost always: it sits at the position bound and chases drift. Validation CVaR5 is −0.149.
  - ProtoHedge tracks the listed call's delta (correlation 0.84), with validation CVaR5 −0.064.
  - So the real decision is how much spot to hold, and regime knowledge has to pay through that choice.
- **Calibration** (`scripts/d3_option_calibration.py`; train and validation only, the test period is not touched).
  - Hedges, spot only, on the study's accounting: inventory P&L, costs, position bounds ±1, prices normalised by the initial spot.
  - The scaled delta hedge holds clip(β·Δ) spot, where Δ is the listed call's delta (the study's `spot_delta` baseline is β = 1).
  - Regime-blind: one β. Regime-conditioned: β_calm and β_volatile, applied by the MAP regime at each step (primary), or blended by the belief (averaging, or stakes with k ∝ σ_i² from the HMM).
  - β values are chosen by grid search on training episodes (β from 0 to 1.5 in steps of 0.025). The primary fit uses the agents' training objective, CVaR50; a secondary fit uses CVaR5.
  - Robustness: a minimum-variance linear hedge in (Δ, Δ·time left, 1), fitted by least squares on training episodes, blind against regime-interacted.
  - In-sample ceiling: both hedges refitted on validation itself.
- **Primary quantity.** V = pooled relative validation CVaR5 change of the MAP-conditioned hedge over the blind one. Both are CVaR50-fitted, on European calls, and pooled as the mean over the ten underlyings. The interval is a paired circular block bootstrap over validation episodes in time order (block 20, 2000 replicates), with block starts shared across underlyings as in A5.
- **Decision rule.**
  - If V ≥ +2% and its interval excludes 0, regime knowledge has material decision value. D3 then predicts that regime-aware ProtoHedge has less tail risk than single-library ProtoHedge.
  - Otherwise the value is small. D3 still runs, since the plan requires a real-data result, but its pre-registered hypothesis becomes non-inferiority to single-library ProtoHedge, plus regime playbooks; no tail improvement is predicted.
- **Committed outputs:** aggregates only (`results/d3_option_calibration/`).

## 2026-10-24 — D3 calibration outcome: the volatility regime has no out-of-sample decision value for spot hedging

- **Setup checks.**
  - The delta hedge reproduces the study's validation mean offsets to within 5e-10 on all 20 underlying–liability pairs.
  - The volatile regime covers 15–34% of training decision steps and 16–45% of validation steps.
  - The stakes ratio σ²_vol/σ²_calm ranges from 3.5 to 17.5 (median 6.5).
- **What training data say.** CVaR50 fits on 2005–2018 hedge less in the volatile regime on every underlying, for both liabilities. For European calls the median β is 0.91 when calm and 0.54 when volatile; SPY has 0.90 and 0.50.
- **Pre-registered primary quantity: V = −7.7% [−16.0%, −2.8%].** Only 2/10 underlyings improve. By the rule, the decision value is **small**; in fact conditioning on the regime hurts out of sample.
- **Validation CVaR5 change of the regime-conditioned hedge over its blind counterpart** (pooled, 95% interval):

  | Fit | European calls | Asian calls |
  |---|---|---|
  | CVaR50, MAP (primary) | −7.7% [−16.0, −2.8] | −6.5% [−9.4, −1.9] |
  | CVaR50, averaging | −10.1% [−17.3, −4.2] | −6.9% [−9.9, −2.1] |
  | CVaR50, stakes | −9.1% [−16.5, −3.8] | −7.0% [−9.7, −3.0] |
  | CVaR5, MAP | −0.7% [−3.5, +1.8] | +0.6% [−0.8, +2.0] |
  | minimum-variance linear, MAP | −3.6% [−5.4, −0.6] | +0.1% [−1.3, +1.7] |
  | in-sample ceiling (refit on validation) | +2.5% [−1.1, +6.3] | −5.4% [−15.0, +5.4] |

- **Context.** Even without regimes, the CVaR50-fitted hedge ratio loses to the plain delta hedge on validation (European −10.7% [−16.4, −5.4]). The delta hedge itself removes 42% of the unhedged CVaR5.
- **Reading.**
  - For the spot hedges these agents actually use, knowing the volatility regime buys nothing out of sample. A perfect-hindsight refit within this family gains at most a few percent.
  - Fitting regime-specific ratios to the agents' objective learns the training period's sell-off drift ("hedge less when volatile"). That loses in 2019–2021, when the volatile 2020 period ended in a sharp rally.
  - This matches the D2 liquidity finding: when regimes only shift the intensity of one continuous choice, a compromise policy loses little. Here, moreover, the regime-specific optimum does not carry over across periods.
- **Decision (pre-registered rule):** D3 runs with the non-inferiority hypothesis (next entry).

## 2026-10-24 — D3 pre-registration, before any D3 learning run

- **Protocol:** `configs/d3_protocol.yaml`; code `scripts/run_d3_option_panel.py`, `src/protorl/finance/option_panel.py`.
  - European calls, ten underlyings, the study's splits, world and training protocol (800 epochs, CVaR50, penalised validation-loss checkpoint), and the study's seeds (1234, 2345, 3456).
  - One fixed case configuration for all prototype arms, with no tuning: delta-hedge states, 10 cases per library, weighted similarity.
- **Arms:**

  | Arm | What it is |
  |---|---|
  | regime_stakes | regime libraries combined by stakes weights (SIW here) |
  | regime_avg | regime libraries combined by averaging |
  | proto_single | single-library ProtoHedge, the study's configuration |
  | proto_belief | single library with the belief as a case coordinate |
  | dh_none | Deep Hedging without the belief |
  | dh_belief | Deep Hedging with the belief |

  Analytic references: the delta hedge and no hedge.
- **Gate, graded first.** proto_single's validation CVaR5 must be within 10% (mean relative difference over underlyings) of the study's saved models with the same configuration. If it fails, the comparison is reported as not graded.
- **Predictions** (pooled relative test CVaR5 change, seed-averaged; paired circular block bootstrap, block 20):
  - H1: regime_stakes is non-inferior to proto_single (lower bound above −5%).
  - H2: regime_stakes is at least as good as dh_none and as dh_belief (estimate ≥ 0).
- **Exploratory:**
  - comparisons against averaging, proto_belief and the delta hedge;
  - whether the belief helps Deep Hedging;
  - volatile-start and calm-start episodes, CVaR50 and the mean;
  - spot hedge ratios by regime (the playbooks).
- **Expectation, written now.** The calibration suggests regime libraries trained on CVaR50 may learn to hedge less when volatile, so H1 may fail. H2 against dh_none is likely to pass, because the study's Deep Hedging sits at the position bound and chases drift. Against dh_belief it is open.
- **Test period:** 2022–2024 is used once, by this run.
- **Compute:** about 47 worker-hours (smoke-timed). It runs with 6 workers on AC power under caffeinate and is resumable.
- **Data policy:** per-episode outputs and models stay in `~/deephedging/.deephedging_real_runs/protorl_d3`; only aggregates go to `results/d3/`.

## 2026-10-24 — D3 first launch stopped: the study scored its models with a different time-left scale than it trained them (amendment)

- **What the early gate check found.** I had put single-library ProtoHedge first in the job order so the reproduction gate could be checked early. On seed 1234, its validation CVaR5 was 12.7% worse on average than the study's recorded values; SPY was −45%, XLK −31% and NVDA −27%.
- **Cause.** The study builds its training and checkpoint-selection worlds through its runner's merged default config, which sets dt = 0.02. It scores the saved models with `evaluate_gym`, in worlds built directly from the class default dt = 1/252.
  - dt only scales the time-left feature, so P&L and costs are unaffected.
  - The scored models therefore saw time left in [0.004, 0.079], against [0.02, 0.40] in training.
  - ProtoHedge's similarity puts weight 5 on time left, so at scoring time every state matches its near-expiry cases.
- **Evidence** (validation, seed 1234, ten underlyings; `spot_delta`, k = 10, weighted; no test data used):
  - Scored in their own training world, the study's ProtoHedge models have 7.9% more tail risk (CVaR5) on average than reported. SPY goes from −0.064 reported to −0.108 consistent.
  - Deep Hedging is unaffected (−0.3%), because it sits at the position bound and barely uses time left.
  - Against the consistent scores, this re-implementation differs by −1.2%, and XLE and XLK match to four decimals. So the re-implementation was right; the gate compared it with mismatched scores.
- **Amendment** (`configs/d3_protocol.yaml`, `amendment_2026_10_24`):
  - Every D3 world uses dt = 0.02, the study's training value, for training, checkpoint selection and scoring.
  - The gate compares proto_single with the study's saved models scored in that world, with the same 10% tolerance.
  - The progress log shows validation results only.
  - Arms, configuration, seeds, H1, H2, margins and inference are unchanged.
  - The stopped run is kept outside the repository and is not used. It had printed seed-1234 test CVaR5 for proto_single, but no regime-arm or comparison result existed.
- **Consequences beyond D3, for the researcher.**
  - The empirical ProtoHedge study's reported real-data numbers carry this mismatch for ProtoHedge. So does A5, which used its per-episode test outcomes; its tail-edge-by-regime result needs re-scoring.
  - The size on test is not measured yet. To keep D3's test period clean, re-scoring the study's test outcomes and rerunning A5 are deferred until D3 is graded, unless the researcher asks sooner.

## 2026-10-24 — Audit of the empirical study's scoring: plan, before computing it

- **Why.** The D3 gate check showed that the study scores its saved models with a time-left feature 5 times smaller than in training (previous entry). This audit measures how much that changes the study's reported results. It is by-product work for the researcher's empirical paper and A5, not a test of ProtoRL.
- **Steps** (`scripts/audit_study_scoring.py`):
  1. *Validation, now.* Every saved model (16 ProtoHedge configurations and Deep Hedging, 3 seeds, 10 underlyings, European and Asian calls) is scored twice: as the study did (dt = 1/252, which must reproduce its recorded metrics) and consistently (dt = 0.02, its training world).
  2. *Validation, now.* The study's own validation-only selection (`select_proto_configs_from_validation`, with its bound-occupancy screen of 0.5) is rerun on the consistent scores.
  3. *Test, only after D3 is graded* (D3's single-library arm is one of the study's configurations): the selected models and Deep Hedging are scored on test. The paper's pooled table is recomputed with the study's own `paired_panel_seed_circular_block_bootstrap` (block 20, 2000 replicates, seed 20260828). As reported, it must reproduce the paper.
  4. *After D3.* A5 is rerun on the consistent test outcomes, with A5's pre-registered protocol unchanged.
- **Corrected result** = consistent scoring with the consistent selection, i.e. the study's protocol without the mismatch. Consistent scoring of the originally selected models is also reported.
- **Data policy:** per-episode outputs stay outside the repository; `results/study_audit/` holds aggregates only.

## 2026-10-24 — Study scoring audit, validation part: outcome

- **Reproduction.** Scored as the study did, every saved model reproduces its recorded validation CVaR5 (to 1.3e-5), and the study's selection function reproduces all 40 of its choices. The audit pipeline is therefore exact.
- **Consistent scoring** (the training world, dt = 0.02) changes validation tail risk (CVaR5) as follows:

  | Liability | ProtoHedge, mean (median) | Share of ProtoHedge fits worse than reported | Deep Hedging, mean (median) |
  |---|---|---|---|
  | European calls | −7.5% (−5.3%) | 63% | −0.8% (0.0%) |
  | Asian calls | +18.0% (+18.8%) | 18% | +5.4% (+0.1%) |

  - So the mismatch flattered European ProtoHedge and penalised Asian ProtoHedge. A near-expiry reading of the state means opposite things for the two payoffs.
- **Selection.** Rerun on consistent scores, the validation-only selection picks a different configuration for 8 of 10 underlyings, in every liability × objective cell.
- **Validation analogue of the paper's headline.** Selected ProtoHedge minus Deep Hedging in CVaR5; the mean over underlyings of seed-averaged differences:

  | Selection | As reported | Consistent, same models | Consistent, re-selected |
  |---|---|---|---|
  | European, CVaR-selected | +0.0158 | −0.0126 | +0.0024 |
  | European, mean-selected | −0.0070 | −0.0264 | −0.0193 |
  | Asian, CVaR-selected | −0.0066 | −0.0075 | +0.0030 |
  | Asian, mean-selected | −0.0226 | −0.0153 | −0.0103 |

  - Validation is where selection happens, so these are not the paper's test claims. The test part runs after D3 is graded.

## 2026-10-24 — C2 (M5) pre-registration: choosing the number of regimes by fit or by return, before any C2 run

- **Code first.** Worlds, the exact filter, both DPs, the regime-known controllers and SIW's information term now accept one noise level per regime. The switching regression fits per-regime noise and one-regime models, and scores the number of regimes by BIC. Scalar-noise outputs are bitwise unchanged (commit e6b473c), and tests cover the new cases.
- **Scope, stated plainly.** SIW's combination and the Bayes reference exist for two regimes only. So every world has two true regimes and the candidates are one or two regimes. The plan's "nuisance regimes" become two regimes that need the same action, so one regime suffices for the decision.
- **Protocol:** `configs/c2_protocol.yaml`. The worlds are built from AO-E:

  | World | Regimes | Data | Decision-relevant regimes |
  |---|---|---|---|
  | nuisance | equal gains (0.35); noise 0.10 and 0.30 | exploratory | 1 |
  | hard | AO-E's opposite gains | a cautious policy, actions on ±0.14 | 2 |
  | control | AO-E's opposite gains | exploratory | 2 |

  - Data: C1's budget, five data seeds.
  - Agents: ideal libraries of each fitted model, its exact filter, and SIW with C1b's capped weight.
  - Fit picks the lower BIC. Return picks the smallest number of regimes within 1% of the best validation cost.
  - Choices are scored on the shared test tape against the true-model Bayes agent.
- **Hard-world calibration, fit statistics only** (`results/c2_calibration/`, seeds 101–106; no returns computed). At c = 0.14, BIC merges the regimes in 6/6 calibration seeds while the two-regime fit recovers opposite gains in 6/6 (mean −0.46 and +0.37).
  - For c ≤ 0.08 the two-regime fit itself fails, so no criterion could keep the regimes.
  - For c ≥ 0.2, BIC keeps them.
- **Predictions** (plan C2, all required):
  - Nuisance: return picks 1 regime in ≥ 4/5 seeds, with mean test REC within 1 point of the fit choice's or better.
  - Hard: return picks 2 in ≥ 4/5 seeds and beats the fit choice by ≥ 5 points of REC. The premise, that fit picks 1 in ≥ 4/5 seeds, is reported but not graded; if it fails, the hard world is uninformative.
  - Control: both criteria pick 2 regimes in ≥ 4/5 seeds.
- **Smoke run** (one seed, 10 fitting episodes, 100 test episodes), after the protocol was written: the pipeline runs, and the picks go the expected way in all three worlds.
  - It also showed that a one-regime model of AO-E is catastrophic (REC near +5,000%). The merged fit has a near-zero gain, so its certainty-equivalent controller acts aggressively, and it destabilises the state in the regime where actions work the other way.
  - This is worse than averaging the regimes' actions, which gives no control. The protocol is unchanged.

## 2026-10-24 — C2 (M5) outcome: criterion met; choosing by return merges nuisance regimes and keeps relevant ones that fit merges

- **Pre-registered success: met.** Every check holds in 5/5 data seeds:

  | World | BIC picks | Return picks | Test REC, fit's choice | Test REC, return's choice |
  |---|---|---|---|---|
  | nuisance | 2 regimes | 1 regime | −0.05% | −0.05% |
  | hard | 1 (premise holds) | 2 | +3,498% | +23% |
  | control | 2 | 2 | +1.5% | +1.5% |

- **Nuisance.** The noise-only regimes are statistically strong: BIC favours two regimes by about 7,500, and the fit recovers noise levels (0.10, 0.30) with equal gains. Yet the one-regime agent does exactly as well, because the noise level does not change the action. Choosing by return halves the library at no cost.
- **Hard.** From cautious data the two-regime fits recover opposite gains, but imprecisely (−0.41 to −0.67 and +0.25 to +0.46). That costs 5–57% REC, 23% on average.
  - The one-regime fit has a near-zero gain, and its certainty-equivalent controller destabilises the state.
- **Exploratory: held-out log-likelihood as the fit criterion keeps two regimes in all 15 world-seeds, the nuisance world included.**
  - BIC merges the hard world's regimes because of its penalty, not because of decision relevance.
  - Only the return criterion separates nuisance structure from decision-relevant structure.
- **Reading.** For decisions, a regime is a distinction that changes the best action; fit criteria count statistical distinctions. The real-data D3 checks are the empirical counterpart:
  - the volatility regimes a fit finds carry no out-of-sample decision value for spot hedging;
  - the decision-relevant stock–bond correlation regime is not what a likelihood fit of returns finds.
- **Limits.**
  - Only two regimes are covered.
  - Libraries are ideal (no TD3 learning).
  - The return criterion needs a simulator or off-policy evaluation.
  - The hard world was constructed, using fit statistics only, so that fit discards the regimes.

## 2026-10-24 — D1 (M6) pre-registration: inventory with demand regimes; SIW's curvature and regret stakes, before any D1 run

- **Why two stakes rules (researcher's choice).** A one-period newsvendor analysis shows the problem. With two Normal-demand regimes, N(5, 1.5) and N(10, 3), the Bayes order is a quantile of the demand mixture.
  - SIW's curvature stakes weight the low-demand regime twice as much (k ∝ (p + h) f(S)), which pulls the order down.
  - Averaged over beliefs, at shortage/holding cost ratios of 3 and 9, curvature stakes lose 6.7% and 26.3% to Bayes, against 1.5% and 10.2% for averaging.
  - **Regret stakes** fix this: they choose the combination minimising the belief-weighted regret Σ b_i [G_i(a) − G_i(μ_i)]. In LQ worlds, where every G_i is quadratic, this is identical to curvature stakes. Here it is the mixture newsvendor order, and it is still an exact combination of the two proposals.
  - So D1 tests SIW's general (regret) form against the plan's criterion, and the curvature form's scope.
- **Code** (`src/protorl/envs/inventory.py`, `references/inventory_dp.py`, `actors/inventory_rules.py`; tests in `tests/test_inventory.py`):
  - periodic review, zero lead time, backorders;
  - an exact regime-known DP and an exact Bayes DP over (position, belief), both on the post-order level, with exact expected period costs and a fine normal rule for continuation values.
  - The tests check that the levels match newsvendor quantiles without switching, that curvatures equal (p + h) f(S), and that the one-period regret order equals the Bayes order.
- **Calibration** (`results/d1_calibration/`, tape seed 31, no rules evaluated). Knowing the regime is worth 55–70% of the oracle's cost. The Bayes agent sits 16–30% above the oracle at persistence 0.95. Refining the Bayes grid moves its value by at most 0.03%.
- **Protocol:** `configs/d1_protocol.yaml`.
  - Worlds: the demand regimes above, persistence 0.95, h = 1, and p = 9 (asymmetric), 3 (moderate) or 1 (symmetric).
  - Rules: averaging, MAP, curvature stakes and regret stakes, all on ideal libraries with the exact belief.
  - Scored against the Bayes DP on the shared test tape (seed 10001, N = 4000).
- **Predictions:**
  - Plan D1, for the regret form: in every world, regret beats averaging and MAP (paired 95% interval below 0) and is within 10% of Bayes.
  - Scope: in the asymmetric world, curvature stakes cost more than averaging (interval above 0).
- **Smoke run** (200 episodes, written after the protocol): the pipeline works and the direction matches both predictions.

## 2026-10-24 — D1 (M6) outcome: criterion met for SIW's regret form; the curvature form fails with asymmetric costs, as predicted

- **Pre-registered success: met.** SIW's regret form is within 0.06% of the Bayes DP in all three worlds. It beats averaging by 0.5–2.0% and MAP by 1.9–4.0%, every paired interval below 0.
- **Scope prediction: confirmed.** With shortages at 9 times holding, curvature stakes cost 4.6% [4.4, 4.8] more than averaging. Exploratory: +1.6% at a ratio of 3, but −0.4% (better than averaging) with symmetric costs, exactly as the one-period analysis predicted.
- **Excess cost over Bayes (REC):**

  | World | regret | curvature | averaging | MAP | oracle |
  |---|---|---|---|---|---|
  | asymmetric (p = 9) | +0.06% | +6.78% | +2.08% | +4.23% | −23.4% |
  | moderate (p = 3) | +0.05% | +2.11% | +0.54% | +1.93% | −18.1% |
  | symmetric (p = 1) | −0.01% | +0.43% | +0.79% | +2.61% | −14.2% |

- **Reading.**
  - In a second problem family with non-quadratic costs, SIW's stakes term is near-Bayes in its general form, with every action still an exact combination of the regimes' proposals.
  - Its quadratic form, exact for LQ (where all earlier results stand unchanged), is a local approximation. It misleads when costs are strongly asymmetric, because the Bayes action is then governed by the regimes' tail costs, not by their curvature at the optimum.
  - The rule matters only while the belief is uncertain, so the gaps are a few percent, whereas knowing the regime is worth 14–23%.
- **Practical limit.** Regret stakes need each regime's cost model near the operating range. With learned libraries that means per-regime critics, which were unstable in B1. Curvature is cheaper but needs the costs to be near-quadratic.

## 2026-10-24 — E2 (L5) pre-registration: confirmation on fresh seeds and a new tape, before any E2 run

- **Researcher's choice:** run the confirmation now, overnight after D3, with E1's cheap robustness checks alongside. The published numbers will be the confirmation numbers.
- **What changes:** only seeds and tapes.
  - The evaluation tape seed is 20026 instead of 10001, for every SwitchingLQ experiment and for C2 and D1's test tapes.
  - Training seeds become 100+ (development 0+), and data seeds are new (C1: fit 107, validation 108, EM 100; C2: data 111–115, validation tape 20201).
  - D2's path seeds become 201–203 (development 101–103), and its analytic oracle is recomputed on the new test paths.
  - Copies of the protocols with only these changes: `configs/e2/`.
- **What stays frozen:** every setting. Choices tuned in development are read from the development results, not re-tuned:
  - I2's information weight (`results/i2/lambda_choice.json`);
  - B2's network settings (`results/b2/tuning_choice.json`);
  - C1b's cap κ_max = 1000;
  - B1b's ν = 12, which was already frozen.
- **Mechanism.** `protorl.utils.confirm` gives every script one switch, PROTORL_EVAL_SEED and PROTORL_RESULTS, set by `scripts/run_e2_confirmation.py`.
  - The defaults reproduce development exactly. A tiny-settings plumbing test of every script in confirmation mode is run before launch.
- **Experiments and order:** I2 → B1b → B2 → C1 → C1b → B3 → C2 → D1 → D2. Later experiments read earlier ones' outputs, as in development.
  - C1 covers AO-E and AO-U, where the cap never binds, so it is the final recipe. C1b covers XO-E and XO-U with the frozen cap. Together they are the final recipe in all four key worlds.
  - D3 is not repeated: its real test period can be used only once.
- **What counts as confirmed:** each experiment's own pre-registered criterion, re-graded on the confirmation run (`results/e2/SUMMARY.md` places it beside the development verdict).
  - A verdict that flips is reported as such; the paper reports confirmation numbers.
  - Development verdicts: I2 success, B1b not met, B2 met, C1 met, C1b met, B3 not met (by 0.1 points), C2 met, D1 met, D2 met.
- **Compute:** about 14–17 hours on 6 workers, AC-gated and resumable per experiment.

## 2026-10-24 — E1 (L4), cheap part, pre-registration: robustness with ideal libraries, before running it

- **Code:** `scripts/run_e1_robustness.py`. Ideal libraries throughout, so these checks isolate the combination rule. Learned-library sensitivity (cases per library, temperature) is left for later.
- **Frozen agents under shifted conditions.**
  - Libraries, tracker and information weight are built for the nominal world (AO-E, AO-U, XO-U) and act in a shifted one:
    - persistence 0.95 or 0.995 instead of 0.98, i.e. misspecified switching probabilities;
    - noise ×0.5 or ×2;
    - action gains ×0.8 or ×1.2 (unseen parameters).
  - Scored against the shifted world's own Bayes agent.
  - Prediction: SIW stays below averaging under every shift in AO-E and AO-U (12 cases), i.e. the rule ordering survives misspecification.
- **Information-weight sensitivity.** SIW with ν ∈ {3, 6, 12, 24, 48} (κ = ν κ_crit) in the eight benchmark worlds, against I2's Bayes runs.
  - Prediction: for every ν from 6 to 24, the worst-case REC is within 5 points of the chosen ν = 12's.
- **Compute cost:** wall time per decision of each rule.
- **Not in this part:** the probe limitation (SIW cannot create an action no library proposes). It needs a world with time-varying stakes, which the LQ family does not have; it stays a stated limitation, or becomes an analytic example in the theory note.

## 2026-10-24 — Theory: why a hidden regime is not just another state coordinate (P7–P10), with numerical checks

- **Researcher's request:** a theoretical foundation for how a hidden regime differs from an extra state dimension. The new section in `docs/theory/propositions.pdf` is checked by `scripts/check_state_theory.py` (`results/state_theory/`).
- **P7 (sufficiency, dual effect).**
  - (state, belief) is a sufficient statistic, so the belief, not the regime, is the right extra coordinate.
  - Acting on a point estimate is MAP.
  - The next belief depends on the action exactly when gains differ.
- **P8 (continuity).**
  - Every policy that is continuous in the belief has a turn-off belief, where it acts with zero and learns nothing. This covers averaging, stakes, QMDP, case-based policies and smooth networks.
  - In a mirror world, the Bayes policy jumps at a 50/50 belief. Check: in AO-E the Bayes action flips from +0.70 to −0.70 at x = 0.5, and from +1.00 to −1.00 at x = 1, between beliefs 0.48 and 0.52 (refined grid).
- **P9 (case-based policies over the augmented state).** With cases at confident beliefs, the policy is a logistic blend of two vertex policies with a fixed shape, ranging from averaging (wide similarity) to MAP (narrow). With mirror-symmetric cases it is exactly trapped.

  | Policy | AO-E | AO-U |
  |---|---|---|
  | vertex-case kernel, similarity width 1 | +236% (= no control, every episode) | +308% |
  | vertex-case kernel, width 0.15 | +174% | +25% |
  | vertex-case kernel, width 0.05 | +159% | +22% |
  | kernel with Bayes-labelled cases at all beliefs | +17% | +87% (interpolating between opposite Bayes actions creates new turn-off beliefs) |
  | MAP | +0.9% | +15% |
  | per-regime libraries + SIW | +1.1% | +2.2% |

- **P10 (regret stakes).** SIW's stakes term in general is belief-weighted regret minimisation. It equals the curvature form for quadratic costs; the newsvendor counterexample is checked by D1.
- **A claim that failed, reported as such.** I expected uncertain beliefs to be rare. The measured share of steps with p ∈ (0.1, 0.9) under SIW is 13–15% in AO, 19–26% in XO, 41% in XS and 77–89% in AS.
  - A Wald-identity formula ranks the worlds correctly but falls short by 1.1–4.2×, because of noise excursions.
  - It is kept only as a remark. The data-scarcity argument holds only where identification is fast, and sample efficiency is left to experiments.
- **Reading.** For black-box networks the belief suffices (B2's network matched SIW). For case-based, interpretable policies it does not. Per-regime libraries plus a decision rule that can jump are the case-based structure consistent with the Bayes policy.

## 2026-10-24 — X1 pre-registration: Pendulum with a hidden, switching actuator (nonlinear benchmark), before any X1 run

- **Why (researcher's request for larger benchmarks).** Gymnasium's Pendulum swing-up with a hidden actuator regime that switches (stay 0.98, about 4 switches per 200-step episode). It has process noise σ = 0.2 on the angular velocity and no speed clip, so the regime tracker is an exact filter.
  - P-E: gains (1, −1). The polarity flips, which makes it an exact mirror world.
  - P-U: gains (1, −0.5). The reversed actuator is half as strong, so the stakes are unequal.
  - Code: `src/protorl/benchmarks/pendulum_switch.py`, `src/protorl/agents/td3_vec.py`, `scripts/run_x1_pendulum.py`. Protocol: `configs/x1_protocol.yaml`.
- **Development (seeds 100–101, regime known, 100k steps).** A network reaches discounted cost 123.
  - Case libraries with similarity on raw observations fail: 16 cases 512, 32 cases 362, 64 cases 241 (no control ≈ 525).
  - Cases compared in a learned projection (ProtoHedge-style; the cases stay real states and actions stay exact sums of case actions) match the network: 16 cases 122, 32 cases 123–124.
  - So: projected case libraries with 16 cases per regime, temperature 1, and case refresh at 25/50/75% of training.
- **Agents.** Every learner is the same TD3 with one update per transition.
  - Per-regime case libraries, each trained 100k steps with its regime known, are combined under the hidden regime through the exact belief by SIW, averaging and MAP; the oracle uses the true regime. SIW's stakes are the next-step cost curvature 0.1 g² + 0.001, and its information term is the LQ-equivalent world's, with κ = 12 κ_crit.
  - End-to-end learners trained 200k steps (twice a library's budget) under the hidden regime:
    - a network on (observation, belief);
    - a ProtoSAC-style library of 32 projected cases on (observation, belief);
    - a network on the last 8 observations and torques, with no tracker.
  - Seeds 0–4; shared evaluation tape (seed 30001, 1000 episodes).
- **Gate.** The projected case library, regime known, must be within 10% of a regime-known network for every gain.
- **Predictions** (relative cost difference averaged over seeds, 95% t-interval across seeds):
  1. Averaging is trapped in P-E: its cost is at least 90% of no control's.
  2. SIW beats the ProtoSAC-style single library in both worlds (interval below 0).
  3. SIW beats averaging in both worlds.
  4. SIW is within 15% of the oracle in both worlds.
  5. In P-U, SIW beats MAP.
  - Exploratory: SIW against the belief network and the history network.
- **Expectation, written now.** The black-box network on (observation, belief) may match or beat SIW, as in B2. The theory (P8–P9) predicts that the single library, which is continuous in the belief even with a learned projection, keeps turn-off beliefs. Whether they trap it is the test.

## 2026-10-24 — D3 outcome: not met; regime-aware ProtoHedge is slightly worse than single-library ProtoHedge on real options

- **Gate: passed.** proto_single reproduces the study's saved models scored in their training world: mean +0.0% on validation, every underlying within 10%.
- **H1: not met.** Regime-aware ProtoHedge against single-library ProtoHedge in test CVaR5: −3.8% [−8.4%, −0.2%]. The lower bound is below the −5% margin, and 3/10 underlyings improve.
  - The loss sits in calm-start episodes, −10.5% [−15.8, −5.0]; volatile starts are −1.1% (neutral). This is the calibration's warning come true: regime libraries trained on CVaR50 learn the training years' "hedge less when volatile" drift.
- **H2: met** (estimates ≥ 0, intervals include 0): +7.9% against Deep Hedging and +5.9% against Deep Hedging with the belief.
- **Exploratory.**
  - Stakes against averaging: +1.1% in CVaR5, and +2.2% [+0.4, +4.0] in CVaR50.
  - The belief helps Deep Hedging in its training objective: CVaR50 +5.8% [+2.5, +8.5], CVaR5 +2.1% (not significant).
  - proto_belief against proto_single: −2.3% (not significant).
- **The larger finding.** Scored consistently, every learned hedger has far fatter test tails than the plain delta hedge: CVaR5 −0.104 (ProtoHedge), −0.106 (regime-aware) and −0.109/−0.115 (Deep Hedging), against −0.071 for delta. In CVaR50, their training objective, they match it (about −0.040).
- **Reading.** On real options, the volatility regime has no decision value for these hedgers out of sample, as the calibration predicted. The paper's real-data section reports an honest negative for regime awareness, plus the finding that learned hedgers trained on CVaR50 have fat left tails relative to delta hedging.

## 2026-10-24 — Study audit, test part, and A5 rerun on consistent outcomes (deferred until D3 was graded)

- **Reproduction.** The paper's pooled table reproduces exactly (European mean-selected CVaR5 difference +0.0191). Individual test episodes reproduce to 6e-5, except four values in Asian QQQ and XLK (up to 4.3e-3), which is float noise at edge cases.
- **Paper's headline, scored consistently** (ProtoHedge minus Deep Hedging, test CVaR5, pooled, the study's bootstrap):

  | Selection | As published | Consistent, same models | Consistent, re-selected |
  |---|---|---|---|
  | European, mean-selected | +0.019 [0.009, 0.026] | +0.003 [−0.012, 0.015] | +0.004 [−0.009, 0.015] |
  | European, CVaR-selected | +0.029 [0.021, 0.034] | +0.010 [−0.002, 0.019] | +0.017 [0.007, 0.024] |
  | Asian | not significant | not significant | not significant |

  - The mean-gain advantage over Deep Hedging survives everywhere and grows slightly; for example, European mean-selected goes from +0.0024 to +0.0041/+0.0047, significant.
  - So the tail-risk headline shrinks by 40–90%: the mean-selected model's advantage disappears, and the CVaR-selected model keeps about half.
- **A5 rerun** (pre-registered protocol unchanged; inputs are the consistent test outcomes of the consistent selection). ProtoHedge's tail edge over Deep Hedging, calm minus volatile contrast:
  - European, mean-selected: −0.035 [−0.047, −0.008];
  - European, CVaR-selected: −0.017 [−0.028, −0.005];
  - Asian, mean-selected: −0.023 [−0.036, −0.004];
  - Asian, CVaR-selected: −0.018 [−0.029, −0.005].
  - All four now show clear regime dependence; originally only the two European ones did. The European mean-selected model is worse than Deep Hedging in volatile periods (−0.018).
- **Reading.** The regime strongly affects *which* hedger wins (A5), yet giving ProtoHedge regime knowledge does not help it hedge (D3). A regime that changes relative performance is not the same as a regime with decision value; this is C2's point, on real data.
- **For the researcher's empirical paper:** its tail-risk claims need the consistent scoring. Outputs: `results/study_audit/SUMMARY_test.md`, `results/i5_rescored/`.

## 2026-10-24 — X2 pre-registration: regime-aware ProtoHedge on ProtoHedge's simulated benchmarks, before any X2 run

- **Researcher's request:** compare against ProtoHedge on Black–Scholes and stochastic-volatility markets. The worlds are the Deep Hedging / ProtoHedge simple world (`deephedging.world_torch.SimpleWorld_Spot_ATM`), a short at-the-money call over 10 steps:
  - Black–Scholes: constant volatility, hedged with the spot only;
  - stochastic volatility: mean-reverting log realised and implied volatilities with vol-of-vol 0.5, hedged with the spot and a short-dated at-the-money call.
- **Neither world has discrete regimes.** In the smoke test, the 2-state HMM fitted on training returns found volatilities of 19.1%/19.9% (Black–Scholes) and 19.1%/21.7% (stochastic volatility). So X2 asks whether the regime structure costs anything where regimes are only an approximation.
- **Agents and recipe:** D2's agents without the oracles.
  - regime_stakes and regime_avg: one ProtoHedge library of 8 cases per regime.
  - proto_single (16 cases) and proto_belief (ProtoSAC-style).
  - dh_none and dh_belief.
  - Cases come from the delta-hedge "spot_delta" source. Training uses the study's CVaR objective and selection, 400 epochs, paths 10k/4k/20k with path seeds 301–303, and seeds 0–2. The regime-library fallback is described in the protocol.
- **Prediction:** regime-aware ProtoHedge is non-inferior to single-library ProtoHedge in both worlds (lower bound of the test CVaR5 change above −5%, bootstrap over test paths).
- **Exploratory:** comparisons against averaging, proto_belief and Deep Hedging with and without the belief; whether the belief helps Deep Hedging.
- **Expectation, written now:** parity, i.e. no improvement. Where regimes do change the action (D2's correlation-sign market), regime-aware ProtoHedge was 7% better; these benchmarks are not such markets.

## 2026-10-24 — X3 pre-registration: HalfCheetah with a hidden, switching direction, before any X3 comparison run

- **Why.** This is ProtoSAC's domain, MuJoCo, made into a hidden-regime task. HalfCheetah-v5 with reward z·v − 0.1‖a‖², where the direction z (forward or backward) switches with stay probability 0.995 (about 5 switches per 1000-step episode).
  - The tracker is the exact filter on a noisy direction signal z·v + N(0, 1), so the direction is learned only while the cheetah moves. Averaging the two gaits risks standing still and learning nothing: a large-scale mirror world (P8).
  - Code: `src/protorl/benchmarks/cheetah_switch.py`, `scripts/run_x3_cheetah.py`. Protocol: `configs/x3_protocol.yaml`.
- **Development learning check** (seed 100, 300k TD3 steps, direction known): projected case libraries of 32 cases reach 6,500 forward and 6,130 backward, against 7,019 and 7,085 for networks. That is 7.4% and 13.5% behind, within the 15% gate.
- **Agents.**
  - Per-direction case libraries (32 projected cases, 300k steps each), combined under the hidden direction through the exact belief:
    - SIW maximises −‖μ0 − μ1‖²(b0 k (1 − c)² + b1 k c²) + λ I. The information I comes from a next-velocity model fitted on rollouts of random gait blends, through the Gaussian-mixture formula; λ = κ K̄ ‖μ0 − μ1‖², with κ chosen from {0.5, 1, 2, 4, 8} on separate development episodes (smallest gap to the oracle).
    - Averaging and MAP; the oracle uses the true direction.
  - End-to-end learners with 600k steps each (the two libraries' total budget):
    - a network on (observation, belief);
    - a ProtoSAC-style library of 64 projected cases on (observation, belief);
    - a network on the observation plus the last 8 velocities and direction signals, with no tracker.
  - Seeds 0–4; the test tape has 20 episodes of 1000 steps (seed 40001).
- **Gate.** Direction-known case libraries within 15% of direction-known networks, for both directions.
- **Predictions** (return differences across seeds, 95% t-interval):
  1. SIW beats the ProtoSAC-style single library (interval above 0).
  2. SIW beats averaging (interval above 0).
  3. Averaging earns less than half of SIW's return.
  4. SIW is within 20% of the oracle.
  - Exploratory: SIW against MAP (expected about equal in a near-symmetric task, as MAP did in the mirror world AO-E), the belief network and the history network.
- **Expectation, written now.** The black-box network may match SIW (as in B2). The forward and backward gaits are not exact mirror images, so averaging may move somewhat rather than be exactly trapped; prediction 3 is worded for that.

## 2026-10-25 — X1 outcome: mostly not met; on Pendulum every belief-using agent ties, and the learned-projection single library is not trapped

- **Gate: passed.** Case libraries match networks with the regime known (+0.1%, −0.2%, +0.0% for gains −1, −0.5, +1).
- **Passed:** SIW beats averaging (P-E −47.1% [−49.4, −44.8]; P-U −36.7%).
- **Not met:**
  - Averaging is not trapped near no control: 296 and 374 against 548. It is still far behind, at +134% and +102% against the oracle.
  - SIW does not beat the ProtoSAC-style single library: P-E +1.6% [+0.1, +3.2] (SIW slightly worse); P-U +0.9% [−0.1, +2.0].
  - SIW's gap to the oracle is +23.5% and +27.8%, against an allowed 15%.
  - In P-U, SIW does not beat MAP: +0.6% [+0.1, +1.2].
- **Exploratory:**
  - SIW against the belief network: +1.6% and +0.5%.
  - SIW against MAP in P-E: +0.1%.
  - SIW against the history network (no tracker): −48.7% and −36.3%.
- **Reading.**
  - All four agents that use the exact belief (SIW, MAP, the belief network, the projected single library) lie within about 2% of each other. Their common 21–28% gap to the oracle is the cost of detecting each switch.
  - Swinging the pendulum reveals the polarity within a few steps, so uncertain beliefs are short-lived. SIW's stakes and information terms then add nothing over MAP. In the LQ world AO-U, where identification is slow and stakes differ, MAP cost +14% against SIW's +2.8% (A2).
  - The learned projection lets the single library's weights depend on the belief steeply (MAP-like). P9's fixed-shape result therefore does not cover it, though P8's continuity argument still does: a steep continuous policy has only a narrow turn-off region, from which noise frees it.
  - B2's single library, with raw-space similarity, lost by 13–25 points, consistent with P9; this one did not.
- **Consequences for the paper's claims.**
  - Restate the case-based baseline result as architecture-specific: fixed similarity is trapped, while a learned similarity can learn to behave like MAP.
  - Locate SIW's advantage where theory puts it, with slow identification and unequal stakes. The LQ worlds show it; X1 does not test it.
  - Interpretability per regime (exact decomposition into each regime's cases) remains a structural difference from a single library.

## 2026-10-25 — X1b pre-registration: tracker-noise sweep on Pendulum, before running it

- **Why.** X1 identified the regime within a few steps, so it could not test where the theory says SIW should beat MAP: slow identification combined with unequal stakes (P1, P6; in the LQ world AO-U, MAP cost +14% against SIW's +2.8%).
- **Design** (`scripts/run_x1b_noise_sweep.py`, no retraining). X1's per-regime libraries (seeds 0–4) are frozen. The tracker reads the next angular velocity with extra measurement noise σ_obs ∈ {0, 0.25, 0.5, 1.0}, so its total noise is 0.20, 0.32, 0.54 and 1.02. The dynamics are unchanged (`PendulumSwitch.sigma_obs`). SIW's information term and κ = 12 κ_crit use the tracker's total noise.
  - Rules: SIW, MAP, averaging, stakes weighting without the information term, and the oracle, on X1's tape.
- **Predictions:**
  1. In P-U (unequal stakes), SIW beats MAP at σ_obs = 1.0 (t-interval across seeds below 0).
  2. In P-U, SIW's advantage over MAP grows from σ_obs = 0 to 1.0.
  3. In P-E (equal stakes), SIW stays within 2% of MAP at every noise level.
  4. In P-E, stakes weighting without information (which equals averaging under equal stakes) is worse than SIW at σ_obs ≥ 0.5.

## 2026-10-25 — X1b outcome: 3/4 checks hold; SIW's edge over MAP grows with slower identification, but is about 1% on Pendulum

- **In P-U (unequal stakes), SIW minus MAP by tracker noise σ_obs:** +0.6% (0), −0.5% [−0.8, −0.3] (0.25), −1.0% [−1.8, −0.3] (0.5), −1.0% [−3.9, +1.8] (1.0).
  - The advantage grows, as predicted, and is significant at moderate noise.
  - The check at σ_obs = 1.0 misses, because its interval includes 0.
- **In P-E (equal stakes), SIW stays within 1.1% of MAP at every level**, as predicted.
- **Stakes weighting without the information term**, which equals averaging under equal stakes, costs 37–51% more than SIW in P-E, as predicted. This is the averaging trap; MAP avoids it through its tie-break.
- **Reading.**
  - On a nonlinear task SIW behaves as "MAP plus stakes". Its edge over MAP scales with stakes asymmetry and with how long beliefs stay uncertain.
  - Pendulum's stakes ratio is about 2.1 (next-step torque curvature), so the edge is about 1% here, against 11 points in the LQ world AO-U.
  - Against averaging-type rules, the information term is decisive.
  - A large-scale test of SIW's distinctive value needs strongly unequal stakes under prolonged uncertainty. That is a design for a follow-up, not something X1 or X1b could show.

## 2026-10-25 — X2 outcome: met; regime-aware ProtoHedge improves tail risk by 3.7% on ProtoHedge's stochastic-volatility benchmark and costs nothing in Black–Scholes

- **Pre-registered non-inferiority: met in both worlds, and both changes are improvements.** Test CVaR5 change of regime-aware ProtoHedge (stakes) against single-library ProtoHedge:
  - Black–Scholes +0.9% [+0.6, +1.1];
  - stochastic volatility +3.7% [+2.9, +4.5].
- **Exploratory, stochastic volatility:**
  - stakes against averaging +2.3% [+2.0, +2.6], consistent with P1 even with fitted regime volatilities of only 18.7% and 22.2%;
  - against the ProtoSAC-style library with the belief +2.7% [+1.8, +3.7];
  - against Deep Hedging −3.8% [−4.7, −2.7] without the belief and −0.3% (not significant) with it.
  - The belief hurt Deep Hedging's tails: −3.4%.
- **Exploratory, Black–Scholes:** every agent lies within 3%; stakes against Deep Hedging +3.1% without the belief and +1.7% with it.
- **Reading.** On ProtoHedge's own simulated benchmarks, the regime structure has no cost where there are no regimes. Where volatility varies, it lowers tail risk by closing about half of ProtoHedge's gap to Deep Hedging, which still has the thinnest tails there. This is the first improvement over ProtoHedge on its own benchmark; the others are D2's correlation market (+7%) and the LQ worlds.

## 2026-10-25 — X3 outcome: 2 of 4 met; SIW is closest to the oracle and beats MAP, but the test was too noisy to separate it from the single library or averaging

- **Gate: passed.** Direction-known case libraries against networks: forward 6,336 vs 7,294 (13% behind), backward 6,629 vs 6,464.
- **Mean return** (5 seeds, 20 test episodes of 1000 steps): oracle 3,415; SIW 3,379 (gap +1.1%); ProtoSAC-style single library 3,036; belief network 2,961; averaging 2,915; MAP 2,632; history network 444; no control 0.
- **Met:** SIW within 20% of the oracle (+1.1%).
- **Not met:**
  - SIW against the single library: +343 [−545, +1,231] (SIW ahead in 3 of 5 seeds).
  - SIW against averaging: +464 [−130, +1,058] (4 of 5).
  - Averaging below half of SIW: 2,915 against 3,379. The gaits are not mirror images, so averaging moves, as the expectation allowed.
- **Exploratory:** SIW against MAP +747 [+50, +1,443] (5 of 5 seeds); against the belief network +418 [−402, +1,237]; against the history network +2,935 [+2,105, +3,765].
- **Diagnosis** (exploratory; `scripts/diagnose_x3.py`, `results/x3_diagnosis/`):
  - *The test was too small.* One episode's return varies with a standard deviation of 1,200–2,200 for the library agents (500–700 for the end-to-end learners). The dynamics are chaotic in the actions: averaging and the stakes blend at equal stakes differ only by floating-point rounding, yet scored 3,893 and 3,452 on the same 10 development episodes. A 20-episode mean has a standard error of about 350.
  - *SIW's number is one draw of its recipe.* Refitting the velocity model (κ unchanged) lowered SIW in all 5 seeds, to 3,080 on average; SIW minus MAP becomes +448 [−424, +1,320].
  - *Where the return is lost.*
    - At running speed a switch is identified within a step, so the 50 steps after each switch cost every rule about the same (−21 to −32 against the oracle).
    - The gap opens in steady running: SIW −285, averaging −440, MAP −745. When the cheetah slows or stalls, the direction signal carries no information and the belief drifts.
    - MAP keeps its gait (0.1 gait changes per episode in steady running) and spends 103 steps per episode with a wrong belief, against SIW's 40 and 15 for the oracle's tracker. SIW changes gait 1.9 times per episode there and gets moving again, which re-identifies the direction.
    - This is the information term's probing (P6–P8) at MuJoCo scale, not chattering, which I first suspected.
  - The libraries were trained with the direction fixed, so even the oracle stalls after some reversals. The end-to-end learners, trained under switching, are steadier.
- **Reading.** On HalfCheetah with equal stakes and fast identification, SIW is the best combination rule and the closest to the oracle. Its lead over MAP comes from probing in stalls. Whether it beats the end-to-end learners cannot be decided from 20 episodes. Follow-ups:
  - larger test tapes (100 episodes);
  - SIW averaged over velocity-model refits;
  - the regime where theory places SIW's value, with slow identification and unequal stakes (X3b, X3c).

## 2026-10-25 — X3b and X3c pre-registration: stakes asymmetry × identification speed on HalfCheetah, and SIW against end-to-end learners in the hard world, before either run

- **Why.** Theory places SIW's distinctive value where beliefs stay uncertain and wrong guesses cost unequally (P1, P6, P10). X3 had neither: switches are identified within a step at running speed, and stakes were equal. X1b's edge over MAP grew with slower identification but was about 1% on Pendulum.
- **X3b design** (`scripts/run_x3b_stakes_sweep.py`, no retraining):
  - *Unequal stakes.* Running against regime i's direction costs w_i times more (`CheetahSwitch.wrong_way`). One direction gets w = λ ∈ {2, 4, 8}, the other 1; both orientations are run and averaged. λ = 1 is X3's world.
  - *Identification speed.* The direction signal's noise is σ ∈ {1, 10}: X3's level (identified within a step at running speed) and a slow one (about ten steps).
  - The regime-known best policies do not change (they run the right way), so X3's frozen libraries are reused.
  - *Agents:*
    - SIW with regret stakes k_i = 1 + w_i (P10: the per-unit-speed regret of running the wrong way instead of the right way, assuming equal speeds). Its stakes weight crosses one half exactly at the myopic Bayes threshold b_forward = (1 + w_1)/(2 + w_0 + w_1), e.g. 9/11 for w = (1, 8).
    - SIW with equal stakes (X3's rule).
    - MAP.
    - Cost-sensitive MAP: the gait with the smaller belief-weighted regret, i.e. the same threshold without blending or information.
    - Averaging, the stakes blend without information, and the oracle.
  - *SIW's recipe.* The velocity model is refitted 3 times per seed (new data and initialisation). For each refit, κ is chosen as in X3 (smallest gap to the oracle on development episodes, symmetric world, at each σ) but on 30 episodes instead of 10, then held fixed across λ.
  - *Scoring.* A new 100-episode test tape (seed 40101); seeds 0–4 (X3's libraries). SIW is averaged over refits within a seed, λ > 1 over orientations; 95% t-intervals across seeds.
- **Development check** (seed 0's libraries, X3's 10 development episodes, one refit, λ = 8 averaged over orientations). Returns, which are this noisy (about ±350):

  | σ | λ | oracle | SIW | SIW, equal stakes | cost-sensitive MAP | MAP | averaging |
  |---|---|---|---|---|---|---|---|
  | 1 | 1 | 3,774 | 3,892 | = SIW | 3,414 | 3,414 | 3,893 |
  | 1 | 8 | 1,753 | 1,829 | 1,826 | 1,870 | 1,713 | 1,816 |
  | 10 | 1 | 3,774 | 2,975 | = SIW | 2,803 | 2,803 | 2,793 |
  | 10 | 8 | 1,753 | 1,563 | 822 | 1,353 | 308 | 581 |

  At σ = 1 the stakes barely matter (beliefs are rarely uncertain at speed); at σ = 10 they dominate.
- **X3b predictions (σ = 10):**
  1. SIW beats MAP at λ = 8 (t-interval above 0).
  2. SIW's advantage over MAP is larger at λ = 8 than at λ = 1.
  3. SIW beats SIW with equal stakes at λ = 8 (the stakes term is the cause).
  4. SIW beats averaging at λ = 8.
  - Exploratory:
    - SIW against cost-sensitive MAP. Theory does not order them: the Bayes policy here is close to a threshold rule, and SIW adds blending and the information term.
    - The stakes blend; the σ = 1 panel; the refit spread.
- **X3c design** (`scripts/run_x3c_end_to_end.py`).
  - *Hard world:* σ = 10 and w = (1, 8), so running forward while the direction is backward costs 8 times more.
  - *Learners:* X3's end-to-end learners, a belief network and a ProtoSAC-style library of 64 projected cases on (observation, belief). Each is trained with TD3 for 600k steps (the two libraries' budget) in the hard world itself, seeds 0–4, and scored on X3b's test tape.
  - *Comparators:* SIW and the rules come from X3b in the same world and orientation, without retraining (SIW averaged over refits).
- **X3c predictions:**
  1. SIW beats the ProtoSAC-style single library.
  2. SIW beats the belief network.
  - Exploratory: each learner against MAP, cost-sensitive MAP, SIW with equal stakes, and the oracle.
- **Expectation, written now.** The development check makes X3b's predictions 1, 3 and 4 likely. X3c is open: the learners train in the hard world for 600k steps while SIW's libraries never saw it, and B2's network matched SIW in the LQ worlds.
- **Compute.** X3b about an hour on 3 workers. X3c about 4 hours on 3 workers, AC-gated and resumable, after X3b and alongside E2.

## 2026-10-25 — X3b outcome: 4 of 4 met; with slow identification, SIW's stakes term is worth up to 866 return per episode on HalfCheetah, and with fast identification its information term is what beats MAP

- **Pre-registered (σ = 10, slow identification): all four hold.**
  1. SIW beats MAP at λ = 8: +866 [+585, +1,148] per 1000-step episode (SIW 1,607, MAP 740, oracle 2,046).
  2. The advantage grows with λ: +6 (λ = 1), +108 (2), +377 (4), +866 (8).
  3. The stakes term is the cause: SIW beats SIW with equal stakes by +744 [+466, +1,023].
  4. SIW beats averaging: +743 [+455, +1,030].
  - At λ = 8, SIW beats MAP, equal-stakes SIW and averaging in all 10 seed × orientation cells.
- **Exploratory, σ = 10, λ = 8:**
  - SIW against cost-sensitive MAP: +265 [+97, +434]. Choosing the gait by belief-weighted regret gets most of the gain (1,341), but blending gets more, mostly in the orientation where running forward is the costly mistake (1,644 against 1,202).
  - SIW against the stakes blend without information: −1 [−99, +96]. With slow identification, the information term adds nothing beyond stakes.
- **Exploratory, σ = 1 (X3's world, now on 100 episodes with SIW averaged over 3 refits):**
  - λ = 1: SIW 3,341, oracle 3,425 (gap 2.5%), averaging 3,122, MAP 2,792. SIW beats MAP (+549 [+49, +1,050]) and averaging (+219 [+9, +429]), each in 5 of 5 seeds. So X3's second prediction holds once the test is large enough, though only as a re-test.
  - Unequal stakes barely matter here: SIW minus equal-stakes SIW is −25 to +9 at every λ, because at running speed the direction is identified within a step.
  - SIW's lead over the stakes blend without information is +104 to +233, significant at λ = 2 (+162 [+77, +248]). This is the probing-in-stalls effect of X3's diagnosis and P11.
- **Refits.** With 100 episodes, SIW's spread over velocity-model refits is small: within ±150 of the seed mean at σ = 1, except seed 2 at σ = 10. The κ chosen varies from 0.5 to 8 across refits without much effect. X3's apparent fragility was mostly 20-episode noise.
- **Reading.**
  - The two halves of SIW separate on HalfCheetah as the theory says:
    - Stakes decide outcomes when beliefs stay uncertain and wrong guesses cost unequally (P1, P10). This is worth up to 866 over MAP and 744 over the same rule with equal stakes.
    - Information decides outcomes when the system can stall in states that reveal nothing (P6, P11): 549 over MAP with fast identification.
  - This is the large-scale counterpart of the LQ result in AO-U (MAP +14%, SIW +2.8%). It comes from the same frozen libraries, with no retraining: only k changes with the stakes.
  - Whether this beats learners trained on the hard world itself is X3c (running).

## 2026-10-25 — X3d pre-registration: X3's end-to-end comparison re-tested on 100 episodes with saved actors, before running it

- **Why.** X3's comparison of SIW with the end-to-end learners was underpowered: 20 test episodes, with a standard error of about 350 per mean for the library agents. The learners' actors were not saved, so they cannot be re-scored. X3b re-scored the rules on a 100-episode tape (σ = 1, λ = 1: SIW 3,341, averaging 3,122, MAP 2,792, oracle 3,425).
- **Design** (`scripts/run_x3c_end_to_end.py --world easy`).
  - The belief network and the ProtoSAC-style 64-case library are retrained in X3's world (σ = 1, equal stakes) exactly as in X3: TD3, 600k steps, seeds 0–4, actors saved.
  - They are scored on X3b's 100-episode test tape and compared with X3b's rules there (SIW averaged over refits).
- **Predictions (X3's, re-tested):**
  1. SIW beats the ProtoSAC-style single library (t-interval across seeds above 0).
  2. SIW beats the belief network (X3, exploratory: +418 [−402, +1,237]).
  - Exploratory: each learner against MAP and the oracle.
- **Expectation, written now.** X3's learners scored 3,036 and 2,961 on 20 episodes, with per-episode standard deviations of 500–700, so SIW is likely ahead by about 300. With 5 seeds whose libraries differ in quality, the intervals may still include 0. The result is reported either way. X3's prediction 1 stays failed as X3's result; X3d is a separate, adequately sized test.
- **Compute.** About 4 hours on 3 workers, after X3c.

## 2026-10-25 — X4 calibration (real data, before any learning run): market regimes have no out-of-sample decision value for allocation, so no X4 learning experiment on this design

- **Why.** The researcher asked for more real-data evidence, and D3 (hedging on the option panel) found none. Allocation between the market and T-bills is where regime models are most often used. It is also where SIW's stakes rule has a closed-form meaning: for mean-variance utility, belief-weighted regret minimisation (P10) is the Bayes one-day allocation.
- **Design** (`scripts/fetch_french_factors.py`, `scripts/x4_allocation_calibration.py`, `results/x4_calibration/`). Public Fama–French daily market excess returns.
  - A two-state Gaussian HMM is fitted on 1927–1990 only. The causal belief, propagated one day, sets the next day's allocation. Regime-known allocations are mean-variance optimal, capped to [0, 1.5]; risk aversion is set so that the one-regime allocation is 1.
  - Scored on 1991–2007 only. 2008 onward is untouched.
- **Result.**
  - Fitted regimes: calm +16.8%/yr at 9.5% volatility; volatile −33.9%/yr at 31.7%. Regime-known allocations are 1.5 and 0, and the belief is uncertain on 30% of days.
  - Every regime rule loses to holding the market in certainty equivalent. Holding earns +5.46%/yr; averaging +3.84%, regret stakes +3.21%, curvature stakes +2.48%, MAP +1.96%. The timing rules do cut drawdowns (curvature stakes −36% against −54%).
  - Regret stakes against averaging: −0.63 points [−3.29, +2.07] (block bootstrap).
  - Three variants fixed in advance and all reported (weekly rebalancing, twice the risk aversion, 1 bp costs) give the same ordering: the static allocation is best and averaging is the least-bad timing rule.
- **Reading.** As in D3, the volatility regimes an HMM finds in market returns do not change the best decision out of sample enough to pay for acting on them. A regime-aware method cannot improve where regimes carry no decision value, so this design is not pursued and 2008 onward stays unused.
  - Real-data tests of SIW need a domain where regimes demonstrably change the right action. Candidates for the researcher: storage arbitrage on electricity prices with scarcity regimes, or demand regimes in retail inventory.

## 2026-10-25 — E1 (cheap part) outcome: both pre-registered criteria met; misspecified noise is the costly shift

- **Frozen agents under shifted conditions: met (12/12).** SIW stays below averaging under every shift in AO-E and AO-U. The libraries, tracker and information weight are built for the nominal world; REC is measured against each shifted world's own Bayes agent.
  - Persistence and gain shifts cost little: SIW at 2.3–5.7% in AO-E and AO-U, 1.0–4.5% in XO-U.
  - Misspecified noise is costly: SIW at 26–27% (AO-E) and 17–30% (AO-U), because the tracker updates at the wrong speed. MAP is hit equally in AO-E and worse in AO-U (43–57%).
  - Averaging stays far off (97–302%). In AO-U, MAP is 14–57% from Bayes under every shift, against SIW's 2.3–30%.
- **Information-weight sensitivity: met.** Worst-case REC over the eight benchmark worlds is 1.9% at the chosen ν = 12, 2.2% at ν = 6 and 2.3% at ν = 24. It is 4.0% and 3.9% at the extremes, ν = 3 and ν = 48.
- **Compute.** SIW takes 224 microseconds per decision (AO-E, 4,000 states, one thread), against 0.1–0.2 for averaging, stakes and MAP.
- **Reading.** The rule ordering survives misspecification, and the information weight is not a fragile choice. The weak point is the tracker's noise model, a limitation to state: a learned or adaptive noise estimate (C1 fits it from data) is the remedy. Run on the development tape, as pre-registered.

## 2026-10-25 — X3c outcome: 2 of 2 met; in the hard world, SIW with frozen libraries beats both end-to-end learners by more than 1,100 return per episode

- **Pre-registered: both hold** (5 seeds, X3b's 100-episode test tape; hard world σ = 10, running forward while the direction is backward costs 8 times more):
  1. SIW beats the ProtoSAC-style single library: +1,226 [+975, +1,476].
  2. SIW beats the belief network: +1,144 [+769, +1,519].
  - SIW wins in all 5 seeds against both.
- **Mean returns:** oracle 1,910; SIW 1,644; cost-sensitive MAP 1,202; SIW with equal stakes 872; averaging 872; MAP 666; belief network 500; single library 418. The learners were trained in this world for 600k TD3 steps, the two libraries' budget.
- **Exploratory:** both learners are below cost-sensitive MAP (−703 [−1,258, −147] and −784 [−1,184, −384]). They are not distinguishable from MAP or from equal-stakes SIW.
- **Diagnosis** (exploratory, traced rollouts of the saved learners). Both learners collapsed to creeping backward in both regimes:
  - mean velocity −0.35 to −0.57 m/s while forward is rewarded, and −0.9 to −2.4 m/s while backward is rewarded;
  - mean speed 0.6–1.5 m/s, against about 5 for the libraries;
  - 450–490 wrong-way steps per episode.
  - Never running forward avoids the costly mistake, at the price of never exploiting the forward regime: a conservative local optimum that the belief input did not prevent.
- **Reading.**
  - The libraries learned the easy subproblems (run one way, direction known), and SIW's stakes term turns them into the right policy for the hard world with no retraining: k changes from (1, 1) to (2, 9).
  - With the same budget on the hard world itself, a network or a prototype library given the belief learns only the safe half of the task.
  - This is the paper's clearest improvement over ProtoSAC-style and belief-network learners.
  - Two objections remain open: a larger budget, and a curriculum that starts from learners that can already run both ways. A fine-tuning control (X3e) addresses the second, using X3d's actors.

## 2026-10-25 — X3e pre-registration: fine-tuning control for X3c, before running it

- **Why.** X3c's learners were trained from scratch in the hard world and collapsed to creeping backward. A fair objection is that they never learned to run both ways. A curriculum, first X3's world and then the hard world, might avoid the collapse.
- **Design** (`scripts/run_x3c_end_to_end.py --world hard_ft`).
  - Start from X3d's actors, trained for 600k steps in X3's world (σ = 1, equal stakes). Fine-tune them for 600k steps in the hard world with TD3 and a fresh critic.
  - The actor is held fixed for the first 100k steps while the critic learns (`VecTD3Config.actor_freeze_steps`; default 0 leaves every other experiment unchanged). This keeps an untrained critic from degrading the pretrained actor.
  - Otherwise as in X3c. Each learner's total budget is 1.2M steps, twice the libraries'.
  - Also scored: X3d's actors in the hard world without fine-tuning (zero shot, exploratory).
- **Predictions:**
  1. SIW beats the fine-tuned ProtoSAC-style library (t-interval across seeds above 0).
  2. SIW beats the fine-tuned belief network.
  - Exploratory: fine-tuned against from-scratch learners (X3c); zero-shot learners against SIW with equal stakes, since both ignore the new stakes.
- **Expectation, written now.** Open. Starting from learners that can run both ways removes the exploration problem. X3e measures whether TD3 then learns the stakes-aware commitment rule under the 8× penalty, or collapses again. If the fine-tuned learners match SIW, SIW's advantage in the hard world is that it needs no retraining, not a better final policy.
- **Compute.** About 4 hours on 3 workers, after X3d.

## 2026-10-25 — X3d outcome: 0 of 2 met; in X3's own world, SIW and the end-to-end learners cannot be separated even on 100 episodes

- **Pre-registered: neither holds** (X3's world, σ = 1, equal stakes; 5 seeds, X3b's 100-episode tape):
  1. SIW against the ProtoSAC-style single library: +206 [−804, +1,216].
  2. SIW against the belief network: +276 [−597, +1,149].
- **Mean returns:** oracle 3,425; SIW 3,341; single library 3,135; averaging 3,122; belief network 3,065; MAP 2,792.
- **Why the intervals are wide.** The spread is between seeds, not within them. SIW follows the quality of its seed's libraries: the oracle ranges from 2,600 to 4,111 by seed, and SIW from 2,566 to 4,147. The end-to-end learners are uniform (2,847–3,428).
  - SIW leads by about 1,100 in seeds 0 and 4 and trails by 280–450 in seeds 1–3. With 100 episodes per seed, more test episodes would not help; more seeds, or more reliable libraries, would.
- **Reading.**
  - X3's prediction 1 fails again with an adequate test tape. In the easy world SIW matches the end-to-end learners, as B2 found in the LQ worlds: interpretability at no measurable cost, but no improvement.
  - The improvement appears where the theory places it, with slow identification and unequal stakes (X3c: +1,144 to +1,226).
  - Limitation to state: SIW is bounded by its libraries. Per-direction libraries trained with the direction fixed vary by seed and stall after reversals (X3's diagnosis). Training libraries that see switches is the natural remedy and is untested.

## 2026-10-25 — C1b's confirmation failure diagnosed, and C1c pre-registered: a cap rule that does not amplify estimation noise, before running it

- **E2 flipped C1b** from met to not met. With the regime model fitted on the confirmation data seeds, SIW with learned libraries is 11.2% / 11.1% from Bayes in XO-E (supervised / unsupervised fit), against 3.4% with the exact tracker. In XO-U it is 8.3% / 8.0%, against 4.8%.
- **Diagnosis** (post-hoc, ideal libraries, so learning plays no part):
  - In the passive worlds the true gains are equal, so the fitted gain difference is pure estimation noise. It is 0.000–0.001 with the development data seeds, but 0.003 with the confirmation seeds ((0.345, 0.348) supervised, (0.346, 0.349) unsupervised).
  - The information weight is capped at κ_max = 1000. At that weight, a spurious gain difference of 0.003 makes SIW probe for nothing: with ideal libraries, the confirmation-seed models cost 16.0% / 14.9% more than the true model, against 0.4% / 1.0% for the development-seed models.
  - With the same confirmation-seed model (XO-E, supervised, E2 tape), caps of 3 and 10 cost +0.0%, 100 costs +0.5% and 1000 costs +16.1%.
  - In development every cap from 3 to 1000 tied (worst development REC +2.3%). The pre-registered tie-break, "the largest cap, the least change to the rule", picked the one cap that is fragile.
- **C1c rule, fixed now.** κ_max is the smallest cap tied in development that does not bind in any benchmark world with its true model. The largest ν·κ_crit there is 12 (AO 3.1, AS 10.7, XO and XS 12), so κ_max = 30.
  - The rule leaves SIW unchanged wherever the gains are identified, and caps as tightly as development allows elsewhere.
- **C1c design** (`scripts/run_c1b_kappa_cap.py --protocol configs/c1c/c1b_protocol.yaml`).
  - C1b's learning runs in XO-E and XO-U (supervised and unsupervised fitted models) with κ_max = 30.
  - Fresh data seeds (fit 207, validation 208, EM 200) and fresh training seeds (200–203).
  - Scored on E2's evaluation tape (seed 20026), against E2's exact-tracker runs (B1b: XO-E +3.4%, XO-U +4.8%), with E2's Bayes references.
- **Prediction (C1b's criterion):** with the cap, SIW with a fitted model is within 3 points of SIW with the exact tracker in XO-E and XO-U, for both trackers.
- **Status of the claim.** C1b's E2 verdict stays "not met" and is reported as such. C1c tests the corrected rule on data it was not designed on. The cap of 30 was chosen after seeing that 1000 fails, but by a rule stated before any C1c number exists.
- **Compute.** About an hour on 5 workers, after E2.

## 2026-10-25 — X3e outcome: 2 of 2 met; a curriculum does not rescue the end-to-end learners, and fine-tuning in the hard world leaves them below their own zero-shot scores

- **Pre-registered: both hold** (hard world, 5 seeds, X3b's 100-episode tape). The learners were pretrained in X3's world (X3d) and fine-tuned for 600k steps in the hard world, with the critic trained alone for the first 100k:
  1. SIW beats the fine-tuned ProtoSAC-style library: +915 [+494, +1,335].
  2. SIW beats the fine-tuned belief network: +819 [+289, +1,349].
- **Mean returns:**

  | Agent | Mean return |
  |---|---|
  | SIW (frozen libraries) | 1,644 |
  | Zero shot: single library, X3d's actors without fine-tuning | 930 |
  | Zero shot: belief network | 915 |
  | SIW with equal stakes | 872 |
  | Fine-tuned belief network | 825 |
  | Fine-tuned single library | 729 |
  | From scratch in the hard world (X3c): belief network | 500 |
  | From scratch: single library | 418 |
- **Exploratory:**
  - The zero-shot learners score about what SIW with equal stakes scores. Both ignore the new stakes.
  - Fine-tuning does not teach the learners the stakes-aware commitment that SIW gets from k = (2, 9). It costs them 100–200 against their zero-shot scores, though it avoids the from-scratch collapse.
- **Reading.** With twice SIW's training budget and a curriculum that starts from learners able to run both ways, the end-to-end learners still fall about 800–900 short of SIW in the hard world. X3c's result is not an exploration artefact. SIW's advantage is both that it needs no retraining and that it ends with the better policy.
- **Note.** The run was stopped on battery from 17:10 to 19:07 and resumed; finished runs were kept.

## 2026-10-25 — C1c outcome: met; with the cap rule fixed in advance (κ_max = 30), fitted regime models keep SIW within 3 points of the exact tracker on fresh data

- **Pre-registered: met in both passive key worlds, for both trackers.** SIW with a fitted model, against the exact tracker (E2's B1b):
  - XO-E: +3.6% (supervised) and +3.2% (unsupervised), against +3.4%;
  - XO-U: +6.1% and +4.7%, against +4.8%.
- **The fix was exercised.** The fresh data seeds produced spurious gain differences of 0.0017–0.0031, as large as E2's (0.0025–0.0030), against 0.0000–0.0004 in development.
  - ν·κ_crit of the fitted models is 5×10⁴ to 1.3×10⁵, so the cap binds in every run. At 30 instead of 1000, it no longer turns estimation noise into pointless probing.
- **Reading.** C1b's E2 failure came from its tie-break, not from learning regimes from data. The corrected rule, stated before any C1c number existed, holds on independent data:
  - the information weight is capped at the smallest value tied in development;
  - the cap never binds where the gains are identified.
  - For the paper: C1 is confirmed for the action-revealed worlds (E2). In the passive worlds, the published rule is C1c's, with C1b's failure and its diagnosis reported.
  - A cleaner long-run remedy would size the information term by the gain estimate's precision. That is untested.

## 2026-10-26 — E2 outcome: 7 of 9 verdicts confirmed on fresh seeds and a new tape; B3 flips to met, C1b to not met (repaired by C1c)

- **Same verdict as in development (7):**
  - I2 SUCCESS: SIW within 2.6% of Bayes in all eight worlds (AO-U +2.6%, AO-E +2.0%, the rest within ±0.1%); averaging in AO-E +239% (no control).
  - B1b NOT MET, for the same reason as before: MAP loses clearly only in AO-U (+10.6 points). SIW is 2.7–4.8% from Bayes in the key worlds.
  - B2 MET: SIW within 1.4 points of the best neural baseline everywhere. The ProtoSAC-style single library is 25 points behind in AO-U.
  - C1 MET: fitted regime models keep 99.5–100.6% of SIW's gain over averaging; EM recovers the model in 5 of 5 starts.
  - C2 MET in 5 of 5 seeds for every check.
  - D1 MET; scope prediction CONFIRMED. Regret stakes within 0.05% of Bayes and better than averaging and MAP in all three worlds; curvature stakes 4.6% worse than averaging at p/h = 9.
  - D2 MET: regime-aware ProtoHedge has less tail risk than single-library ProtoHedge (CVaR5 +0.0175 [+0.0158, +0.0191]) and than averaging (+0.0019 [+0.0011, +0.0026]), and is within 10% of Deep Hedging given the belief.
- **Flips (2):**
  - B3 NOT MET → MET. SIW's libraries are within 3.5–7.2% of the oracle in the key worlds; development's miss was XO-U at 10.1% against a 10% bound. The reconstruction error (2.4×10⁻⁷) and compactness (2.1–2.6 effective cases) are unchanged.
  - C1b MET → NOT MET. Diagnosed (the tie-break chose the largest of the tied caps), and the rule corrected in advance in C1c, which is met on independent data (see the C1b diagnosis and C1c entries).
- **Reading.** The development results replicate on new training seeds, data seeds and an evaluation tape. The paper reports the confirmation numbers. C1b is reported as a confirmation failure, together with its diagnosis and C1c.
- **Runs.** On battery the launcher stopped E2 twice (17:10–19:08 and before 23:58), and D2 restarted from scratch each time. Completed experiments were skipped, so the verdicts are unaffected.

## 2026-10-26 — A5 pre-registration: fresh-seed confirmation of the HalfCheetah results on ten new seeds, before any A5 run

- **Why.** X3b–X3e rest on one set of five library seeds (0–4). The top-venue plan (`proposal/top_venue_plan.pdf`, items A5 and F1) requires headline results on 10 seeds and an independent replication. E2 did this for the LQ stages; A5 does it for HalfCheetah.
- **What changes:** only seeds and tapes (`configs/a5/x3_protocol.yaml`).
  - Library and learner seeds 110–119 (ten). They were never used on HalfCheetah; the development learning check used seed 100.
  - Gate tape 50002; development tapes 51000 + seed; test tape seed 50101 (100 episodes).
- **What stays frozen:**
  - X3's library recipe and its gate.
  - X3b: stakes λ ∈ {1, 2, 4, 8} × signal noise σ ∈ {1, 10}, 3 velocity-model refits, κ chosen on 30 development episodes, k_i = 1 + w_i.
  - X3c and X3d: TD3 for 600k steps, the belief network and the 64-case library, in the hard world and in X3's world.
  - X3e: fine-tuning from X3d's actors, with the critic alone for the first 100k steps; zero-shot scores.
- **Mechanism.** The scripts read `PROTORL_RESULTS` (here `results/a5`) and `PROTORL_X3_PROTOCOL`. The defaults reproduce development exactly. A tiny-settings test of the whole pipeline in a scratch results tree passed, including resuming finished runs.
- **What counts as confirmed:** each experiment's own pre-registered checks, re-graded on the ten new seeds (`results/a5/SUMMARY.md`, beside the development verdicts).
  - Development verdicts: library gate passed; X3b 4/4; X3c 2/2; X3d 0/2; X3e 2/2.
  - A verdict that flips is reported as such; the paper reports the confirmation numbers.
- **Compute.** About 90 CPU-hours (about 20 hours at 5 workers). It runs as the first batch of the new experiment queue (`scripts/experiment_queue.py`, `configs/queue/jobs.yaml`), started as a login agent (`scripts/queue_agent.sh`) that pauses on battery and survives restarts.

## 2026-10-26 — TC1 and TC2 pre-registration: theory checks for the separation result and for where SIW's advantage comes from, before either run

- **Why.** Plan items B1 and B2 (renamed TC1 and TC2 to avoid clashing with stage B). They are the numerical side of the theorems the paper needs: T1, a quantitative separation between prototype policies over the belief and SIW, and T2, a bound on SIW's gap to Bayes.
  - Both use ideal libraries and the exact Bayes agent in the LQ worlds, so learning noise plays no part.
  - A tiny-grid code test showed the expected direction. It is not reported as evidence.
- **TC1, the separation curve** (`scripts/run_tc_separation.py`).
  - P9's prototype policy over (state, belief): cases at the certain beliefs carry the regimes' ideal actions on a 25-point state grid, with similarity widths h_x = 0.25 and h_p ∈ {0.02, 0.03, 0.05, 0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 1.0}.
  - It is compared with SIW (ν = 12), MAP, averaging, stakes and no control, in AO-E and AO-U, on 4,000 episodes (tape 10001).
  - Measured: REC, excess cost per regime switch, share of steps with the belief in (0.4, 0.6), and mean |action| there.
- **TC1 predictions:**
  1. In AO-E, REC rises with h_p (Spearman ≥ 0.9), and the widest kernel is trapped (REC ≥ +200%).
  2. In AO-U, no width matches SIW: the best kernel's REC exceeds SIW's by ≥ 5 points.
  3. Mechanism: in AO-E, the share of steps near 50/50 rises with h_p (Spearman ≥ 0.9), and SIW spends less time there than every kernel with h_p ≥ 0.1.
  - Exploratory: how the excess cost per switch scales with h_p, for T1.
- **TC2, the REC map** (`scripts/run_tc_recmap.py`).
  - The AO world with noise σ ∈ {0.125, 0.25, 0.5, 0.75} (slower identification as σ grows) × stakes ratio h_1/h_0 ∈ {1, 2, 5.22, 10}: 16 worlds, each with its own exact Bayes agent.
  - Rules: SIW (κ = 12 κ_crit), MAP, averaging, stakes.
- **TC2 predictions:**
  1. SIW within 5% of Bayes in all 16 worlds.
  2. MAP's REC rises with the stakes ratio (Spearman ≥ 0.8) at ≥ 3 of the 4 noise levels.
  3. At stakes ratio 10, MAP's REC rises with σ (Spearman ≥ 0.8).
  4. The gap between MAP and SIW is at least 5 points larger at (σ 0.75, ratio 10) than at (σ 0.125, ratio 1).
- **Compute.** About 1 and 3 CPU-hours. Queued ahead of A5.

## 2026-10-26 — TC3 pre-registration: three regimes, with SIW extended to R > 2 and an exact three-regime Bayes agent, before running it

- **Why.** Plan items B3 and M1, and theory T3. Every result so far is for two regimes.
- **New code.**
  - `combine_siw_multi` (SIW for R ≥ 2 with a scalar action). It searches the interval of blended actions, plus the stakes point. With two regimes it reproduces the existing SIW to 2×10⁻¹⁶, and two-regime experiments keep the old code path.
  - `references/belief_dp3.py` (exact Bayes DP over the state and a triangular grid on the belief simplex).
  - Validation: embedding AO-E as a three-regime world whose third regime is unreachable reproduces the two-regime DP's value exactly (5.7448 vs 5.7448). The greedy policies' costs agree within noise on 3,000 episodes (+0.008% ± 0.67%); they differ only at exact ties.
- **Worlds** (`scripts/run_tc3_three_regimes.py`). AO's dynamics; the regime stays with probability 0.98, otherwise moves to either other regime equally.
  - M3-E: gains (+0.35, −0.35, 0), a mirror pair plus an inert regime, equal stakes.
  - M3-U: as M3-E with h = (1, 5.22, 1).
  - G3-E: gains (+0.35, −0.35, +0.7), equal stakes.
  - G3-U: as G3-E with h = (1, 5.22, 2).
  - Ideal libraries and the exact tracker. κ = 12 κ_crit, with κ_crit the largest two-regime threshold over pairs of regimes (1.02 here). 4,000 episodes (tape 10001).
- **Predictions:**
  1. SIW within 5% of Bayes in all four worlds.
  2. Averaging is trapped in the mirror-plus-inert worlds (REC ≥ +50% in M3-E and M3-U).
  3. With unequal stakes (M3-U, G3-U), MAP's REC exceeds SIW's by ≥ 5 points.
  4. Grid accuracy: refining the simplex grid from 20 to 30 divisions changes the Bayes cost in M3-U by ≤ 1%.
- **Compute.** About 1–2 CPU-hours. Queued after TC2.

## 2026-10-26 — TC1, TC2 and TC3 outcomes: the separation curve holds in full; with three regimes and in REC terms, two expectations fail

- **TC1, separation curve: 3 of 3 met.**
  - AO-E: REC rises with the similarity width h_p (Spearman 1.00), from +157% at h_p = 0.02 to +235% (identical to never acting) for h_p ≥ 0.4.
    - The steep kernels' high REC in AO-E is mostly a consequence of the *exactly* symmetric start: a mirror-symmetric blend acts exactly zero at b = (0.5, 0.5) and leaves only when rounding breaks the tie (55% of steps near 50/50 at h_p = 0.02). This is P2(b) made visible. MAP and SIW never stall (1.6%, 1.7% of steps).
    - Exploratory re-run from the start belief (0.501, 0.499), same tape and Bayes reference:
      - steep kernels are close to MAP: h_p 0.02 +3%, 0.12 +8%;
      - intermediate widths degrade: 0.27 +32%;
      - smooth kernels stay trapped: 0.4 +184%, 0.6 +235%;
      - MAP +1.6%, SIW +1.7%.
    - This matches the linearised log-odds analysis (a candidate P12). Near 50/50 the log-odds multiplies by (2s − 1)|1 + κξ| per step, with κ proportional to the blend's slope at 1/2. The predicted Lyapunov exponent turns negative (absorption at 50/50) between h_p = 0.4 (+0.03, near marginal) and 0.6 (−0.21), and steep kernels escape within a few steps.
  - AO-U: the best width (h_p = 0.02) is +19.9%, against SIW's +1.7% (gap 18 points). Wider kernels are worse. No fixed width does what SIW does.
  - Excess cost per switch: SIW 0.046 and MAP 0.043 in AO-E, against 4.1–6.2 for the kernels.
- **TC2, REC map: 2 of 4 met.**
  - SIW within 5% of Bayes in 15 of 16 worlds. The miss is the fast-identification, high-stakes corner (σ 0.125, ratio 10) at +6.1%, where MAP is +41.4%.
  - Met: MAP's REC rises with the stakes ratio at all 4 noise levels, and the MAP-over-SIW gap is far larger with unequal stakes (+18.0 points at σ 0.75, ratio 10, against +3.0 at σ 0.125, ratio 1).
  - Not met: at ratio 10, MAP's REC *falls* as identification slows (41.4%, 21.0%, 17.8%, 19.3%; Spearman −0.80). Noise inflates the Bayes cost, which dilutes MAP's relative loss.
  - Reading: in the LQ worlds, SIW's relative advantage is largest with unequal stakes and *fast* identification (MAP minus SIW: +35 points at σ 0.125, ratio 10). The expectation carried over from X1b and X3b, that slow identification widens it, does not hold in REC terms here. The paper must state the dependence on identification speed carefully: it holds in absolute terms on HalfCheetah, not in relative terms in LQ.
- **TC3, three regimes: 2 of 4 met.**
  - Met:
    - Averaging is trapped in the mirror-plus-inert worlds: +92% and +169%.
    - The simplex grid is accurate: −0.02% between 20 and 30 divisions.
  - In the mirror-plus-inert worlds SIW is +1.3% and +1.7%, while MAP is +66% and +141%. When the inert regime is the most likely, MAP applies no action and never learns otherwise: P11's trap with three regimes.
  - Not met:
    - SIW is +5.9% (G3-E) and +13.8% (G3-U), where the third regime pushes the same way as the first, harder.
    - In G3-U, MAP (+5.1%) beats SIW (+13.8%).
  - Diagnosis, to be tested (exploratory). The pre-registered κ_crit for R > 2 took the largest two-regime threshold over *all* pairs. In G3 that is the same-direction pair (gains 0.35 and 0.7), whose blends never pass through an uninformative action, so it cannot turn off. That made κ 4 times larger than AO's, so SIW over-probes.
  - Theory (P8, P6) points to a different rule: take the threshold only over pairs whose blend passes through an uninformative action (opposite signs, or one action zero). That gives κ_crit 0.255 in G3 (AO's value) and keeps 1.02 in M3.

## 2026-10-26 — TC3 follow-up (exploratory): SIW's information weight with three regimes

- **What was run.** SIW's REC against κ in G3-E, G3-U and M3-U: same tape, exact Bayes, ideal libraries. κ = 0 is the stakes rule.

  | κ | 0 | 0.5 | 1 | 2 | 3.06 | 6 | 12.2 |
  |---|---|---|---|---|---|---|---|
  | G3-E | +89.8% | +2.0% | +3.1% | +4.4% | +5.2% | +5.7% | +5.9% |
  | G3-U | +110.1% | +3.7% | +3.7% | +4.2% | +4.6% | +5.7% | +13.6% |
  | M3-U | +65.2% | +11.9% | +4.3% | +1.5% | +1.0% | +1.0% | +1.7% |

- **Reading.** The miss in G3 is over-probing: there SIW does best at small κ. M3-U needs κ ≳ 2 to escape MAP's trap at the inert regime. A κ near 2–3 keeps all three within about 5%.
  - The rule pre-registered for TC3 (largest threshold over all pairs, 12.2) is too large for G3.
  - The rule suggested by P6 and P8 (thresholds only over pairs whose blends pass through an uninformative action) gives κ = 3.06 in G3 and is better, but still +5.2% in G3-E.
  - The three-regime threshold has to come from theory (T3), with ν chosen on separate development worlds and tested on fresh worlds.
  - Because this sweep looked at TC3's worlds, those worlds are no longer clean tests for the three-regime rule.


## 2026-10-26 — TC3b pre-registration: three regimes with a turn-off-pair information weight, chosen on development worlds and tested on fresh worlds, before running it

- **Why.** TC3's three-regime information weight over-probed where two regimes push the same way. The exploratory sweep located the problem but used TC3's own worlds, so the corrected rule needs a clean test, as C1c did for C1b.
- **Rule** (`scripts/run_tc3b_three_regimes.py`). κ = ν · κ_crit,turnoff, where κ_crit,turnoff is the largest two-regime threshold over the pairs whose blends can turn off: gains of opposite sign, or one gain zero (an inert regime, whose own proposal reveals nothing; P6, P8, P11). Same-direction pairs no longer count.
- **ν chosen on four development worlds** (none used before), from {1, 2, 4, 8, 12}: smallest worst-case REC, with ties within 0.25 points broken by the smallest mean REC.
  - D1: gains (0.3, −0.4, 0), h (1, 3, 1).
  - D2: gains (0.4, −0.3, 0.6), h (2, 1, 1).
  - D3: gains (0.35, −0.5, −0.2), h (1, 1, 4).
  - D4: gains (0.25, −0.25, 0.5), h (1, 6, 1), σ 0.35.
- **Tested on four fresh worlds:**
  - Ta: gains (0.35, −0.35, 0), h (1, 1, 3).
  - Tb: gains (0.5, −0.25, 0), h (1, 2, 1).
  - Tc: gains (0.35, 0.7, −0.5), h (1, 1, 2).
  - Td: gains (0.3, −0.3, −0.6), h (2, 1, 1), σ 0.35.
  - All share AO's dynamics; the regime stays with probability 0.98, otherwise moves to either other regime equally. Exact three-regime Bayes, ideal libraries, 4,000 episodes (tape 10001).
- **Predictions (fresh worlds):**
  1. SIW within 5% of Bayes in all four.
  2. In the worlds with an inert regime (Ta, Tb), MAP's REC exceeds SIW's by ≥ 5 points (P11's trap).
  3. In the mirror-plus-inert world Ta, averaging is trapped (REC ≥ +50%).
  - Exploratory: TC3's four worlds under the chosen rule, reported as seen.
- **Compute.** About 3–4 CPU-hours. Queued to run after A5's libraries.

## 2026-10-27 — P12 check pre-registration: how long a belief-continuous policy waits at 50/50, before running it

- **Why.** TC1 showed the separation curve; the perturbed start showed that the steep kernels' cost came from the exactly symmetric start. A candidate proposition (P12) makes this quantitative. Any policy whose action is at most L·|p − ½| needs a waiting time that grows like log(1/δ) to leave a start at log-odds distance δ from 50/50 (a bound for the exact belief recursion). For a blend with slope β at ½, the linearised rate is the Lyapunov exponent Λ(β) of P8(c), and the waiting time is ≈ log(1/δ)/Λ. SIW and MAP jump, so their exit time does not depend on δ.
- **Quadrature already computed** (theory, not data; `scripts/check_separation_theory.py --quadrature-only`).
  - f(κ) = E log|1 + κξ| is minimal at κ = 0.765 (−0.245), returns to zero at κ₀ = 1.556, and reaches −log 0.96 at κ† = 1.656.
  - In AO-E, Λ for P9's kernel policy (cases at the certain beliefs, h_x = 0.25) is:

    | h_p | 0.02 | 0.05 | 0.12 | 0.18 | 0.27 | 0.4 | 0.6 | 1 |
    |---|---|---|---|---|---|---|---|---|
    | Λ | +5.42 | +3.60 | +1.89 | +1.15 | +0.48 | −0.008 | −0.21 | −0.08 |

  - Averaging: Λ = −0.147, the value already in P5's check.
  - Sign change at h_p = 0.396. The TC1 outcome entry quoted +0.03 at h_p = 0.4; that was a rougher calculation with a typical action size, so h_p = 0.4 is marginal, not positive.
- **Simulation.**
  - AO-E, ideal libraries, exact tracker, 2,000 episodes (tape 20001), initial state drawn from the uncontrolled stationary law.
  - Each run starts from log-odds δ = 10⁻⁴, …, 10⁻¹² (nine starts) and from 0.004 (TC1's perturbed start, p = 0.501).
  - Measured: the number of steps until the belief leaves p ∈ (0.1, 0.9).
  - Policies: the eight kernel widths, SIW (ν = 12), MAP, averaging.
- **Predictions:**
  1. For h_p ∈ {0.02, 0.05, 0.12, 0.18, 0.27}, the mean exit time rises linearly in log(1/δ). Its slope is within 25% of 1/Λ (predicted 0.18, 0.28, 0.53, 0.87, 2.09 steps per nat), and every episode leaves the band.
  2. SIW and MAP do not wait: their slope is at most 0.05 steps per nat in absolute value.
  3. Absorption where Λ < 0: for averaging and h_p ∈ {0.6, 1}, at most 1% of episodes ever leave the band from any start with δ ≤ 10⁻⁸. The linearised walk's Lundberg bound is about 0.1% for averaging at δ = 10⁻⁸.
  - Exploratory: the marginal width h_p = 0.4, and the share that leaves from δ = 0.004. For averaging the linearised bound there is only about 9%, so no prediction is made.
- **Compute.** A few CPU-minutes.

## 2026-10-27 — P12 check outcome: the exit time grows as log(1/δ)/Λ to within 1%, but check 1 fails on its every-episode clause (2 of 3 met)

- **Met:**
  - SIW and MAP do not wait. Their slope is 0.000 steps per nat: they leave the band after 2.6 and 2.5 steps on average from every start, δ = 10⁻⁴ to 10⁻¹².
  - Absorption where Λ < 0. From every start with δ ≤ 10⁻⁸, no episode leaves the band under averaging, h_p = 0.6 or h_p = 1.
- **Not met: check 1, on its second clause.**
  - The slope part holds closely. Measured slopes, with the predicted 1/Λ in brackets: 0.182 (0.184), 0.279 (0.278), 0.528 (0.529), 0.877 (0.873) and 2.073 (2.087) steps per nat for h_p = 0.02, 0.05, 0.12, 0.18, 0.27. R² ≥ 0.997.
  - The clause "every episode leaves the band" fails. At h_p = 0.27 and δ = 10⁻¹², 3 of 2,000 episodes (0.15%) had not left within the 200-step episode; the mean exit time there is 62 steps.
  - P12 predicts the mean exit time, not a bound on the slowest episode, so the clause was stricter than the theory. It stays recorded as a failure.
- **Exploratory:**
  - At the marginal width h_p = 0.4 (Λ = −0.008), the share of episodes that leave falls as the start approaches 50/50: 57% from δ = 0.004, 37.5% from 10⁻⁴, 1.7% from 10⁻¹². This is what a nearly driftless walk predicts.
  - From TC1's perturbed start (p = 0.501):
    - every episode leaves for h_p ≤ 0.27;
    - 57% leave for h_p = 0.4, 0.1% for 0.6, and none for 1;
    - 3.8% leave under averaging, below the 9% linearised bound.
  - This matches TC1's perturbed-start costs: +3%, +8%, +32%, +184%, +235%.
- **Theory note.**
  - P12 is now in `docs/theory/propositions.tex`. Its numbers come from `scripts/check_separation_theory.py` through `numbers_sep.tex`.
  - P1's check now records TC2: MAP's relative loss rises with the stakes ratio at every noise level, but not as identification slows.
  - The per-episode exit times (`results/p12_separation/done/`) are not committed; the aggregates are.

## 2026-10-27 — Baselines, development step 1: a recurrent TD3 (RL²-style) agent on switching HalfCheetah, before running it

- **Why.** The plan's baselines (VariBAD; a method built for within-episode switches; an RL²-style recurrent policy) are the main gap for A1. This step builds the recurrent agent and checks, on a development seed, that it learns. It is development, not a test.
- **Agent** (`src/protorl/agents/rtd3.py`): recurrent TD3 in the style of Ni et al. (2022).
  - Separate GRUs (128 units) for actor and critic.
  - Inputs: the observation, the previous action, the previous velocity and the previous direction signal. This is the raw information the exact filter uses. The agent gets no belief and no observation model.
  - Replay of whole episodes; each update uses 32 windows of 64 steps, after a 64-step burn-in.
  - TD3 settings and the 600k-step budget are those of X3's end-to-end learners.
- **Runs** (`scripts/run_baselines_cheetah.py`).
  - Seed 0 (a development seed of X3), in the easy world (X3d's) and the hard world (X3c's).
  - Two update ratios. u1 is one update per vector step of 8 transitions, the same number of transitions per gradient as X3's TD3. u2 is two updates.
  - Scored on X3b's 100-episode test tape, with a 10-episode learning curve every 100k steps.
- **Selection rule, fixed now.** u2 is kept only if it beats u1 by more than 100 in both worlds; otherwise u1 (half the compute). The chosen variant is frozen for the comparison on fresh seeds, which will be pre-registered separately.
- **Reference points** (seed 0, same tape; X3d / X3c):
  - belief network 3153 / 627;
  - single library 2882 / 739;
  - SIW 4048 / 1910.
- **Compute.** About 2–4 CPU-hours per run, 4 runs, at low priority beside A5.

## 2026-10-27 — Baselines, development step 2: a VariBAD-style belief agent, before running it

- **Agent** (`src/protorl/agents/varibad_td3.py`).
  - VariBAD's belief: a GRU encoder (128 units) over the same raw inputs as the recurrent agent gives a Gaussian posterior over a 5-dimensional task latent.
  - The encoder is trained only by the ELBO. A decoder predicts the direction signal from (observation, action, velocity, latent), and the KL term is taken to the previous step's posterior.
  - The controller is off-policy TD3 on (observation, posterior mean, posterior log-variance), as in BOReL, with X3's TD3 settings and the 600k-step budget. The posteriors of replayed steps are recomputed with the current encoder (sequence replay with burn-in).
  - **Departure from VariBAD, stated in the paper.** The direction switches within the episode, so decoding the whole episode from one latent is misspecified. The decoder reconstructs only the signals within ±16 steps of each time step.
- **Runs.** Seed 0, easy and hard worlds, update ratios w16 (one update per vector step) and w16u2 (two). Same tape and learning curve as step 1.
- **Selection rule, fixed now.** w16u2 is kept only if it beats w16 by more than 100 in both worlds.
- **Compute.** About 2–4 CPU-hours per run, 4 runs. Starts automatically when step 1 finishes, at low priority beside A5.

## 2026-10-27 — A2, development step 1: Ant with four hidden goal directions (seed 0), before running it

- **Why.** Plan item A2 (a second robot, with more than two regimes). This step builds the benchmark and checks the pipeline on one development seed. It is development, not a test: a frozen protocol with fresh seeds will be pre-registered before any confirmatory run.
- **Benchmark** (`src/protorl/benchmarks/ant_dir.py`).
  - Ant-v5 without contact forces in the observation (27 dimensions) and without termination when the ant flips.
  - Ant-v5's survival, control and contact terms are kept. Its forward term is replaced by progress along a hidden goal direction among +x, −x, +y, −y.
  - The direction stays with probability 0.995, otherwise it moves to another direction uniformly.
  - The agent sees a noisy direction signal y = u_z·v + σε, with σ = 1. The exact filter runs over 4 regimes.
  - Running along x separates +x from −x and both from the y directions, but not +y from −y. So which regimes an action tells apart depends on the action.
- **SIW for R regimes and vector actions** (`actors.rules.siw_vector`).
  - The blend is searched over a simplex grid (84 blends for R = 4) plus the stakes blend.
  - The regret term uses stakes k_i = 1 + wrong_way_i.
  - The information term is the Gauss–Hermite mutual information of the next signal, with each blend's signal means taken from a learned next-velocity model.
  - Checks before running: at R = 2 it reproduces X3's HalfCheetah SIW to 4×10⁻¹⁶ on random inputs; with κ = 0 it returns the stakes blend; its mutual information equals the LQ routine's exactly.
- **Development run** (`scripts/run_a2_ant.py`, `configs/a2_ant_protocol.yaml`).
  - One case library per direction, as in X3: 32 projected cases, TD3, 1M steps, with X3's gate against a direction-known network.
  - Then the rules: SIW (κ chosen on development episodes from X3's grid), MAP, cost-sensitive MAP, averaging, stakes blend, oracle and no control, on a 20-episode tape.
- **What is looked at.**
  - Do the case libraries pass the gate (within 15% of the network) at 1M steps?
  - Does the velocity model predict both coordinates (held-out R²)?
  - How far are MAP, averaging and SIW from the oracle with four regimes?
  - These decide the budget, the case count and the grid for the frozen protocol.
- **Compute.** About 20 CPU-hours (8 TD3 runs of 1M steps). Queued after A5.

## 2026-10-27 — P13 check pre-registration: what SIW pays for information, before running it

- **Why.** Theory item T2 (SIW's gap to the Bayes agent). A candidate proposition (P13), for switching LQ without an action bound and SIW with a constant information weight λ:
  - (a) Exact decomposition, for any policy: excess cost over the regime-known oracle = E Σ_t γ^t Σ_i b_t(i) D_i (a_t − μ_i)². This is the performance-difference identity, conditioned on the history.
  - (b) Every policy carries the belief risk Σ_t γ^t L*_t, where L*_t = min_a Σ_i b_t(i) D_i (a − μ_i)², attained by the stakes rule.
  - (c) SIW's excess is at most its belief risk plus λ times the information it gathers. That information is at most the entropy of the regime path, log R + (T − 1)h(ε).
  - (d) Hence SIW's gap to the Bayes agent is at most the difference in carried belief risk, plus λ(log R + (T − 1)h).
- **Check** (`scripts/check_information_price.py`).
  - AO-E and AO-U with the action bound lifted to 50, so the quadratic action values are exact.
  - Ideal unclipped libraries, exact tracker, 4,000 episodes (tape 20002).
  - Policies: SIW with λ ∈ {0.5, 2} (AO-E's λ_crit is 0.208), averaging and MAP.
- **Predictions:**
  1. (a) holds within Monte Carlo error for every policy and world: |mean difference| ≤ 3 standard errors. The oracle's value comes from the Riccati solution, so the identity is compared with V*₀ directly.
  2. At every step, SIW's probing cost K̄(a − a_stakes)² is at most λI_t, up to rounding (≤ 10⁻⁹).
  3. SIW's information per episode is at most log 2 + 199·h(0.02) = 20.2 nats.
- **Compute.** A few CPU-minutes.

## 2026-10-27 — P13 check outcome: 3 of 3 met

- **Met:**
  - (a) The decomposition is exact within Monte Carlo error for SIW (λ = 0.5, 2), averaging and MAP in both worlds. The largest gap is 1.4 standard errors.
  - SIW's probing cost stays within λI_t at every step. The largest value of the difference is −8×10⁻¹⁶ to −4×10⁻¹³.
  - SIW gathers 12.6–13.4 nats per episode, against the entropy budget of 20.2.
- **What the decomposition shows** (excess over the oracle, from (a)):

  | Policy | AO-E | AO-U |
  |---|---|---|
  | SIW, λ = 0.5 | 2.97: belief risk 2.53, probing 0.44 | 7.03: belief risk 6.62, probing 0.41 |
  | SIW, λ = 2 | 3.04: probing 0.73 | 6.30: probing 1.12 |
  | Averaging | 27.90, all belief risk (trapped) | 29.77: belief risk 21.10, ignoring stakes 8.68 |
  | MAP | 3.13: belief risk 2.29, acting as if certain 0.84 | 9.22: belief risk 4.84, acting as if certain 4.38 |

- **Reading.**
  - Probing is a small part of SIW's excess, far below the bound λ(log 2 + 199h). Most of SIW's actions are informative at no extra cost.
  - The bound in (c) is loose. Its value is structural: probing cost scales with the regime path's entropy, not with the horizon.
- **Theory note.** P13 added as Section 9 of `docs/theory/propositions.tex`, with numbers in `numbers_price.tex`. The "not proved" list now says what remains open for T2: the carried-risk comparison with the Bayes agent, clipped actions, and the dimensionless weight.

## 2026-10-27 — M3, development step 1: HalfCheetah libraries learned without direction labels (seeds 0–2), before running it

- **Why.** Plan items M3 (no privileged regime labels) and M4 (libraries trained under switching).
  - In LQ, labels were never used: B1's libraries were learned with the regime hidden, and C1 replaced the exact tracker with an EM fit.
  - On HalfCheetah, X3 trained each direction's library with the direction known and fixed.
- **Method** (`src/protorl/agents/routed.py`, `scripts/run_m3_label_free.py`).
  - Two case libraries are trained together in the switching world, with the direction hidden.
  - Each step is routed to the library of the direction the exact filter believes more likely. Only that library acts and receives the actor gradient; the critic sees the observation and the belief.
  - Same design (32 projected cases per library, case refresh at 25/50/75%) and the same total budget (600k TD3 steps) as X3's two libraries.
  - The libraries are trained in the easy world. They are then scored exactly as X3b scored X3's libraries, in the easy and hard worlds on X3b's 100-episode test tape: velocity-model fit, κ on development episodes per noise level, SIW with regret stakes, MAP, cost-sensitive MAP, averaging, oracle.
- **What is looked at (development, no verdict).** For each seed:
  - label-free against labelled SIW (X3b's numbers for the same seed);
  - the label-free libraries' oracle return (library quality);
  - whether training under switching removes the stalls after reversals that X3's oracle showed.
- **Decides** whether a pre-registered confirmation on seeds 110–119 is worth its compute, and whether to add training in the hard world.
- **Compute.** About 9 CPU-hours (3 runs in parallel). Queued after A5, ahead of A2's development.

## 2026-10-27 — E3 pre-registration: HalfCheetah with a fitted direction tracker (X3's libraries, seeds 0–4), before running it

- **Why.** Plan item E3. Every HalfCheetah result so far used the exact filter, which knows the signal model. Here the tracker is fitted from exploratory data without labels, as C1 did in LQ.
- **Method** (`scripts/run_e3_fitted_tracker.py`). For each seed and world (easy: σ 1, equal stakes; hard: σ 10, wrong way 8× when backward):
  - Explore: 40 episodes in the switching world with random blends of X3's two libraries; record velocities and direction signals.
  - Fit: a two-regime switching regression y | z = i ~ N(g_i v + d_i, σ²), by EM from 5 starts (`fix_A = 0`), with the start chosen by held-out likelihood on the last 10 episodes. Direction labels are used only to align the fitted regimes for reporting.
  - Score: with the exact tracker and with the fitted one (which also replaces the signal model in SIW's information term). κ is chosen on development episodes with each tracker. Then SIW (regret stakes), MAP, cost-sensitive MAP and averaging run on X3b's 100-episode test tape, with one velocity-model fit per seed shared by both trackers.
- **Code checks before running.**
  - With the true parameters, the fitted-tracker update reproduces the exact filter to 2×10⁻¹⁶.
  - On simulated signals the fixed-A EM recovers gains ±1.00, noise 3.03 (true 3) and stay probability 0.989 (true 0.99).
  - C1's default path is unchanged.
- **Predictions** (means over the 5 seeds; G = SIW minus averaging under the same tracker):
  1. Hard world: G_fitted ≥ 0.9 G_exact.
  2. Easy world: G_fitted ≥ 0.9 G_exact.
  3. The fit recovers the model in every seed and world: both |g_i| within 10% of 1, σ within 10% of the true value, and both stay probabilities within 0.005 of 0.995.
  - Exploratory: SIW with the fitted tracker minus SIW with the exact one (paired interval).
- **Compute.** About 5 CPU-hours. Queued right after A5.

## 2026-10-27 — P14 check pre-registration: SIW with libraries learned with error, before running it

- **Why.** Theory item T5. A corollary of P13 (candidate P14).
  - Assumptions: each library is within ε of its regime-known optimum (in action), the stakes are exact, and the information model is within δ_I of the true information.
  - Then at every step L_t(a_t) ≤ L*_t + P_t + 2ε√(K̄_t P_t) + K̄_t ε², with P_t = λ(I_t + 2δ_I).
  - So library error enters quadratically, plus a cross term with the probing budget, and information-model error enters linearly. Summed with P13(a), this bounds SIW's excess over the oracle.
- **Check** (`scripts/check_library_error.py`).
  - AO-E and AO-U without an action bound; SIW with λ = 0.5 and exact information (δ_I = 0).
  - Perturbed libraries μ̂_i = μ_i + ε·sin(3x + 1.7i + 0.05t), with ε ∈ {0, 0.05, 0.1, 0.2, 0.4}; 4,000 episodes (tape 20003).
- **Predictions:**
  1. The step inequality holds at every step, up to rounding (≤ 10⁻⁹).
  2. SIW's excess is at most the summed right-hand side, for every ε and world.
  - Exploratory: how the excess grows with ε.
- **Compute.** A few CPU-minutes.

## 2026-10-27 — P14 check outcome: 2 of 2 met

- **Met:**
  - The step inequality holds at every step, for every ε and world. The largest value of L − bound is −6.8×10⁻¹⁴ at ε = 0 and −1.8×10⁻³ at ε = 0.4.
  - SIW's excess is within the summed bound everywhere: AO-E 2.99 ≤ 5.41 at ε = 0 up to 4.46 ≤ 12.88 at ε = 0.4; AO-U 7.03 ≤ 9.51 up to 10.32 ≤ 22.91.
- **Exploratory.** The excess grows quadratically in ε. In AO-E the increments are 0.03, 0.10, 0.37 and 1.47 as ε doubles from 0.05 to 0.4, about 4× per doubling, as the K̄ε² term predicts.
- **Theory note.**
  - P14 added after P13; its numbers are in `numbers_liberr.tex`.
  - Section 1 gains a paragraph naming the rules' classical counterparts (plan T4): cautious control / QMDP, IMM probability blending, certainty equivalence and cautious switching, dual control. It also says the note's contribution is the failure analysis, not the rules.
- **A1 preparation (code only, no run).** `scripts/run_a1_literature.py` now exists and the baseline runner has A1's worlds: 'lit' (signal noise 0.1, the literature's protocol), 'lit_u', 'slow'. A1 will be pre-registered after the baseline development picks its variants.

## 2026-10-27 — TC3b outcome: 1 of 3 met. SIW within 2.4% in three fresh worlds and +7.2% in the fourth; MAP trapped by the inert regime as predicted

- **ν chosen on development worlds: 4.**
  - Worst-case development REC by ν: 9.7% (ν = 1), 2.5% (2), 2.7% (4), 3.8% (8), 4.8% (12).
  - ν = 2 and ν = 4 tie within 0.25 points, and ν = 4 has the smaller mean (1.7% against 2.0%).
- **Met: MAP is trapped by the inert regime.** In Ta, MAP is +33.0% against SIW's +0.3%; in Tb, +87.0% against +7.2%.
- **Not met:**
  - SIW within 5% in all fresh worlds: Ta +0.3%, Tb +7.2%, Tc +2.4%, Td +1.9%.
  - Averaging trapped in Ta (≥ +50%): it is +46%, and SIW is +0.3%.
- **Where the miss comes from.**
  - In Tb (gains 0.5, −0.25, 0), the threshold is set by the pair (−0.25, 0), a weak regime against the inert one: κ_crit = 2.0, eight times AO's, so κ = 8.0. That is the largest κ of the eight worlds.
  - Ta's κ also comes from an inert pair (4.08), yet Ta is within 0.3%, so the miss is not simply too large a κ. Tb was not swept: it is a test world.
- **TC3's worlds under the new rule** (seen by the earlier sweep, so not clean tests):
  - G3-E improves from 5.9% to 3.2%, and G3-U from 13.8% to 3.8%.
  - M3-E and M3-U are 0.9% and 0.8%.
  - Counting only pairs that can turn off fixes TC3's over-probing.
- **Theory (T3, to be written as P6(b)).**
  - With R regimes and a common d, a genuine turn-off is a belief at which the stakes action is 0. There SIW escapes if and only if λ > 2K̄σ²/Var_b(g). For a belief split between two opposite-sign regimes, this is that pair's two-regime threshold.
  - An inert regime does not turn off with another regime at an interior belief. It creates a slow region instead: near certainty in the inert regime, the stakes action's information vanishes. SIW probes beyond it once the active regime's probability exceeds about 2σ²/(κ g_i² μ_i²), so a larger κ escapes earlier.
  - Including inert pairs in κ_crit, as TC3b did, therefore sets the probing rate near inert beliefs; it is not a threshold.
- **Next (exploratory, development worlds only).** Sweep κ in new development worlds built like Tb (a weak regime next to an inert one), to see whether its κ was too large or too small. Any revised rule gets fresh test worlds (TC3c) before it is claimed.

## 2026-10-27 — Exploratory κ sweep in new development worlds built like Tb, before running it

- **Why.** Diagnose TC3b's miss in Tb without touching TC3b's test worlds.
- **What** (`scripts/explore_tc3_inert_kappa.py`).
  - Four new development worlds, each with a strong regime, a weak regime of opposite sign, and an inert regime:
    - E1: gains (0.45, −0.2, 0), h (1, 2, 1);
    - E2: (0.5, −0.3, 0), h (1, 1, 1);
    - E3: (0.4, −0.25, 0), h (2, 1, 1);
    - E4: (0.6, −0.2, 0), h (1, 3, 1), σ 0.3.
  - SIW's REC against the exact three-regime Bayes agent for κ ∈ {0.25, …, 16}, plus TC3b's rule (4 × the largest threshold over pairs that can turn off, inert pairs included) and the opposite-sign-only alternative.
- **Exploratory, no verdict.** If the best κ in these worlds is far from TC3b's rule, a revised rule will be chosen on development worlds and tested on fresh worlds (TC3c) before any claim.

## 2026-10-27 — A5, first part: X3b confirmed on fresh seeds, 4 of 4

- **Run.** A5's X3b, on fresh library seeds 110–119 (10 seeds, against 5 in development), a new 100-episode test tape, and every setting frozen. A5's libraries passed the gate: case libraries against networks, 5,905 vs 6,729 and 6,856 vs 6,749.
- **Pre-registered checks (σ = 10): all four hold again.**

  | Check | Confirmation | Development |
  |---|---|---|
  | SIW minus MAP, λ = 8 | +689 [+518, +860] | +866 |
  | SIW's edge over MAP grows with λ (1, 2, 4, 8) | +75, +109, +245, +689 | grew |
  | SIW minus equal-stakes SIW, λ = 8 | +585 [+478, +693] | +744 |
  | SIW minus averaging, λ = 8 | +647 [+523, +771] | +743 |

- **Secondary (not a pre-registered check): weaker than in development.** With fast identification (σ = 1, λ = 1), SIW minus averaging is +55 [−56, +166], not significant; development had +219, significant. SIW minus MAP is +208 [+78, +339], against +549. The paper should say that SIW's edge with fast identification comes mostly over MAP, is modest over averaging, and was smaller on fresh seeds.
- **Next.** A5's end-to-end parts (X3d, X3c, X3e) run next, then the scorecard (`results/a5/SUMMARY.md`).

## 2026-10-27 — Exploratory sweep outcome, and TC3c pre-registration: separate information-weight scales for turn-offs and inert regimes, before running it

- **Sweep outcome** (exploratory; development worlds E1–E4, built like Tb).
  - The best κ is 2–4 in all four worlds: E1 4 (+1.7%), E2 2 (+1.3%), E3 4 (+0.5%), E4 4 (+4.3%).
  - TC3b's rule over-probes: κ 5.6–18, giving E1 +10.5%, E2 +2.1%, E3 +1.1%, E4 +19.5%.
  - Counting only opposite-sign pairs under-probes: κ 0.8–1.2, giving +4.4% to +11.7%.
  - Reading (P6(b)): with κ = ν·κ_inert, SIW jumps to the active regime's action once that regime's probability exceeds about 1/ν. The best κ corresponds to ν ≈ 1–2, while genuine turn-offs need a margin (TC3b chose ν = 4). One multiplier cannot serve both.
- **TC3c rule** (`scripts/run_tc3c_three_regimes.py`).
  - κ = max(ν_t·κ_opp, ν_s·κ_inert).
  - κ_opp is the largest two-regime threshold over opposite-sign pairs. κ_inert = max over active regimes of 2σ²/(g_i² ā²), when there is an inert regime.
  - If neither exists, κ = 1.
- **(ν_t, ν_s) are chosen on eight development worlds** (TC3b's D1–D4 and the sweep's E1–E4), from ν_t ∈ {2, 4, 8} × ν_s ∈ {0.5, 1, 2}. The rule: smallest worst-case REC, with ties within 0.25 points broken by the smallest mean REC.
- **Fresh test worlds** (same dynamics; stay 0.98; exact three-regime Bayes; 4,000 episodes):
  - Te: gains (0.4, −0.2, 0), h (1, 1, 2);
  - Tf: (0.3, −0.3, 0), h (2, 1, 1), σ 0.3;
  - Tg: (0.5, −0.35, 0.25), h (1, 2, 1), no inert regime;
  - Th: (0.55, −0.15, 0), h (1, 1, 1).
  - Before running, TC3b's rule would give κ 12.5, 8.0, 1.39 and 22.2 in these worlds.
- **Predictions (fresh worlds):**
  1. SIW within 5% of Bayes in all four.
  2. In the weak-plus-inert worlds Te and Th, TC3b's rule is at least 2 points worse than the new rule.
  3. In the worlds with an inert regime (Te, Tf, Th), MAP's REC exceeds SIW's by at least 5 points.
  - Exploratory: TC3's and TC3b's eight worlds under the new rule, reported as seen.
- **Compute.** About 1–2 CPU-hours, at low priority beside A5.

## 2026-10-27 — Baselines, development step 1 outcome: recurrent TD3 keeps u1, under the rule fixed in advance

- **Results** (seed 0, 600k steps, X3b's 100-episode tape):

  | World | u1 | u2 |
  |---|---|---|
  | Easy | 892 (curve 105 → 950, still rising) | 2,019 |
  | Hard | 685 | 341 |

- **Rule** (fixed before the run): keep u2 only if it beats u1 by more than 100 in both worlds. u2 wins the easy world by +1,127 and loses the hard world by −344, so **u1 is kept**.
- **Reference points on the same seed and tape:**
  - Easy: belief network 3,153; single library 2,882; SIW 4,048.
  - Hard: belief network 627; single library 739; SIW 1,910.
- **Reading.**
  - In the hard world, the recurrent agent (u1) is in line with the other end-to-end learners. All of them stay below SIW.
  - In the easy world it is undertrained at this budget: u2 doubles its return and the u1 curve is still rising.
  - The A1 pre-registration will therefore add the 3×-budget control for the recurrent agent (A6(i)), so that a weak baseline in easy worlds is not read as SIW's advantage.
- **Next.** Development step 2 (VariBAD-style) starts now, as chained.

## 2026-10-27 — TC3c outcome: 2 of 3 met. With separate scales for turn-offs and inert regimes, SIW is within 5.4% of Bayes in all twelve three-regime worlds

- **Chosen on the eight development worlds:** ν_t = 8, ν_s = 1.
  - The worst-case development REC is 4.4% for every ν_t with ν_s = 1, against 6.1–9.3% otherwise.
  - Among those ties, ν_t = 8 has the smallest mean, 2.3%.
- **Met:**
  - In the weak-plus-inert worlds, the new rule beats TC3b's by at least 2 points: Te 0.7% against 3.5%, Th 5.4% against 29.5%.
  - MAP is trapped by the inert regime: Te +40.2%, Tf +82.7%, Th +57.4%, against SIW's +0.7%, +1.0%, +5.4%.
- **Not met (narrowly):** SIW within 5% in all four fresh worlds. It is Te +0.7%, Tf +1.0%, Tg +1.5%, Th **+5.4%**. Th has a very weak regime (gain −0.15) next to an inert one, so κ_inert = 5.56. Th was not swept: it is a test world.
- **Seen worlds under the new rule:** M3-E 1.2%, M3-U 1.6%, G3-E 4.5%, G3-U 4.2%, Ta 0.5%, Tb 2.6% (TC3b: 7.2%), Tc 3.8%, Td 2.2%.
- **Over all twelve worlds:**
  - The new rule's worst case is 5.4% and its mean is 2.4%. TC3b's rule has a worst case of 29.5% (Th).
  - The price of ν_t = 8 is a slightly larger κ, and slightly higher REC, in worlds with only turn-offs (G3-E 4.5% against 3.2%).
- **Decision.** Stop iterating on the three-regime rule: further tuning against these worlds would overfit them. The paper states the rule (P6(b): margins for turn-offs, a probing rate for inert regimes), with multipliers chosen on development worlds, and reports TC3c's fresh-world result, including the 5.4% miss.

## 2026-10-28 — A5, second part: X3d and X3c reproduce the development verdicts on fresh seeds

- **X3d (easy world: σ 1, equal stakes): 0 of 2, the same verdict as development (0 of 2).** Parity again.
  - SIW minus single library: +404 [−40, +847].
  - SIW minus belief network: +106 [−224, +436].
  - Means: SIW 3,256; belief network 3,150; single library 2,852.
- **X3c (hard world: σ 10, wrong way 8× when backward): 2 of 2, the same as development (2 of 2).**
  - SIW minus single library: +1,033 [+800, +1,266] (development +1,226).
  - SIW minus belief network: +1,166 [+971, +1,360] (development +1,144).
  - SIW leads both learners in all 10 seeds: its lowest seed is 1,359, against learner highs of 778 and 708. Means: SIW 1,662; single library 629; belief network 496.
- **Remaining.** X3e (fine-tuned and zero-shot learners) is running; then the scorecard (`results/a5/SUMMARY.md`).
- **Note on the run.** The laptop went onto battery seven times during these jobs. The queue paused and restarted each time, and only the runs in progress were redone.

## 2026-10-28 — Baselines, development step 2 outcome: VariBAD-style keeps w16, under the rule fixed in advance

- **Results** (seed 0, 600k steps, X3b's 100-episode tape):

  | World | w16 | w16u2 |
  |---|---|---|
  | Easy | 2,324 (curve plateaus near 2,300 from 300k steps) | 2,569 |
  | Hard | −100 | −212 |

- **Rule:** keep w16u2 only if it beats w16 by more than 100 in both worlds. It wins easy by +245 and loses hard by −112, so **w16 is kept**.
- **Reading.**
  - In the easy world the VariBAD-style agent is clearly stronger than recurrent TD3 at the same budget (2,324 against 892), and below the belief network (3,153) and SIW (4,048) on this seed.
  - In the hard world it collapses below the other learners: −100, against 627–739 for the TD3 learners on this seed.
  - The VAE's reconstruction loss (about 0.45 in units normalised at warm-up) is not comparable to the predict-the-mean value of 0.5. The signal's spread grows once the cheetah runs.

## 2026-10-28 — A1 pre-registration: switching HalfCheetah on the literature's protocol, with meta-RL baselines, on A5's fresh seeds, before running it

- **Why.** Plan item A1 (with A6(i) and A6(ii) as fairness controls), the standard benchmark with standard baselines.
- **Worlds.** Both share A5's frozen protocol: seeds 110–119, A5's libraries, A5's 100-episode test tape, stay 0.995.
  - **lit:** the literature's protocol. The reward reveals the direction at once (signal noise 0.1), with equal stakes.
  - **hard:** A5's X3c world (noise 10; the wrong way costs 8× when the direction is backward).
- **Agents.**
  - Rules over A5's libraries, scored as X3b scores them (SIW averaged over 3 velocity-model refits, κ on development episodes): SIW (regret stakes), MAP, cost-sensitive MAP, averaging, oracle.
  - End-to-end learners, 600k steps each, trained in the world they are scored in:
    - belief network and single library (in 'hard', A5's own runs are reused);
    - recurrent TD3 (u1);
    - VariBAD-style (w16).
  - Fairness controls:
    - **A6(ii):** the belief network trained with the true direction in place of the belief, deployed with the belief (`mlp_label`).
    - **A6(i):** recurrent TD3 with three times the budget (1.8M steps), in 'lit' only, where development showed it undertrained.
  - In 'hard', A5's rules are reused (`results/a5/x3b`, σ 10, λ 8, costly direction backward).
- **Command:** `scripts/run_a1_literature.py --parts rules e2e grade --worlds lit hard --rnn-variant u1 --varibad-variant w16`, with `PROTORL_RESULTS=results/a5` and `PROTORL_X3_PROTOCOL=configs/a5/x3_protocol.yaml`.
- **Predictions** (paired over the 10 seeds, 95% t-intervals):
  1. **hard:** SIW beats every end-to-end learner (belief network, single library, recurrent TD3, VariBAD-style, label-trained network). The interval of SIW minus each lies above 0.
  2. **lit:** no end-to-end learner beats SIW, including recurrent TD3 at 3× budget. For each of the six learners, the interval of SIW minus the learner reaches 0 or above.
  3. **lit:** SIW is within 3% of the oracle (mean over seeds).
  - Exploratory: recurrent TD3 at 3× against 1× budget; the label-trained against the belief-trained network; MAP and averaging in 'lit'.
- **Compute.** About 240 CPU-hours. Queued after A2's development.

## 2026-10-28 — A5 outcome: the HalfCheetah results are confirmed on fresh seeds; every verdict matches development

- **Scorecard** (`results/a5/SUMMARY.md`; seeds 110–119, ten seeds; new gate, development and test tapes; every setting frozen):

  | Experiment | Development | Confirmation |
  |---|---|---|
  | X3b (stakes × identification speed) | 4/4 | 4/4 |
  | X3c (hard world) | 2/2 | 2/2 |
  | X3d (easy world) | 0/2 | 0/2 |
  | X3e (fine-tuned learners) | 2/2 | 2/2 |

- **X3e** (learners pretrained in the easy world, then fine-tuned in the hard world for 600k steps, twice SIW's budget):
  - SIW minus single library: +972 [+743, +1,201].
  - SIW minus belief network: +927 [+720, +1,133].
  - The zero-shot learners (977 and 895) do slightly better than the fine-tuned ones (690 and 735), but stay far below SIW (1,662).
- **What the paper can now state with fresh-seed support.**
  - With slow identification and unequal stakes, SIW beats MAP, averaging, equal-stakes SIW and every end-to-end learner by 600–1,170 per episode. The stakes term is the cause (+585).
  - With fast identification and equal stakes, SIW and the learners tie.
  - Plan item A5 is done.

## 2026-10-28 — E3 outcome: 2 of 3 met. A fitted tracker keeps 99% of SIW's gain in the hard world, 52% in the easy world

- **Met:**
  - Hard world: G_fitted = +798 against G_exact = +809 (SIW minus averaging under each tracker), so 99% kept. SIW with the fitted tracker minus SIW with the exact one: −59 ± 116.
  - The fit recovers the model in all 10 seed–world fits. Gains within 7% of ±1 (worst 0.93), noise within 1% of its true value, stay probabilities within 0.0015 of 0.995.
- **Not met:** easy world, 90% of the gain kept. It is +133 against +256, so 52% kept.
  - SIW with the fitted tracker minus SIW with the exact one: −123 ± 229, not significant. Most of the loss comes from seed 2 (2,421 against 2,838).
  - The easy-world gain over averaging is small and fragile anyway (A5 confirmation: +55, not significant).
- **Reading.**
  - No direction labels and no known signal model are needed where SIW's advantage is large: EM on 30 exploratory episodes recovers the model, and SIW keeps its gain in the hard world.
  - In the easy world, the small gain over averaging does not survive the fitted tracker reliably.
  - These are development seeds (X3's libraries). A confirmation on A5's seeds can follow when the queue has room.

## 2026-10-28 — M3 development outcome: label-free libraries are strong direction experts, but SIW's blends of them underperform in the hard world

- **Results** (seeds 0–2; libraries trained in the easy world without labels; X3b's 100-episode tape):
  - **Easy world:** every rule is within about 3% of its oracle. SIW averages 2,976 against 3,186 for X3's labelled libraries on the same seeds (−7%). Oracle 3,043 against 3,242.
  - **Hard world:**

    | | Label-free | Labelled (X3c) |
    |---|---|---|
    | Oracle | **2,265** | 1,787 |
    | SIW | 1,105 | 1,550 |
    | Cost-sensitive MAP | 1,246 | – |
    | MAP | 941 | – |
    | Averaging | 699 | – |

  - κ (4–8) and the velocity model's fit (R² 0.999) look as they did with the labelled libraries.
- **Reading.**
  - Trained under switching with the direction hidden, the libraries make better direction experts: their oracle is 27% higher than the labelled libraries' in the hard world. This is consistent with M4's motivation, recovery after reversals.
  - But SIW recovers only half of that oracle, and cost-sensitive MAP, which never blends, beats it.
  - Hypothesis: torque blends of these gaits run badly. SIW's quadratic regret assumes that blending actions blends outcomes.
- **Exploratory diagnostic next** (`scripts/explore_m3_blending.py`; seeds 0–2, hard world, both library sets):
  - the stakes blend (κ = 0);
  - SIW restricted to whole library actions (no blends; κ chosen as for SIW);
  - cost-sensitive MAP;
  - SIW and the oracle.
  - If blending is the problem, the paper needs a version of SIW that chooses whole libraries by stakes and information when gaits do not blend. That version would then be pre-registered and tested.

## 2026-10-28 — Blending diagnostic outcome (exploratory): label-free gaits do not blend; labelled gaits do

- **Hard world, seeds 0–2, X3b's tape:**

  | Rule | Labelled | Label-free |
  |---|---|---|
  | Stakes blend | 1,513 | 1,015 |
  | SIW (blends) | 1,543 | 1,067 |
  | SIW over whole library actions | 1,244 | 1,218 |
  | Cost-sensitive MAP | 1,187 | 1,246 |
  | Oracle | 1,786 | 2,265 |

- **Reading.**
  - Blending helps X3's labelled gaits by about 300 over choosing whole actions, and hurts the label-free gaits by about 230. The hypothesis is confirmed.
  - In both sets the information term adds little at σ = 10, as X3b found: SIW ≈ stakes blend, and whole-action SIW ≈ cost-sensitive MAP.
  - Even without blending, the label-free libraries stay about 1,000 below their own oracle, against 240 for the labelled ones. They degrade more under belief uncertainty. A plausible cause: they were trained with the easy world's fast identification, so they never learned to act under long-held wrong beliefs.
- **Consequences.**
  - **Method.** SIW's regret term assumes that blending actions blends outcomes: regret quadratic in the action, P1 and P10. That holds for some learned gaits and not for others, so whether to blend is a choice that development episodes can make, like κ. A principled alternative is to measure the regret of a blend with the libraries' own critics (P10's regret form), instead of the quadratic surrogate.
  - **Theory note.** Add a remark that P1/P10's blending is justified only when regret is convex in the action.
  - **M3 confirmation (to pre-register).**
    - Label-free libraries on A5's seeds 110–119, trained in the easy world and also in the hard world.
    - Blend or no blend chosen per seed on development episodes, with the labelled-library results as reference.
    - Cost: about 30 CPU-hours for the libraries plus about 10 for scoring.

## 2026-10-28 — M3, development step 2 (seeds 0–2): libraries trained in the hard world, and a blend switch chosen on development episodes, before running it

- **Blend switch** (`run_x3_cheetah.siw_policy(..., blend=False)`; `run_m3_label_free.py`).
  - For each world, κ is chosen on the development episodes both for SIW with blends and for SIW over whole library actions.
  - `siw_auto` uses blends only if they reach at least as small a development gap to the oracle.
  - The default (`blend=True`) leaves every existing caller unchanged.
- **Runs** (all development; outside the queue on spare cores, under the AC guard):
  1. Re-score M3's easy-trained label-free libraries with the new rules (`results/m3_dev_rescore`).
  2. Re-score X3's labelled libraries the same way (`results/m3_x3_rescore`). Sanity check: the switch should keep blending for them.
  3. Train label-free libraries in the hard world (σ 10, wrong way 8×), so that they learn to act under long-held wrong beliefs (`results/m3_dev_hard`). Same budget and design, scored in both worlds.
- **What decides the confirmation's design:**
  - whether hard-world training raises what the best rule recovers in the hard world;
  - whether the switch picks the better variant in each library set.

## 2026-10-28 — M3 development step 2 outcome, and the M3 confirmation pre-registration, before running it

- **Development outcome (seeds 0–2):**
  - **Training label-free libraries in the hard world fails.** Their oracle is 1,650, 330 and 187, so 2 of 3 seeds never learned to run. Routing by a slow, often-wrong belief corrupts training. Label-free training needs fast identification (the easy world).
  - **The blend switch is unreliable.**
    - For the easy-trained label-free libraries it picks whole actions in the hard world: 1,238 on average, against 1,052 with blends and 1,246 for cost-sensitive MAP.
    - For X3's labelled libraries it wrongly drops blending in 2 of 3 hard-world seeds: 1,359 against 1,481 with blends. The development choice is made with equal stakes, and does not transfer to unequal stakes.
    - The switch is not used further.
  - **Easy world:** all variants agree (label-free 3,035–3,198; labelled with blends 2,486–4,012).
- **Design choice for the confirmation.** For label-free libraries, SIW is fixed to whole library actions (`siw_pure`), as the blending diagnostic and this step support. Blended SIW and the switch are reported as exploratory.
- **M3 confirmation** (A5's seeds 110–119 and tapes; `scripts/run_m3_label_free.py --seeds 110 … 119 --train-world easy --grade-a5`; about 30 CPU-hours):
  - Label-free libraries trained in the easy world with MAP routing by the exact filter's belief, scored in both worlds as before.
  - **Predictions** (paired over seeds, 95% t-intervals):
    1. **Hard world:** label-free whole-action SIW beats A5's belief network and single library on the same seeds; the interval of the difference lies above 0 for both. These learners also use no labels.
    2. **Hard world:** label-free whole-action SIW beats averaging and MAP over the same libraries (interval above 0).
    3. **Easy world:** label-free whole-action SIW's mean is within 10% of A5's labelled SIW (X3b, σ 1, λ 1).
  - Exploratory: label-free against labelled SIW in the hard world; the two oracles; blended SIW.

## 2026-10-28 — A2 development outcome (seed 0), and an exploratory sweep of Ant worlds, before running it

- **Libraries** (1M TD3 steps each, direction known; gate tape):

  | Direction | Case library | Network | Gate (within 15%) |
  |---|---|---|---|
  | +x | 3,753 | 3,153 | pass |
  | −x | 3,370 | 3,904 | pass (−14%) |
  | +y | 5,109 | 3,013 | pass |
  | −y | 2,963 | 3,796 | **miss (−22%)** |

  All four run (standing still scores about 1,000). One seed and a 10-episode gate tape make the miss noisy.
- **Rules under the hidden direction** (σ 1, equal stakes; 20 test episodes):

  | Rule | Return |
  |---|---|
  | Stakes blend | 2,974 |
  | SIW | 2,965 |
  | Oracle | 2,846 |
  | Averaging | 2,827 |
  | MAP | 2,283 |
  | No control | 995 |

  - The velocity model's held-out R² is 0.98 for vx and 0.99 for vy. κ chosen: 0.5, the smallest in the grid.
  - **Reading.** Ant gaits blend well: every blending rule is at or above the oracle. Committing to one gait (MAP) costs about 560, likely through abrupt gait switches. With fast identification, information adds little.
- **Next (exploratory, seed 0, rules only; `scripts/explore_a2_worlds.py`).**
  - σ ∈ {1, 5, 10} × stakes ∈ {equal; running +x costs 8× when the direction is −x}.
  - This chooses the hard Ant world for A2's frozen protocol.

## 2026-10-28 — Ant-world sweep outcome (exploratory): with slow identification, SIW's one-step information term fails to escape a four-way turn-off

- **Results** (seed-0 libraries, 20 test episodes):

  | σ | Stakes | SIW | Stakes blend | Averaging | MAP | Cost-sensitive MAP | No control | Oracle |
  |---|---|---|---|---|---|---|---|---|
  | 1 | equal | 3,017 | 2,974 | 2,827 | 2,283 | 2,283 | 995 | 2,846 |
  | 1 | −x costly | 2,966 | 2,758 | 2,738 | 2,155 | 2,516 | 992 | 2,784 |
  | 5 | equal | **1,037** | 966 | 952 | **1,947** | 1,947 | 995 | 2,846 |
  | 5 | −x costly | **1,148** | 1,155 | 916 | 1,665 | 1,594 | 992 | 2,784 |
  | 10 | equal | 936 | 936 | 930 | 822 | 822 | 995 | 2,846 |
  | 10 | −x costly | 1,003 | 1,003 | 839 | 561 | 1,028 | 992 | 2,784 |

- **Reading.**
  - At σ ≥ 5, SIW, the stakes blend and averaging fall to the no-control level (about 1,000, the survival reward alone). Blending four opposite gaits under a spread belief leaves the ant standing, and a standing ant reveals nothing. This is the averaging trap (P2, P8) at robot scale with four regimes.
  - MAP escapes at σ = 5 by committing to a gait (1,947).
  - SIW should have escaped through its information term, but that term is **myopic**: it uses the next step's velocity. From a standstill, one step of any gait changes the Ant's velocity very little, so one-step information is negligible, although committing to a gait for 10–20 steps would be informative. The HalfCheetah responds fast enough that one step suffices; the Ant does not.
  - κ chosen on development episodes was 4 and 8, the top of the grid, at σ = 5.
- **Method consequence (development next).** An information term over a short horizon: the information of the signal accumulated over H steps of the candidate action, with a velocity model for the mean velocity over the next H steps. H is chosen on development episodes. This keeps SIW's form (stakes + λ × information) and removes the myopia. Write it up as a limitation of P6's one-step analysis if it does not help.
- **A2's hard world** will be σ 5 with −x costly, once SIW's information term is settled.

## 2026-10-30 — M3 confirmation outcome: 3 of 3 met. Libraries learned without direction labels keep SIW ahead of every label-free learner on fresh seeds

- **Run.** A5's seeds 110–119. Libraries trained in the easy world with the direction hidden; SIW over whole library actions, as pre-registered.
- **Met:**
  1. **Hard world, against the end-to-end learners (which also use no labels):**
     - SIW minus belief network: +793 [+681, +904].
     - SIW minus single library: +660 [+544, +775].
  2. **Hard world, against other rules over the same libraries:**
     - SIW minus averaging: +569 [+355, +783].
     - SIW minus MAP: +284 [+238, +330].
  3. **Easy world:** label-free SIW 2,979 against A5's labelled SIW 3,256, so −8.5%, within the 10% margin.
- **Exploratory:**
  - Labels still help: in the hard world, label-free SIW (1,289) trails labelled SIW (1,662) by −373 [−540, −207].
  - The label-free libraries are better direction experts. Their oracle is 2,294 in the hard world, against 2,024 for the labelled libraries (A5): training under switching helps recovery after reversals (M4).
  - Blending hurts these gaits again: blended SIW 1,104, whole-action SIW 1,289.
  - Cost-sensitive MAP (1,301) is level with whole-action SIW: the information term adds little at σ 10, as X3b found.
- **Reading for the paper.** The privileged-label objection is answered on HalfCheetah.
  - Libraries learned with the regime hidden, routed by the belief, keep per-regime libraries and stakes-aware selection far ahead of end-to-end learners in the hard world.
  - The cost of not having labels is about 370 per episode against labelled libraries, and the rule must choose whole actions rather than blends for these gaits.
  - Plan items M3 and M4 are done for HalfCheetah.
- **Infrastructure (same day).** At the user's request, jobs now keep running on battery (`experiment_queue.py battery on`). The runner was restarted at a task boundary: A1 lost about 20 minutes of work, and 80 of its 100 tasks were already done. The AC guard for development jobs is stopped.

## 2026-10-30 — A2 development step 2 (seed 0): SIW with an information term over a horizon, before running it

- **Why.** The Ant-world sweep showed SIW's one-step information term to be myopic: at σ 5 it stays in the four-way turn-off, at the no-control level, while MAP escapes.
- **Method** (`run_a2_ant.fit_horizon_velocity_model`, `siw_policy_horizon`; `siw_vector(..., from_weights=True)`).
  - The information is that of the signal accumulated while a candidate blend is held for H steps. The means are u_i · v̄(c), from a model of the mean velocity over the next H steps given (observation, blend weights), and the noise is σ/√H.
  - SIW's form is unchanged: stakes plus λ × information.
  - Checks before running:
    - The weights path reproduces the action path exactly (max difference 0).
    - A small fit of the H = 10 model reaches R² 0.87 and 0.71 from 2 episodes.
- **Run** (`scripts/explore_a2_horizon.py`). Seed-0 libraries; worlds σ ∈ {1, 5} × stakes ∈ {equal, −x costly}; H ∈ {1, 5, 10, 20}.
  - κ ∈ {0.5, …, 16} is chosen per H on development episodes.
  - `siw_auto` chooses (H, κ) jointly on development episodes.
  - 20 test episodes, next to MAP, cost-sensitive MAP, the stakes blend, averaging and the oracle.
- **What decides A2's frozen protocol.** Whether a development-chosen horizon lets SIW escape the turn-off at σ 5 and beat MAP and cost-sensitive MAP there, without losing its σ 1 performance. If none does, the paper reports the limitation, and A2 is scored with one-step SIW plus the failure.

## 2026-10-30 — A2 development step 2 outcome: an information term over a horizon lets SIW escape the four-way turn-off

- **Results** (seed-0 libraries, 20 test episodes):

  | World | One-step SIW | Horizon SIW (dev-chosen H) | H5 | H10 | H20 | MAP | Cost-sensitive MAP | Stakes blend | Averaging | Oracle |
  |---|---|---|---|---|---|---|---|---|---|---|
  | σ 1, equal | 3,034 | 3,034 (H 1) | 2,536 | 2,950 | 2,860 | 2,283 | 2,283 | 2,974 | 2,827 | 2,846 |
  | σ 1, −x costly | 2,998 | 2,619 (H 10) | 2,753 | 2,619 | 2,436 | 2,155 | 2,516 | 2,758 | 2,738 | 2,784 |
  | σ 5, equal | 979 | **2,447** (H 10) | 2,207 | 2,447 | 2,206 | 1,947 | 1,947 | 966 | 952 | 2,846 |
  | σ 5, −x costly | 1,239 | **1,854** (H 5) | 1,854 | 1,990 | 1,994 | 1,665 | 1,594 | 1,155 | 916 | 2,784 |

- **Reading.**
  - With information over 5–20 steps, SIW leaves the turn-off at σ 5 and beats MAP by +500 (equal stakes) and +190 (−x costly), and cost-sensitive MAP by +260.
  - One-step SIW and every blending rule stay at the no-control level there.
  - At σ 1 the horizon matters little.
  - Choosing H on 10 development episodes was noisy once (σ 1 costly: H 10 at 2,619, where H 1 gives 2,998). The frozen protocol uses 20 development episodes.
- **Method consequence (for the paper).**
  - SIW's information term should count what an action reveals over the time it is held, when actions take several steps to show the regime.
  - H is chosen on development episodes, like κ.
  - P6's threshold analysis is one-step; the horizon form is not covered by a proposition yet.
- **Next.** Freeze A2's protocol: fresh seeds, the easy world (σ 1, equal) and the hard world (σ 5, −x costly), horizon SIW with (H, κ) chosen on development episodes, end-to-end learners, and the gate. Pre-register it and queue it after A1.

## 2026-10-30 — A2 confirmation pre-registration: Ant with four hidden directions on fresh seeds, before running it

- **Protocol** (`configs/a2/ant_protocol.yaml`, frozen; `scripts/run_a2_ant.py --protocol configs/a2/ant_protocol.yaml --parts libraries confirm_rules e2e grade`).
  - Seeds 110–119; new gate, development and test tapes (100 test episodes, 20 development episodes).
  - **Worlds:**
    - easy: σ 1, equal stakes;
    - hard: σ 5; running +x costs 8× when the direction is −x.
  - **Libraries:** as in development (32 projected cases per direction, 1M TD3 steps), with X3's gate networks.
  - **Rules:**
    - horizon SIW, with H ∈ {1, 5, 10, 20} and κ ∈ {0.5, …, 16} chosen jointly on development episodes (ties go to the shorter horizon);
    - one-step SIW;
    - MAP, cost-sensitive MAP, the stakes blend, averaging;
    - oracle.
  - **End-to-end learners** on (observation, exact belief), trained in the world they are scored in with the four libraries' total budget (4M TD3 steps): a network, and a ProtoSAC-style library of 128 projected cases.
- **Predictions** (paired over the 10 seeds, 95% t-intervals):
  1. **Gate:** the case libraries are within 15% of the networks in every direction (mean over seeds).
  2. **Hard:** SIW beats MAP, cost-sensitive MAP and averaging (each interval above 0).
  3. **Hard:** horizon SIW beats one-step SIW (interval above 0).
  4. **Hard:** SIW beats both end-to-end learners (intervals above 0).
  5. **Easy:** SIW reaches at least 95% of the oracle (means).
  6. **Easy:** no end-to-end learner beats SIW (for both, the interval of SIW minus the learner reaches 0 or above).
- **Compute.** About 440 CPU-hours: libraries 136, learners 300, rules 6. Queued after A1. Jobs now run on battery too.

## 2026-10-30 — A6(iii) pre-registration: network libraries combined by the rules, on A5's fresh seeds, before running it

- **Why.** Plan item A6(iii). It separates SIW's two ingredients: is the hard-world advantage due to the combination rule, and what do case-based (interpretable) actors cost?
- **Method** (`scripts/run_a6_network_libraries.py --seeds 110 … 119 --grade-a5`, with A5's protocol).
  - Each direction gets X3's gate network, an MLP trained by TD3 with the direction known (X3's settings, 300k steps), instead of a case library.
  - The pair is scored exactly as the libraries in M3: velocity model, κ on development episodes, SIW with regret stakes (blends), whole-action SIW, MAP, cost-sensitive MAP, averaging and oracle, in both worlds, on A5's test tape.
- **Predictions** (paired over seeds 110–119, 95% t-intervals):
  1. **Hard:** SIW over network libraries beats A5's end-to-end learners (belief network and single library); both intervals above 0. The rule, not the case-based actor, carries the advantage.
  2. **Hard:** SIW over A5's case libraries is within 15% of SIW over network libraries, which bounds the price of interpretability.
  3. **Easy:** the same, within 15%.
- **Compute.** About 15 CPU-hours, outside the queue on spare cores beside A1.

## 2026-10-30 — D1/D2: explanation quality on HalfCheetah (A5's models), descriptive

- **What** (`scripts/run_d1_interpretability.py`; metric definitions fixed in the script before running; seed 110 was run first as a test).
  - Agents: SIW over A5's two direction libraries, and the ProtoSAC-style single library trained end-to-end (A5's X3c and X3d models). Each in its own world, on A5's first 20 test episodes.
  - Per-decision metrics:
    - decomposition error (faithfulness);
    - effective cases, 1/Σω² (compactness);
    - regime coherence: weight on cases of the regime currently believed more likely;
    - deletion test: return without each decision's top 1 or top 3 cases.
  - D2: switch-aligned traces of the belief, SIW's weight on the new direction's library, and speed, for SIW against MAP (figure).
- **No pass/fail criteria.** The plan gives none for D1/D2; the numbers go to the paper's interpretability section.
- **Seed 110 (test):**
  - Decompositions are exact for both agents.
  - Effective cases: about 2.1 for SIW against 3.8 for the single library.
  - Deletion of the top case: SIW 2,757 → 425 (easy) and 1,684 → −3,564 (hard); single library 1,400 → 1,049 and 841 → 711. SIW's top cases drive its actions; the single library's actions are spread over more cases.
  - SIW's regime coherence (0.90 easy, 0.76 hard) is below the single library's (0.96, 0.92). In the hard world that is SIW's stakes hedge: it deliberately weights the costly direction's library.

## 2026-10-30 — D1/D2 outcome (descriptive, 10 seeds)

- **Per-decision metrics** (mean ± spread over seeds; 20 test episodes each):

  | | SIW, easy | Single library, easy | SIW, hard | Single library, hard |
  |---|---|---|---|---|
  | Return | 3,318 | 2,936 | 1,955 | 852 |
  | Decomposition error | 0 | 0 | 0 | 0 |
  | Effective cases | **2.0 ± 0.2** | 2.7 ± 0.5 | **2.4 ± 0.2** | 4.3 ± 1.7 |
  | Without each decision's top case | 1,357 | 1,956 | −776 | 551 |
  | Without the top 3 cases | 499 | 1,467 | −1,138 | 368 |
  | Regime coherence | 0.93 | 0.99 | 0.78 | 0.91 |

- **Reading.**
  - Both agents' decompositions are exact.
  - SIW explains each decision with fewer cases, and those cases drive the action: removing them wrecks the return. The single library spreads its weight over more cases and degrades less when its top case goes.
  - SIW's lower coherence in the hard world is its stakes hedge.
- **D2** (`results/d1_interpretability/switch_traces.png`; 930 switches in the hard world):
  - SIW's and MAP's beliefs in the new direction rise alike, from 0.2 to about 0.7 within about 15 steps.
  - SIW keeps about 0.25 of its weight on the other library before the switch, its hedge.
  - SIW's speed in the new direction leads MAP's by about 0.3–0.5 m/s at every step after the switch.
  - The traces average both switch directions, whose stakes differ. A per-direction version belongs in the paper figure.
- Plan items D1 and D2 are done for HalfCheetah; Ant follows with A2's models.

## 2026-10-30 — A6(iii) outcome: 3 of 3 met. The advantage comes from the rule, and case libraries cost almost nothing

- **Met** (A5's seeds 110–119):
  1. **Hard world:** SIW over network libraries (one direction-known network per direction) beats the end-to-end learners. Minus belief network: +1,125 [+987, +1,262]. Minus single library: +991 [+820, +1,162].
  2. **Hard world:** SIW over A5's case libraries (1,662) is within 15% of SIW over networks (1,621): +2.6%, in favour of the cases.
  3. **Easy world:** 3,256 against 3,430, −5.1%, within 15%.
- **Exploratory (hard world):**
  - Over networks: SIW 1,621, whole-action SIW 1,380, cost-sensitive MAP 1,420, averaging 986, oracle 1,796.
  - SIW over networks minus over cases: −41 [−277, +195].
- **Reading.**
  - SIW's hard-world advantage over end-to-end learners comes from combining per-regime policies by stakes and information, not from the case-based actors.
  - Making the actors interpretable (cases instead of networks) changes SIW's return by a few percent at most.
  - Plan item A6(iii) is done.

## 2026-10-30 — A1 outcome: 3 of 3 met. SIW ties the best learners on the literature's benchmark and beats every learner, meta-RL baselines included, in the hard version

- **Results** (A5's seeds 110–119, 100 test episodes):

  | Agent | lit | hard |
  |---|---|---|
  | SIW | 3,274 | 1,662 |
  | Belief network | 3,364 | 496 |
  | Label-trained network | 3,359 | −262 |
  | Recurrent TD3 at 3× budget | 3,307 | – |
  | Single library | 3,145 | 629 |
  | VariBAD-style | 2,872 | −98 |
  | Recurrent TD3 | 2,065 | 389 |
  | Oracle | 3,319 | 2,024 |

- **Met:**
  1. **Hard:** SIW beats every learner, with every interval above 0.
     - Belief network: +1,166 [+971, +1,360].
     - Single library: +1,033 [+800, +1,266].
     - Recurrent TD3: +1,273 [+1,064, +1,482].
     - VariBAD-style: +1,760 [+1,586, +1,934].
     - Label-trained network: +1,924 [+1,642, +2,206].
  2. **lit:** no learner beats SIW; every interval of SIW minus the learner reaches 0 or above.
     - Belief network: −89 [−338, +159].
     - Single library: +129 [−300, +559].
     - Recurrent TD3: +1,209 [+847, +1,570].
     - VariBAD-style: +402 [+107, +698].
     - Label-trained network: −85 [−397, +226].
     - Recurrent TD3 at 3× budget: −32 [−263, +198].
  3. **lit:** SIW is within 1.4% of the oracle (3,274 against 3,319).
- **Exploratory:**
  - The recurrent agent is budget-limited: 2,065 at 1×, 3,307 at 3×, level with SIW.
  - Giving a network the true regime during training does not help it. It ties the belief network in 'lit' and collapses in 'hard' (−262), presumably because it was trained on clean labels and is deployed on uncertain beliefs.
  - VariBAD-style collapses in 'hard' (−98), as in development.
- **Reading for the paper.** On the standard benchmark, SIW is as good as the strongest learners and the meta-RL baselines (given enough budget) while staying interpretable. Where mistakes are costly and identification is slow, it beats all of them by 1,000–1,900 per episode. Plan items A1, A6(i) and A6(ii) are done.

## 2026-10-30 — R1 (real-data hedging, plan item 1) calibration plan: smile-dynamics regimes and minimum-variance hedges, before computing any regime-conditional result

- **Why this design.** The supervisor summary's first next step is a real-data hedging comparison whose regimes are chosen for their effect on the hedge. What earlier real-data work established:
  - D3: volatility regimes had no out-of-sample decision value for hedges fitted to CVaR50. Those fits learned the training years' drift, and so did the learned hedgers (fat test tails against delta).
  - D3's calibration had one robust finding: the minimum-variance hedge (least squares on training terminal P&L, spot only) beats the plain delta hedge on validation. CVaR5 improved +9.4% for European calls and +24.0% for Asian calls, means over underlyings computed from `results/d3_option_calibration/validation_metrics.csv`. Its volatility-regime version did not help (−3.6%).
  - Literature:
    - Hull & White (2017, *J. Banking & Finance*): the minimum-variance delta adds a vega term, δ + φ(a + bδ + cδ²) with φ = ν/(S√τ). The term captures how implied volatility moves with the spot.
    - Alexander, Rubinov, Kalepky & Leontsinis (2012, *J. Futures Markets*): regime-dependent smile-adjusted deltas built on Markov-switching models give out-of-sample hedging errors about 50–60% of implied Black–Scholes errors (FTSE 100 options, 16.5 years), with larger gains in volatile markets.
  - So the regime with a plausible decision value is *how implied volatility moves with the spot* (smile dynamics: sticky strike, sticky delta or sticky tree, in Derman's terms), acting on the vega correction. The level of volatility, D3's regime, is not that regime.
- **One-step theory (stated before computing).** For a variance objective, regime i's best hedge is h_i* = E[ΔV ΔS | i] / E[ΔS² | i], and E[(ΔV − h ΔS)² | i] = k_i (h − h_i*)² + const with k_i = E[ΔS² | i]. Under a belief b, the Bayes one-step hedge is therefore Σ b_i k_i h_i* / Σ b_i k_i: SIW's stakes blend with stakes k_i, and no information term, since the hedge does not change what is observed. Probability averaging is biased toward the calm regime by the variance ratio.
- **Data and splits.** The study's panel, unchanged: ten underlyings, European calls (primary) and Asian calls (secondary), each episode following one listed call for 20 trading days. Only train (episodes in 2005–2018) and validation (2019–2021) are used. No episode or day after 2021-12-31 enters any fit, filter or score in this calibration.
- **Hedges** (spot only, the study's accounting with costs and position bounds ±1, as in D3; δ, ν and τ are the listed call's OptionMetrics delta, vega and time to expiry, and φ = ν/(S√τ)):

  | Hedge | Rule |
  |---|---|
  | delta | h = δ |
  | mv | h = δ + φ(a + bδ + cδ²); (a, b, c) by least squares on training episodes' terminal offsets (minimum variance of the hedged P&L; costs and bounds ignored in the fit, as D3's `fit_mv`) |
  | hw | same form; (a, b, c) by Hull & White's daily regression of (Δf − δΔS) on φΔS(1, δ, δ²) over the distinct (listed call, day) pairs of training episodes |
  | regime versions | h = δ + φ Σ_i ω_i,t (a_i + b_iδ + c_iδ²), the 3R coefficients fitted by the same estimator with the rule's weights ω |

- **Regime models** (per underlying, fitted on 2005–2018 days only; the belief at a decision day uses data up to and including that day):
  - **V (volatility, the reference):** A5/D3's 2-state Gaussian HMM on CRSP daily log returns; k_i = the HMM variance.
  - **S (smile dynamics, the new candidate):** a 2-state Markov switching regression (`SwitchingRegression.fit_em`, `fix_A=0`, regime-specific noise, 10 starts, seed 0, best training likelihood).
    - y_t is the mean day-t change in implied volatility of the distinct listed calls observed on days t−1 and t with δ_{t−1} in [0.3, 0.7].
    - y_t = g_z r_t/√τ̄_t + d_z + σ_z ε, where r_t is the spot log return and τ̄_t the mean time to expiry of those calls.
    - Days without such a call are skipped, and a decision day without an observation uses the last belief.
    - k_i = the belief-weighted mean of r_t² over training days.
- **Combination rules** (D3's): MAP (ω = one-hot most likely regime); avg (ω = b); stakes (ω_i = b_i k_i / Σ_j b_j k_j, SIW here).
- **Score:** validation CVaR5 of terminal offsets (primary metric); CVaR50, standard deviation and mean secondary.
  - Pooled relative change = the mean over the ten underlyings.
  - 95% paired circular block bootstrap (block 20, 2000 replicates, block starts shared across underlyings), with the new seed 20261031.
- **Primary quantity: V_S** = pooled relative validation CVaR5 change of mv with regime model S and the stakes rule over mv blind (European calls). Also reported:
  - V_V, the same for regime model V;
  - the MAP and averaging rules, and stakes against averaging;
  - hw versions;
  - mv and hw blind against delta;
  - Asian calls;
  - calm-start and volatile-start episodes;
  - the fitted coefficients and the implied vega correction per regime.
- **Decision rule.**
  - A regime model has material decision value if its V ≥ +2% and the interval excludes 0. If both are material, the larger V is selected for the learning comparison.
  - If S is material, R1's learning comparison is pre-registered next, with:
    - **Arms:** per-regime ProtoHedge libraries combined by SIW; single-library ProtoHedge; Deep Hedging, with and without the belief; delta; hw and mv blind; and the regime-switching analytic hedge (Alexander-style).
    - **Training objective:** the least-squares/variance objective that generalised here.
    - **Test:** the study's test years plus January–August 2025 data never used by any study, reported separately.
  - If neither is material, smile-dynamics regimes join volatility regimes as a documented null for single-asset spot hedging. The real-data next step then moves to plan item 2.
- **Expectation, written now.**
  - mv and hw blind beat delta on validation, since D3 found this for mv without the vega term.
  - V_S is uncertain. Alexander et al. found large gains over implied BSM, but their comparison was not against a regime-blind minimum-variance delta, which is the bar here.
  - Stakes should beat averaging if regime hedges differ, because k_vol/k_calm is 3.5–17.5 on this panel.
- **Code and outputs:** `scripts/r1_smile_calibration.py`. Only aggregates go to `results/r1_calibration/`; licensed data stays outside the repository.

## 2026-10-30 — R1 calibration, implementation amendment: a noise floor for the smile-regime EM

- **What happened.** The first run stopped at TLT, the sixth underlying. In one EM start, a regime's noise collapsed to 0 onto a few points: the likelihood diverges and least squares fails ("SVD did not converge"). TLT has no spot–vol relation (OLS slope +0.001), which makes this collapse easy.
  - Before the stop, the log had printed per-underlying validation CVaR5 for AAPL, IWM, NVDA, QQQ and SPY. No pooled quantity or interval was computed.
- **Amendment (numerical only):**
  - `SwitchingRegression.fit_em` gets an optional `sigma_floor`, off by default, so earlier experiments are unchanged; a test shows identical fits when the floor does not bind.
  - A start that still fails numerically is skipped.
  - R1 uses a floor of 0.1 × the standard deviation of the underlying's training series. That floor does not bind for the regimes fitted so far: the lowest fitted noise was 0.0068 for SPY, against a floor of 0.0013.
- Model, rules, primary quantity and decision rule are unchanged.

## 2026-10-30 — R1 calibration outcome: smile-dynamics regimes have no out-of-sample decision value for the spot hedge either

- **Primary: V_S = −2.1% [−7.3%, +1.4%]**, with 3/10 underlyings improved, so the decision value is **small** by the pre-registered rule. V_S is the minimum-variance hedge with smile regimes and SIW's stakes weights against the regime-blind minimum-variance hedge, in validation CVaR5 for European calls.
- **Volatility regimes, same hedge: V_V = −5.0% [−7.4%, −1.9%]**, 1/10 improved, so conditioning hurts. No regime model is selected.
- **The regimes are real and point the expected way.**
  - In 9/10 underlyings, the high-noise smile regime has a steeper spot–vol slope, as sticky-tree behaviour in turbulent markets predicts: SPY −0.116 → −0.185, XLE −0.087 → −0.220, XLF −0.158 → −0.251. TLT's slope changes sign.
  - Hull & White's daily regression gives regime corrections in the same direction (SPY −0.144 vs −0.218 per unit φ).
  - The high regime covers 10–27% of validation days. Its beliefs correlate +0.23 to +0.62 with the volatility regime's.
- **Why there is no value.** At δ ≈ 0.5, φ ≈ 0.4, so the regimes' best hedge ratios differ by only about 0.02–0.03. By the one-step identity in the plan, knowing the regime is worth Σ b_i k_i (h_i* − h)², which is negligible next to the hedging error at these gaps. Estimation noise in the regime-specific coefficients outweighs it: the terminal-fit coefficients swing far more across regimes than the daily ones, for example NVDA −0.053 / +0.517.
- **Regime-blind references** (validation CVaR5, European calls, means over underlyings):

  | Hedge | CVaR5 |
  |---|---|
  | unhedged | −0.162 |
  | delta | −0.089 |
  | Hull & White daily fit | −0.093 |
  | minimum variance, Hull & White form | −0.086 |
  | D3's linear minimum variance | −0.082 |

  - The Hull & White form fitted to terminal variance beats delta, +4.9% [+0.3, +7.5].
  - Hull & White's own daily estimator is worse than delta on European calls (−3.5% [−7.4, −0.7]).
  - D3's linear minimum-variance hedge remains the best simple hedge, +9.4% over delta.
- **Stakes against averaging:** −0.4% (smile) and −0.9% (volatility). When the regime hedges differ mostly by noise, weighting the volatile regime more amplifies its noisier coefficients.
- **Decision (pre-registered):** smile-dynamics regimes join volatility regimes as a documented null for single-asset spot hedging. No R1 learning comparison is predicted to show a regime gain on this design, and the real-data next step moves to plan item 2.
- **Reading for the paper.** On real options, regimes that are statistically clear (volatility level, smile dynamics) *shade* the best hedge but do not change it materially. The theory predicts that regime knowledge then has little decision value, and three real-data checks agree (D3, X4, R1). Regime awareness should pay where regimes flip the action or its stakes, as in the correlation-sign market (D2) and the robot tasks. The real-data application has to be chosen for that property.

## 2026-10-30 — R2 (real-data application, plan item 2) calibration plan: hidden price regimes and battery arbitrage on public electricity prices, before computing any regime-conditional result

- **Why this domain.** R1 showed that statistically clear regimes need not change the best action. Plan item 2 asks for a domain where regimes clearly change the right action.
  - In South Australia's wholesale market, prices go negative in solar gluts and jump to the price cap in scarcity. A battery should charge in the first case and discharge, or hold charge, in the second.
  - Training years only (descriptive, no regimes): negative prices in 6.8% → 23.8% of half-hours (FY2020 → FY2023); prices above $300 in 0.8% → 9.3%. Negative runs last 3 h on average; runs above $300 about 2.75 h. Mean price by hour has a midday trough (about $25) and an evening peak (about $180).
  - Related work: regime-switching price models with base and spike states (Weron and co-authors), regime-weighted price forecasts for battery scheduling (arXiv 2508.00040), and RL bidding on NEM data. None combines regimes with interpretable, case-based dispatch.
- **Data:** AEMO's public price-and-demand files, region SA1, prices only. 5-minute prices from October 2021 are averaged within each half-hour.
  - Train: 2019-07-01 to 2023-06-30 (FY2020–FY2023).
  - Validation: FY2024 (2023-07-01 to 2024-06-30).
  - Test: 2024-07-01 to 2025-09-30. Not downloaded and untouched until a learning comparison is pre-registered.
  - The other four NEM regions are a later breadth check.
- **Battery:** 1 MW / 2 MWh; round-trip efficiency 85% (√0.85 each way); throughput cost $10 per MWh discharged; state of charge in [0, 2] MWh, carried across days, starting at 1 MWh.
  - The power for half-hour t is committed using prices up to t−1 and is paid at the realised price p_t.
- **Policies.** All except perfect foresight re-solve every half-hour a 24-hour linear program over a price forecast and apply the first step:

  | Policy | Forecast |
  |---|---|
  | pf | perfect foresight over the whole period (upper bound) |
  | profile | training mean price by half-hour of day |
  | ar (the strong regime-blind policy) | y = asinh(p/50) − m(half-hour), with m the training mean; AR(1) on y fitted on training; E[p_{t+h}] = 50 sinh(m + ρ^{h+1} y_{t−1}) e^{s_h²/2} (lognormal-type correction, s_h² the forecast variance of y) |
  | regime | a 3-state Gaussian HMM on y (base, lower and upper spike states, as in the regime-switching price literature), fitted on training by EM (10 starts, seed 0); E[p_{t+h}] = Σ_i (b_{t−1} T^{h+1})_i 50 sinh(m + μ_i) e^{σ_i²/2} |
  | regime_map | the most likely regime's forecast (exploratory) |

  - With a linear reward, the belief-weighted forecast is the Bayes-consistent choice, and it equals SIW's regret-form stakes here. There is no information term, because the battery does not move prices.
- **Primary quantity: V_R** = relative validation profit of regime over ar, (profit_regime − profit_ar) / |profit_ar|.
  - 95% interval: a paired moving-block bootstrap over validation days (block 7 days, 2000 replicates, seed 20261030).
  - Also reported: regime and ar against profile, each policy's share of perfect-foresight profit, profit by month, and regime_map.
- **Other checks, from the PDF's plan item 2:**
  - Regime-specific policies differ: the perfect-foresight action by hour of day, split by the training days' smoothed most likely regime.
  - Regimes are identifiable: expected state durations, and agreement between filtered and smoothed most likely regimes on validation.
- **Decision rule.**
  - Material if V_R ≥ +5% and the interval excludes 0. Then a learning comparison is pre-registered next, with:
    - **Arms:** per-regime case libraries combined by SIW; single library; deep RL with and without the belief; the MPC policies above; perfect foresight.
    - **Test:** the untouched test period, plus the other regions.
  - Otherwise the regime's value beyond a persistence forecast is small, and this design is documented as a null.
- **Expectation, written now.** ar already captures short-run persistence. regime adds state-dependent persistence and spike-state tails. V_R is uncertain and plausibly 0–10%.
- **Code and outputs:** `scripts/r2_battery_calibration.py` and `scripts/fetch_aemo_prices.py`. Data go to `data_public/aemo/` (git-ignored, public); aggregates to `results/r2_calibration/`.

## 2026-10-30 — R2 calibration outcome: price regimes are clear and change the best dispatch, but add little beyond the latest price

- **Primary: V_R = +1.7% [−2.4%, +4.9%]**, with 206/366 validation days better. The decision value is **small** by the pre-registered rule. V_R is the regime-forecast policy against the AR-persistence policy, in validation profit.
- **Validation profit, FY2024** (1 MW / 2 MWh battery):

  | Policy | Profit | Share of perfect foresight |
  |---|---|---|
  | perfect foresight | $267,805 | 100% |
  | regime | $151,461 | 56.6% |
  | regime_map | $150,241 | 56.1% |
  | ar | $148,986 | 55.6% |
  | profile | $134,647 | 50.3% |

  - ar beats profile by +10.6% [+0.6, +31.0], and regime beats profile by +12.5% [+3.8, +29.3]. Regime-weighted forecasts beat the most likely regime's by +0.8% [+0.1, +1.8].
- **The regimes are real, identifiable and action-relevant.**
  - A 3-state HMM on deseasonalised asinh prices finds three states (training shares and smoothed means):

    | State | Share | Mean price | Negative | Above $300 |
    |---|---|---|---|---|
    | base | 45% | $58 | | |
    | high | 28% | $221 | | 15.9% |
    | oversupply | 26% | −$21 | 57% | |

  - Expected durations are 8–11 h. Filtered and smoothed most likely states agree on 91% of validation half-hours.
  - Perfect-foresight dispatch differs by state: at 07:00–09:00 it discharges in the high state and charges in the oversupply state.
- **Reading.** The price itself reveals the regime almost immediately. So a regime-blind policy that conditions on the latest price (ar) already carries nearly all the regime's information. This is the fast-identification case: the easy robot worlds, where SIW ties the learners, and P7–P10, where a regime that is nearly observable through the state adds little over the state itself. What separates perfect foresight from every causal policy (44% of profit) is spike timing, which no regime model predicts here.
- **Decision (pre-registered):** documented null; no R2 learning comparison on this design.
- **Pattern across the real-data checks.**

  | Check | Regimes identifiable? | Do they change the action? | Value beyond a strong regime-blind policy |
  |---|---|---|---|
  | D3, volatility | yes | only shade it | none |
  | R1, smile dynamics | yes | only shade it | none |
  | X4, allocation | yes | | none |
  | R2, battery | yes, almost immediately | yes | small |

  The settings where SIW wins clearly combine *slow* identification with regimes that change the action and asymmetric stakes; the robot hard worlds have all three. A real-data application has to be chosen for those properties, ideally with actions that affect what is observed (for example, inventory with censored demand). That choice is the researcher's.

## 2026-11-06 — A2 confirmation outcome: 6 of 6 met. On Ant with four hidden directions, horizon SIW beats every rule and both learners in the hard world and is not beaten in the easy one

- **Run:** fresh seeds 110–119, 100 test episodes. 126.8 h on 5 workers; finished 2026-11-05 03:26.
- **Gate:** each direction's library is within 15% of the reference (r0 3,748 vs 4,261; r1 3,526 vs 3,726; r2 3,761 vs 3,675; r3 3,804 vs 3,643).
- **Hard world** (slow identification, costly wrong direction), mean return:

  | Agent | Return |
  |---|---|
  | horizon SIW | 1,778 |
  | one-step SIW | 1,268 |
  | stakes blend | 1,200 |
  | cost-sensitive MAP | 1,031 |
  | single library | 1,000 |
  | averaging | 982 |
  | belief network | 938 |
  | MAP | 911 |
  | oracle | 2,307 |

  - SIW against the other rules: MAP +867 [+705, +1,028]; cost-sensitive MAP +747 [+565, +929]; averaging +796 [+666, +926].
  - Horizon information against one-step: +510 [+332, +688].
  - SIW against the learners: belief network +840 [+664, +1,015]; single library +777 [+609, +945].
  - SIW beats every learner in every seed.
- **Easy world:** SIW 2,468 against the oracle's 2,395, so within 5%; SIW is above the oracle, presumably because the oracle uses the same direction-conditioned libraries with no probing benefit. No learner beats SIW: belief network +1,345 [+1,071, +1,619]; single library +833 [+316, +1,349]. Averaging (2,507) and the stakes blend (2,492) are level with SIW here.
- **Horizons chosen on development episodes:** easy mostly H = 1 (5/10 seeds); hard mostly H = 20 (6/10). So the selection uses longer horizons exactly where identification is slow, as the development runs suggested.
- **Reading.** The four-regime result replicates HalfCheetah's pattern on a second robot with R = 4. Where mistakes are costly and identification is slow, SIW beats every rule and learner by roughly 750–870. In the easy world it is not beaten. The horizon form of the information term is needed when one step of probing reveals too little (+510). Plan item A2 is done.

## 2026-11-06 — R3 (real-data hedging, rebuilt) pre-registration: fix the hedgers on the corrected panel, then compare regime-aware ProtoHedge with the strongest hedgers, before any R3 run

- **Why.** Three things learned since D3 change the real-data hedging design:
  1. Hedgers trained on CVaR50 learn the training years' drift. On D3's test years they carried about 40% more tail risk than delta hedging, while a least-squares minimum-variance hedge beats delta out of sample (R1).
  2. The repo holds the researcher's corrected panel (`CORRECTED_PANEL`, schema v3).
     - Tickers: SPY, QQQ, IWM, XLF.
     - Accounting: a fixed listed call is the liability, premium included and marked at the episode end. Hedge gains are self-financing CRSP total returns at 2 bp per unit traded, including liquidation.
     - Coverage: 1999 to August 2025. So 2025 is a window that no ProtoRL analysis has used.
  3. R1's regime ceiling is small, so the realistic goal for regime-aware ProtoHedge on this decision is to match the best hedgers while explaining its actions. The goal is not a large tail gain.
- **Data and splits:** the researcher's corrected protocol, unchanged.
  - Splits by calendar date, purging any episode that crosses a boundary:

    | Split | Window | Use |
    |---|---|---|
    | train | episodes ending before 2016 | fitting |
    | val | 2016–2018 | checkpoint selection |
    | analysis | 2019–2021 | development: selects the training recipe |
    | calibration | 2022–2024 | confirmation; previously inspected through D3's v2 panel with different accounting, flagged |
    | test | from 2025 | confirmation; never used by ProtoRL |

  - Episode counts (train / val / analysis / calibration / test): SPY 1,379 / 387 / 348 / 388 / 104; QQQ 1,069 / 373 / 373 / 453 / 107; IWM 1,561 / 415 / 445 / 430 / 109; XLF 1,300 / 339 / 392 / 348 / 94.
- **Objective:** the corrected protocol's OCE CVaR5 (λ = 19) of the net gain. Adam with learning rate 1e-3, 110 epochs, batch 64; the checkpoint is chosen by the validation objective. Seeds are the protocol's: 1234, 2025, 31415, 27182.
- **Hedgers** (all spot only):

  | Arm | What it is |
  |---|---|
  | delta | analytic, h = the listed call's delta |
  | mv | analytic, least-squares minimum-variance hedge in (δ, δ·τ, 1) fitted on train; the best simple hedge in R1 |
  | mv_regime | analytic, mv with volatility-regime-specific coefficients, stakes weights (the regime-switching benchmark, Alexander-style) |
  | dh | Deep Hedging: 3 × 20 softplus network on (position, δ, log moneyness, time left, implied vol) |
  | dh_belief | dh with the volatility belief as an input |
  | proto | static ProtoHedge: K = 100 cases, the k-means medoids of training states visited by the delta hedge, standardised; responsibilities are the softmax of negative squared distances with a learned temperature; trainable bounded case actions |
  | proto_belief | proto with the belief as a case coordinate |
  | proto_regime (ours) | one 100-case library per volatility regime, cases split by the most likely regime; combined by SIW, which here is the stakes blend, weights ∝ b_i σ_i² |

  - Volatility regimes are A5/D3's 2-state Gaussian HMM on CRSP daily total returns fitted before 2016, with the causal belief from returns up to the decision day.
- **Training recipes** (selected on the analysis window, per family):
  - **study:** raw gains, positions output directly.
  - **dn (drift-neutral):** training and validation spot gains use S_t (RET_{t+1} − μ̂), with μ̂ the mean training daily total return. Holding spot then earns nothing on average, so the hedger cannot profit by betting on the trend.
  - **res:** dn, plus position = mv + the learned output. Outputs are initialised at 0 and carry an L2 penalty 0.01 · mean (h − h_mv)², so the learner departs from the minimum-variance hedge only where the data support it.
  - **Selection rule:** for each learned family (dh, proto, proto_regime, and the belief controls), carry forward the recipe with the best pooled analysis-window CVaR5 (mean over tickers and seeds). Ties within 0.5% go to the simpler recipe, in the order study < dn < res.
- **Confirmation window:** calibration and test together (2022 to August 2025, 1,898 episodes); 2025 is also reported alone.
  - Pooled relative CVaR5 change = the mean over tickers of seed-averaged CVaR5.
  - 95% interval: a paired moving-block bootstrap (block 20, 5,000 replicates, seed 20261106), as in the researcher's protocol.
- **Predictions** (selected recipes):
  - **P1 (the fix):** the selected proto beats proto under the study recipe: the CVaR5 change is above 0 and the interval excludes 0.
  - **P2 (competitive):** proto_regime is non-inferior to dh: the lower bound is above −5%.
  - **P3 (competitive with classical hedging):** proto_regime is non-inferior to mv, lower bound above −5%.
  - **Exploratory:**
    - proto_regime against proto (expected ≈ 0, from R1 and D3);
    - the belief controls;
    - mv_regime against mv;
    - against delta;
    - 2025 alone (it includes the April 2025 shock);
    - calm-start and volatile-start episodes;
    - for interpretability, which cases carry the decisions in volatile against calm periods.
- **Implementation:** a lean trainer, `scripts/run_r3_hedging.py`.
  - It reproduces the corrected world's accounting from the v3 tensors. A gate checks that the delta hedge's net gains match an independent recomputation from the npz fields to 1e-6.
  - Differences from the researcher's moving-prototypes code, stated: cases come from states visited by the delta hedge (D3's source), not a trained network's; there is no shared projection network.
- **Data policy:** inputs are licensed. Per-episode outputs and models go outside the repository (`~/deephedging/.deephedging_real_runs/protorl_r3`); only aggregates are committed.

## 2026-11-06 — R3 implementation notes and a disclosed slip, before the full run

- **Accounting gate passed.** With the delta hedge, net gains computed by `run_r3_hedging.py` match the corrected world's own tensors to within 5e-8 on every episode of SPY, QQQ, IWM and XLF (float32 rounding). Stored in `results/r3/gate.json`.
- **Disclosed slip.** The first smoke test (SPY, seed 1234, recipe res, 3 epochs) printed every window's metrics, including calibration and the 2025 test, for SPY's analytic hedges and two 3-epoch models. The design had been frozen and committed beforehand (commit ebea5ae) and is unchanged. Smoke runs now print only training and validation quantities, and progress lines show validation CVaR5 only.
- **Timing:** about 0.3 s per epoch per model, so the full 240 models take well under an hour on 5 workers.

## 2026-11-06 — R4 (real-data application, inventory with censored demand) calibration plan, before computing any regime-conditional result

- **Why this domain.** The real-data pattern (D3, R1, R2, X4) says SIW should win where all of the following hold:
  - regimes are slow to identify;
  - they change the right action;
  - mistakes are lopsided;
  - ideally, actions change what is observed.

  A retailer stocking items with shifting demand has all four. When it stocks out it sees only its sales, so stocking more reveals demand that a stockout hides. There is also a known trap: a policy that stocks low stops learning. This is SIW's information term in an operations setting, and it is the setting of the Bayesian censored-newsvendor literature (Lariviere & Porteus 1999; Ding, Puterman & Bisi 2002, "stock more to learn").
- **Data:** the public M5 Walmart sales data (daily unit sales, 30,490 item–store series, 2011-01-29 to 2016-05-22, through `sales_train_evaluation`). Downloaded to `data_public/m5/`, git-ignored, research use.
  - Train: 2011-01-29 to 2013-12-31 (1,068 days).
  - Validation: 2014.
  - Test: 2015-01-01 to 2016-05-22. Not read by this calibration.
  - Real daily sales are treated as demand. The censoring is simulated by each policy's own stock (trace-driven simulation).
- **Series:** 200 item–store series drawn with seed 0 from the 1,047 whose mean daily sales over the last two training years lie in [3, 30) and whose longest zero run there is at most 14 days (continuously sold).
- **Decision:** a perishable daily newsvendor.
  - Each day, the stock q_t is chosen with information up to t−1.
  - Cost = h (q − D)⁺ + p (D − q)⁺ with h = 1 and p = 4, a critical ratio of 0.8.
  - The policy observes sales min(D, q) and whether it stocked out.
- **Regime model** (per series, fitted on training days from the first sale onward):
  - A 3-state Poisson HMM with a multiplicative weekday profile: D_t ~ Poisson(λ_z s_wday).
  - The profile is the training mean by weekday over the overall mean.
  - The states are fitted by EM on uncensored training sales (10 starts, seed 0).
  - In validation, the filter uses the censored likelihood: the Poisson pmf when sales < q, and P(D ≥ q) on a stockout.
- **Policies:**

  | Policy | Stock rule |
  |---|---|
  | blind | the 0.8-quantile of training demand for that weekday |
  | es | exponential smoothing of observed sales with the weekday profile; q = 0.8-quantile of Poisson(level × s_wday); α from {0.05, 0.1, 0.2, 0.3} chosen on uncensored training sales (standard practice: sales are used as demand) |
  | es_cens | es with the usual unconstraining fix: on a stockout day the level is updated with max(sales, forecast) |
  | avg | the belief-weighted average of the per-regime 0.8-quantiles |
  | map | the most likely regime's quantile |
  | stakes | the 0.8-quantile of the predictive mixture Σ b_i Poisson(λ_i s): the exact one-step Bayes stock, which is SIW's regret-form stakes action |
  | siw | argmin over q of [expected mixture cost(q) − κ c̄ I(z; observation \| q)]; I is the exact mutual information between regime and censored observation; c̄ is the stakes action's expected cost (so κ is dimensionless); κ ∈ {0.25, 0.5, 1, 2, 4} chosen by in-sample simulation on the training period |
  | full_info | stakes with uncensored demand observed (the cost of censoring) |

  - Regime rules use the one-step predicted belief b_{t|t−1}.
- **Primary quantity: V_inv** = relative validation cost reduction of siw over the better of es and es_cens, the better one being chosen on the training period.
  - Pooled = total cost over series.
  - 95% interval: a bootstrap over series (2,000 replicates, seed 20261106).
  - Also reported: siw against stakes (the value of the information term), stakes against avg and map, the gap to full_info, the share of days at the trap (q = 0 or the lowest regime's quantile while a higher regime is true), and results by volume tercile.
- **Decision rule.**
  - Material if V_inv ≥ +5% and the interval excludes 0. Then a learning comparison is pre-registered next, with per-regime case libraries + SIW against deep RL with and without the belief, the policies above, and the untouched test period.
  - Otherwise this design is documented as a null.
- **Expectation, written now.**
  - stakes and siw beat avg and map, which is the stakes effect.
  - siw beats stakes mainly on low-volume series, where censoring hides the most. This is the information effect, and its size is uncertain.
  - es_cens is the real bar. V_inv plausibly lies between 0% and 15%.
- **Code and outputs:** `scripts/r4_inventory_calibration.py`; aggregates go to `results/r4_calibration/`.

## 2026-11-06 — R4 calibration outcome: material by the rule, but the gain comes from tracking the regime, not from SIW's rule

- **Primary: V_inv = +24.8% [+18.7%, +30.8%]**, with 147/200 series better. This is **material** by the pre-registered rule. V_inv is SIW's validation-cost reduction over es_cens, the better forecaster on the training year.
- **Validation cost, 2014** (200 series):

  | Policy | Cost | Stockout days | Mean stock | Days with no stock |
  |---|---|---|---|---|
  | averaging | 477,767 | 23.8% | 8.8 | 0% |
  | full_info | 484,631 | 20.0% | 9.7 | 0.17% |
  | stakes | 487,818 | 19.6% | 9.8 | 0.09% |
  | SIW | 489,393 | 19.1% | 9.9 | 0.01% |
  | MAP | 513,641 | 28.9% | 8.3 | 2.05% |
  | blind weekday quantile | 604,212 | 16.8% | 11.2 | 0% |
  | es_cens | 650,985 | 52.6% | 5.6 | 16.87% |
  | es | 665,733 | 54.1% | 5.6 | 19.78% |

- **Attribution.**
  1. The gain is in tracking the regime with the censored filter. Stakes alone gives +25.1% over es_cens, and every regime rule beats both forecasters and the static quantile (SIW against blind: −19%).
  2. The forecasters fall into the censoring trap. Exponential smoothing on sales underestimates after stockouts, stocks less, sees only capped sales, and ends at zero stock on 17–20% of days; the unconstraining fix barely helps. The regime filter's censored likelihood and Markov dynamics keep the stock positive (0.01–0.17% of days at zero). This is a real-data instance of the trap in the theory.
  3. SIW's own terms add nothing here:
     - Information term against stakes: −0.3% [−0.5, −0.1].
     - Censoring costs SIW only 1.0%, measured as full_info against SIW.
     - Averaging beats stakes by 2.1% [0.4, 3.8], most in the high-volume tercile. That is model misspecification: the Poisson-HMM mixture has a fatter right tail than real demand, so its exact 0.8-quantile overstocks.
     - MAP is 5.0% [2.5, 7.2] worse than stakes, the stakes effect.
  4. The fitted "regimes" are short: median daily stay probabilities 0.59 / 0.81 / 0.66 for states with median means 0.75 / 5.4 / 12. They mostly capture day-to-day overdispersion and zero-sales spells, not long demand regimes. Identification is therefore fast relative to their duration, which is where the theory predicts the rule matters little.
- **Reading.**
  - On real retail data, tracking a hidden demand state with a stockout-aware Bayes filter is worth about 25% against standard adaptive forecasting, and avoids that forecasting's censoring trap.
  - Among combination rules on this design, only MAP is clearly worse.
  - SIW's distinctive gains are not shown here.
  - The baselines are also weaker than a reviewer would accept: Poisson exponential smoothing loses to the static weekday quantile.
- **Decision.**
  - A learning comparison is warranted by the rule, with stronger regime-blind baselines: an adaptive empirical-quantile forecaster and quantile regression on lagged sales, both censoring-aware; deep RL with and without the belief; per-regime case libraries combined by SIW.
  - Before it, the design must be checked on training and validation data for where the rule should matter by the theory: longer-lived regimes, higher stakes ratios, lead times. That check is pre-registered separately.

## 2026-11-06 — R4b pre-registration: a dose–response test of SIW's information term on real demand, before running it

- **Question.** Does SIW's information term pay on real data where the theory says it should? Stocking low makes the sales censored, so the value of stocking more to learn should grow as volume falls and as the critical ratio falls (stock is lower relative to demand). R4, at critical ratio 0.8 and mean daily sales 3–30, found no information value (−0.3%).
- **Design** (train and validation only; same model, filter, policies and selection as R4):
  - **Volume groups:**
    - *mid*: R4's 200 series (mean 3–30);
    - *low*: 200 new series drawn with seed 0 from the 2,073 with mean daily sales in [0.5, 3) over the last two training years and no zero run above 14 days.
  - **Critical ratios** 0.5, 0.65 and 0.8, with h = 1 and p = 1, 1.857 and 4.
  - **κ grid** {0, 0.1, 0.25, 0.5, 1, 2}, chosen per group and ratio on the last training year. With κ = 0 included, SIW cannot be worse than stakes by construction of the grid; it can only be selected equal.
- **Primary quantity:** G = SIW's validation-cost reduction over stakes, in the low group at ratio 0.5, with a 95% bootstrap interval over series.
- **Predictions:**
  - **Q1:** G > 0 and the interval excludes 0.
  - **Q2:** within the low group, the information gain at ratio 0.5 ≥ the gain at 0.8.
  - **Q3:** at each ratio, the low group's information gain ≥ the mid group's.
- **Also reported:** zero-stock (trap) days for every rule; averaging and MAP against stakes; the forecasters.
- **Expectation, written now.** Q1 is uncertain, because the fitted states are short-lived and identification is fast. Q2 and Q3 follow the theory's direction if any information value exists.
- **Code:** `scripts/r4_inventory_calibration.py` with options for the group, ratio and κ grid. The R4 configuration is unchanged.

## 2026-11-06 — R4b outcome: 1 of 3; SIW's information term does not pay on real demand, but tracking the regime and the stakes term do

- **Pre-registered:** 1/3 checks hold.
  - **Q1 fails.** In the low-volume group at ratio 0.5, the training year selects κ = 0, so SIW equals stakes: +0.00%.
  - **Q2 holds, trivially:** +0.00% vs −0.06%.
  - **Q3 fails.** At ratio 0.65, low −0.24% vs mid 0.
  - Across all six group-by-ratio settings, the information term's best effect is 0 and it is otherwise slightly negative (−0.06% to −0.32%).
- **What does pay** (validation 2014; 95% bootstrap intervals over series; all intervals exclude 0 unless noted):

  | Group, ratio | SIW vs es_cens | SIW vs blind | stakes vs MAP | stakes vs averaging |
  |---|---|---|---|---|
  | low, 0.5 | +7.0% | +7.6% | +5.2% | +5.0% |
  | low, 0.65 | +12.2% | +7.5% | +4.2% | +1.3% |
  | low, 0.8 | +14.7% | +7.0% | +4.5% | −0.8% (n.s.) |
  | mid, 0.5 | +28.0% | +18.2% | +6.7% | +4.3% |
  | mid, 0.65 | +24.9% | +18.6% | +4.9% | −0.3% (n.s.) |
  | mid, 0.8 | +24.8% | +19.0% | +5.0% | −2.1% |

  - es_cens is the adaptive forecaster; blind is the static weekday quantile.
  - Stakes beats MAP everywhere. Stakes beats averaging where the cost ratio is low.
  - The adaptive forecaster sits at zero stock on 17–83% of days (the censoring trap). The regime rules do so far less, except where zero stock is actually optimal: low volume at ratio 0.5, where the static quantile also stocks nothing 25% of the time.
- **Reading.**
  - On real retail demand, the regime belief with a stockout-aware filter carries the gain over standard practice. The stakes form of the rule beats MAP everywhere, and beats averaging when stocking less is optimal.
  - The information term, which wins in the robot tasks and the action-revealed exact-Bayes worlds, does not pay here. Stockouts are themselves informative, and the fitted demand states are short-lived, so identification is fast.
  - The theory's information prediction failed on this data, and it is reported as failed.
- **Next (R4c):** the learning comparison on the untouched test period, with:
  - per-regime case libraries combined by SIW, which reduces to stakes where κ = 0 is selected;
  - stronger regime-blind baselines: an adaptive empirical quantile, and quantile regression on lagged sales;
  - deep RL with and without the belief.

  Pre-registered separately.

## 2026-11-06 — R3 outcome: 0 of 3; on real hedging, regime-aware ProtoHedge does not beat single-library ProtoHedge, and learned hedgers trained on CVaR5 lead the classical hedges

- **Pre-registered:** 0/3 checks hold. All three use the confirmation window 2022 to August 2025, as relative CVaR5 changes.
  - **P1, the recipe fix.** Selected proto (dn) against proto (study): −1.1% [−3.2%, +0.3%]. The drift-neutral recipe does not help. Under the corrected protocol's CVaR5 objective, unlike D3's CVaR50, the study recipe already avoids drift-chasing; study and dn are nearly identical everywhere.
  - **P2.** proto_regime against dh: −17.0% [−45.4%, −6.6%].
  - **P3.** proto_regime against mv: +7.4% [−37.5%, +16.1%]; the lower bound misses the −5% margin.
  - Recipe selection on 2019–2021 chose res for dh and dh_belief, dn for proto, res for proto_belief, and **study for proto_regime**. In the confirmation windows proto_regime under study was its worst recipe (−0.0112 / −0.0183 against res −0.0086 / −0.0160 in 2022–24 / 2025). So the selection on the analysis window transferred poorly for this arm.
- **The pre-registered relative statistic was unstable.** CVaR5 values are small (about −0.01 of the initial spot), and moving-block resamples that drop the clustered tail episodes (2022, April 2025) move the denominator a lot. This produced lopsided intervals such as [−390%, +9%]. A post-hoc check (labelled as such; `results/r3/posthoc_absolute_gaps.csv`) uses the researcher's own primary form, the absolute CVaR5 gap in basis points of the initial spot, with the same bootstrap.

  | Comparison (positive = less tail risk) | 2022 to Aug 2025 | 2025 | Tickers better |
  |---|---|---|---|
  | proto vs dh | −3.6 [−23.9, +12.3] | +21.8 [−27.7, +46.0] | 2/4, 3/4 |
  | proto vs mv | +24.9 [−18.3, +48.8] | +56.2 [−33.6, +79.9] | 4/4, 4/4 |
  | proto vs delta | +54.4 [−6.1, +87.6] | +97.0 [−11.6, +118.0] | 4/4, 4/4 |
  | dh vs mv | +28.5 [−8.1, +52.2] | +34.4 [−36.4, +81.6] | 3/4, 3/4 |
  | mv vs delta | +29.5 [+8.9, +40.5] | +40.7 [+16.9, +45.2] | 4/4, 4/4 |
  | proto_regime (selected) vs proto | −13.3 [−23.4, −2.6] | −27.4 [−38.8, +1.6] | 2/4, 1/4 |
  | proto_regime (res, not selected) vs proto | +8.8 [−7.6, +29.0] | −3.6 [−41.6, +57.6] | 2/4, 2/4 |

- **Means over tickers and seeds** (CVaR5):

  | Arm | 2022–24 | 2025 |
  |---|---|---|
  | proto | −0.0087 to −0.0104 | −0.0154 to −0.0156 |
  | dh | −0.0090 to −0.0112 | −0.0177 to −0.0178 |
  | mv | −0.0088 | −0.0212 |
  | delta | −0.0101 | −0.0253 |
  | unhedged | −0.0453 | −0.0543 |

- **Reading.**
  1. With the corrected protocol's tail objective, learned hedgers no longer have the fat tails that D3 found under CVaR50. Case-based ProtoHedge leads delta and minimum-variance hedging in all four tickers out of sample, especially in 2025, which includes the April shock. The intervals still include 0 because the tail episodes are few and clustered.
  2. Regime awareness does not help real spot hedging. This is consistent with R1 (the regime moves the best hedge ratio by 0.02–0.03) and D3 (−3.8%). Per-regime libraries split the training data and add selection risk; the selected regime arm is significantly worse than a single library.
  3. For the paper: hedging is the real-data case where the theory predicts little regime value (the action barely changes) and the data agree. The real-data regime gain is in inventory (R4, R4b).

## 2026-11-06 — R4c pre-registration: the inventory learning comparison on the untouched test period, before any test data is read

- **Purpose.** This is the real-data headline test. Regime-aware, case-based newsvendor decisions are compared with the regime-blind methods a retailer would actually use, including a gradient-boosted quantile forecaster with and without the belief, on M5 data that no analysis has read (2015-01-01 to 2016-05-22, 507 days).
- **Series and costs:** R4's 200 mid-volume and R4b's 200 low-volume series (400 in all). Critical ratios 0.5 (h = p = 1) and 0.8 (h = 1, p = 4).
- **Fit period:** 2013-01-01 to 2014-12-31, the two years before the test. Choices were made earlier on 2014 with fits on 2012–13 (R4, R4b). SIW's κ is taken from R4b per group and ratio: low 0.5 → 0, low 0.8 → 0.1, mid 0.5 → 0, mid 0.8 → 0.25.
- **Agents** (stock chosen each day with information up to the day before; observations are censored sales and stockout flags):

  | Agent | What it is |
  |---|---|
  | siw_cases (ours) | the 3-state Poisson HMM regime filter (weekday profile; censored likelihood at test) fitted on the fit period, with **case libraries**: for regime i and weekday w, the real fit-period days with that weekday whose smoothed most likely regime is i. Stock = argmin of [mixture newsvendor cost − κ c̄ I], where the mixture is the belief-weighted mixture of the libraries' empirical demand distributions (stakes form) and I is the filter's censored information. Every stock is explained by named past days per regime. |
  | siw_poisson | R4b's rule with Poisson libraries |
  | avg_cases / map_cases | averaging and MAP over the same case libraries (by each library's own quantile) |
  | adaptive_quantile | the critical-ratio quantile of observed sales on the same weekday over the last 8 weeks (common practice) |
  | gbm | `HistGradientBoostingRegressor` (quantile loss at the critical ratio, default settings), pooled over the 400 series. Features: weekday, sales lags 1–7 and the 28-day mean (normalised by the series' fit-period mean), and the stockout share of the last 7 days. Trained on fit-period history (uncensored, as sales histories are used in practice); stock = rounded prediction × series mean. |
  | gbm_belief | gbm with the regime belief's three probabilities as extra features (belief as a feature) |
  | es_cens | R4's forecaster |

- **Primary quantity:** total test cost reduction of siw_cases over gbm, pooled over the 400 series and both ratios, with a bootstrap over series (2,000 replicates, seed 20261106). Success if > 0 and the interval excludes 0.
- **Secondary:**
  - siw_cases against adaptive_quantile, gbm_belief, map_cases, avg_cases and siw_poisson;
  - per group and ratio;
  - zero-stock days;
  - an explanation example.
- **Expectation, written now.**
  - siw_cases beats adaptive_quantile and es_cens clearly (the censoring trap), and beats map_cases.
  - Against gbm it is uncertain. gbm forecasts well but learns from uncensored lags and sees censored ones at test.
  - Against gbm_belief it is open.
- **Code:** `scripts/r4c_inventory_test.py`. Aggregates go to `results/r4c/`; the test period is read only by this run.

## 2026-11-06 — R4c amendment before the test run: a censoring-aware forecaster; rehearsal on validation data

- **Rehearsal.** I ran the full R4c pipeline on validation data only (`--rehearsal`: fit 2012–13, score 2014; no test day read; outputs in `results/r4c_rehearsal/`). It ran without errors.
  - Pooled, case-library SIW beat gbm by +11.1% [+8.5, +13.6].
  - At ratio 0.5, gbm stocked nothing on 83% of days. It learned from uncensored lags and, deployed, sees capped sales: the censoring trap.
  - gbm_belief was the best policy at both ratios: 306k vs siw_cases 309k at 0.5, and 625k vs 657k at 0.8.
- **Amendment (before the test run).** A regime-blind forecaster that only fails through naive training would be a weak bar. I am adding **gbm_cens**:
  - the same model and features;
  - trained on fit-period histories replayed under the blind weekday quantile at the same critical ratio, so its lags are censored sales and its stockout flags are informative;
  - target: the day's demand.

  The primary comparison (against gbm) and every other choice are unchanged. gbm_cens is reported as the strongest regime-blind learner, and gbm_belief as the strongest learner overall.

## 2026-11-06 — R4c outcome (untouched test, 2015-01-01 to 2016-05-22): met; case-based regime-aware inventory matches the strongest learners and beats standard practice by 30–40%

- **Primary (pre-registered):** case-library SIW against gbm, pooled over 400 series and both ratios: **+31.3% [+27.9%, +34.6%]** cost reduction, with 364/400 series better. **Met.**
- **Test cost** (400 series, 507 days):

  | Policy | Ratio 0.5 | Ratio 0.8 | Zero-stock days |
  |---|---|---|---|
  | **siw_cases (ours)** | **412,321** | 884,373 | 28% / 6% |
  | siw_poisson | 412,478 | 876,902 | |
  | avg_cases | 418,899 | 881,588 | |
  | map_cases | 445,156 | 1,031,817 | 32% / 16% |
  | gbm_belief | 452,200 | 862,462 | 46% / 8% |
  | gbm_cens (amendment) | 459,724 | **858,049** | 55% / 1% |
  | adaptive_quantile | 552,970 | 1,579,175 | 69% / 39% |
  | es_cens | 593,260 | 1,310,983 | |
  | gbm | 598,167 | 1,288,373 | 86% / 43% |

- **SIW (case libraries) against each baseline** (cost reduction, 95% bootstrap over series; positive = ours cheaper):

  | Baseline | Pooled | Ratio 0.5 | Ratio 0.8 |
  |---|---|---|---|
  | adaptive_quantile | +39.2% [+36.1, +42.2] | | |
  | es_cens | +31.9% [+28.7, +35.2] | | |
  | gbm | +31.3% [+27.9, +34.6] | | |
  | map_cases | +12.2% [+10.3, +14.1] | +7.4% | +14.3% |
  | gbm_cens | +1.6% [+0.0, +3.3] | +10.3% [+7.3, +13.3] | −3.1% [−5.0, −1.2] |
  | gbm_belief | +1.4% [−0.1, +2.8] | +8.8% [+6.4, +11.1] | −2.5% [−4.3, −0.9] |
  | avg_cases | +0.3% [−0.4, +1.0] | +1.6% [+0.6, +2.5] | |
  | siw_poisson | −0.6% [−0.9, −0.3] | | |

  - By volume against gbm_cens: low −3.7% [−7.4, −0.8], mid +3.4% [+1.5, +5.4].
- **Reading.**
  - On 17 months of real demand that no analysis had read, the interpretable, regime-aware case-based policy is level with the strongest black-box learners, which are gradient-boosted quantile forecasters trained to handle censoring or fed the belief. It is better by 9–10% when the cost ratio is low and about 3% worse when it is high.
  - It beats standard practice (adaptive quantiles, exponential smoothing) and naive ML by 31–39%, because those fall into the censoring trap.
  - Following the most likely regime instead of the stakes rule costs 12% more, and 14% at the high ratio.
  - Averaging is level with SIW here; the information term was set to 0 or near 0 by validation (R4b).
  - Stocks are explained by named past days per regime: a median of 30 real days per (regime, weekday) library, with a Poisson fallback for the 8.4% of libraries with fewer than 5 days.

## 2026-11-06 — R5 pre-registration: the non-stationary newsvendor benchmark from the literature, on its public datasets, before any R5 run

- **Why.** The researcher asked for results against published methods on recognised public benchmarks, not our own setups. The non-stationary newsvendor has a recent literature with real-data case studies and clearly specified algorithms; it is the published counterpart of our setting (hidden, shifting demand regimes):
  - Keskin, Min & Song (2023, *Management Science*): moving-window policy.
  - An et al. (2025, *MSOM*, arXiv 2305.07993): fixed- and shrinking-window policies; Rossmann, Wikipedia and restaurant data.
  - Chen, Lyu, Yuan & Zhou (2025, arXiv 2509.18709): detection and restart, NSAA (uncensored) and SAA-based elimination with restarts (censored); NYC influenza-like-illness emergency visits and US COVID-19 tests; critical ratio 0.7; metric cost relative to NSAA.
  - Huh, Levi, Rusmevichientong & Orlin (2011, *Operations Research*): Kaplan–Meier adaptive policy for censored demand.
- **Datasets** (public; raw files in `data_public/newsvendor/`, git-ignored; Wikipedia and the restaurant data are left out for size and availability):

  | Dataset | Series | Source | Window |
  |---|---|---|---|
  | COVID | US daily COVID-19 tests per 1,000 | Our World in Data | 2020-03-08 to 2022-06-18 (OWID's end; Chen et al. ran to 2022-07-20 from another source) |
  | ILI | NYC daily emergency visits for influenza-like illness or pneumonia, citywide | NYC Open Data 2nwg-uqyg | full available range (Chen et al. used the NYC syndromic source 2019–2024; same quantity, different extract) |
  | Rossmann | daily customers of the 1,115 Rossmann stores, days the store is open | An et al.'s Kaggle dataset, via a public mirror | |
  | M5 | 600 new item–store series, not used in R4c: 300 drawn from the 847 remaining mid-volume and 300 from the 1,873 remaining low-volume eligible series, seed 1 | | 2011-01-29 to 2016-05-22 |

- **Protocol** (online, as in the papers): each day the order is set from past demand only and the day's cost is charged.
  - Costs: h = 1, b chosen for critical ratios 0.5, 0.7 (primary, Chen et al.) and 0.9.
  - Costs are counted after a 60-day burn-in shared by all methods. Demand is scaled per series by its burn-in mean, so costs are comparable across series.
- **Methods.** All hyperparameters are fixed now; nothing is tuned on the evaluation data.

  | Method | Rule |
  |---|---|
  | SAA | the critical-ratio quantile of all past demand |
  | MW (Keskin et al.) | quantile of the last w days, w = ⌈T^(1/2)⌉ (the window-rule exponent with v = 0, κ = 1) |
  | SW (An et al.) | shrinking-time-window policy as specified in the paper, κ = 1 |
  | NSAA (Chen et al., Algorithm 1) | SAA since the last restart; restart when sup_y \|Ĝ_epoch − Ĝ_recent\| exceeds the paper's threshold; δ = 0.1, recent windows s on a geometric grid |
  | ES | exponential smoothing (α = 0.1) of the level; order = level × the empirical quantile of past ratios demand / forecast |
  | **Ours (regime-aware case-based)** | a 4-state Gaussian HMM on log(1 + scaled demand) with a weekday profile, refitted every 28 days on all past data (EM, 5 starts, seed 0); case libraries = past days whose filtered most likely state is k; order = the critical-ratio quantile of the belief-weighted mixture of the libraries' empirical distributions (SIW's stakes action; uncensored, so no information term) |

  - **Weekday information.** The published methods are univariate. Each is also run on weekday-adjusted demand (dividing by an online weekday profile estimated from past data, then multiplying the order back), so that weekly seasonality is not our advantage. The better of the raw and adjusted versions of each published method is the comparator.
- **Censored variant (secondary):** the same datasets with sales censored by the method's own order. Compared: KM-SAA (Huh et al.), Chen et al.'s Algorithm 2 (δ = 0.1), ES with unconstraining, and ours with the censored likelihood (κ = 0, the R4b selection).
- **Primary quantity:** for each dataset at critical ratio 0.7, ours' total cost relative to the best published method (the lowest of SAA, MW, SW and NSAA, each in its better version), with a bootstrap over series, or over time blocks for the single-series datasets.
- **Predictions, written now.**
  - **P1:** ours is cheaper than NSAA on every dataset at 0.7.
  - **P2:** ours is cheaper than the best published method on at least 3 of the 4 datasets at 0.7.
  - **Expectation:** our gains come where regimes recur and can reuse old cases (flu seasons, COVID waves, promotions). Single-series datasets give wide intervals.
- **Code:** `scripts/r5_newsvendor_benchmark.py`; aggregates go to `results/r5/`.

## 2026-11-06 — R5 amendment before any real-data run: NSAA's experimental threshold constant

- A smoke test on synthetic regime-switching demand (no real data read) showed a problem with NSAA's theoretical threshold: 2√(ln(2T²/δ)/n) per term exceeds 1 for every realistic window at these horizons (T = 500: ln(2T²/δ) = 15.4). So NSAA never restarts and equals SAA exactly; it would be a strawman.
- Chen et al. state that their experiments use κ = 1, following Keskin et al. (2023). R5 therefore uses that experimental constant: threshold = κ[√(ln(2T²/δ)/(t − l)) + √(ln(2T²/δ)/(t − s + 1))], with κ = 1 and δ = 0.1. On the synthetic series NSAA now restarts.
- Nothing else is changed.

## 2026-11-06 — R5b implementation note (the censored variant), before any real-data run

- **KM-SAA (Huh et al. 2011):**
  - The Kaplan–Meier product-limit estimate from past sales with stockout flags; order its critical-ratio quantile.
  - When the estimate never reaches the ratio, order 1.1 × the largest observed sale (upward exploration).
- **Chen et al. Algorithm 2:**
  - A 200-point grid on [0, 3 × the burn-in maximum]; order the largest active candidate.
  - Eliminate a candidate when its ĝ exceeds κ(h + b)√(ln(2T²/δ)/n), with κ = 1 and δ = 0.1, the experimental constant as in R5.
  - Restart when the set empties or when the R5 sup-distance test, restricted to y ≤ the order on uncensored sales, fires.
- **ES with stockout correction:** as in R4.
- **Ours:**
  - The R5 HMM is refitted every 28 days on the uncensored observed days; censored days are masked out of the fit.
  - The daily filter uses the censored likelihood (log survival on a stockout).
  - Each state's library is a Kaplan–Meier estimate over its past days, censoring flags kept. The order is the critical-ratio quantile of the belief-weighted KM mixture, falling back to the library maximum plus 0.1 in log space when it is not reached.
  - The 60-day burn-in is observed uncensored for every method.
- **Comparisons:** at critical ratio 0.7, ours against each baseline, with the same bootstrap as R5.

## 2026-11-06 — R5c pre-registration: the level-tracking regime variant, frozen on the two seen series, confirmed on unseen data

- **What R5 and R5b showed on the two single series** (COVID-US, NYC ILI; Rossmann and M5 outputs not yet read):
  - Our level-band regimes (4 states on log demand) cannot follow strongly trending series. At 0.7, COVID costs 42% more than the weekday-adjusted moving window, and ILI is level with it. In the censored variant, COVID costs 115% more than KM-SAA, while on ILI ours is best (+44% vs KM-SAA, +92% vs Chen Algorithm 2, +74% vs ES-cens).
  - P2 of R5 (best published on ≥ 3 of 4 datasets) has therefore already failed; it will be graded and reported when all R5 runs finish.
- **Development** (on COVID-US and NYC ILI only, which were already seen).
  - The variant tracks the level of log demand continuously (exponential weighting, weekday-adjusted). The hidden regime governs the one-step deviation from that level. Case libraries hold past deviations per state, and the order is the level plus the critical-ratio quantile of the belief-weighted deviation mixture.
  - Grid α ∈ {0.05, 0.1, 0.2, 0.3} × K ∈ {2, 3, 4}; geometric-mean cost relative to the moving window at 0.7. Best: **α = 0.3, K = 4** (COVID 0.99×, ILI 0.68×).
  - On these trending epidemic series, a 7-day weekday-adjusted window chosen in hindsight is much better still (0.61× and 0.42×). Recorded as such.
- **Frozen method (R5c):** α = 0.3, K = 4, refit every 28 days, 5 EM starts.
  - Under censoring: the HMM is fitted on uncensored days; the filter uses the censored likelihood; libraries are Kaplan–Meier estimates; on a stockout day the level is updated with the belief-weighted conditional mean deviation given the stockout.
- **Confirmation data** (not used in development):
  1. **Rossmann** (1,115 stores) and **M5** (R5's 600 series). Their R5 and R5b outputs exist on disk but have not been read, and will be read only after this entry is committed.
  2. **Fresh epidemic series:** Our World in Data daily tests per 1,000 for every country other than the US with at least 500 consecutive days of positive daily values (the longest such run per country).
- **Protocol:** as in R5 and R5b (60-day burn-in, scaling, costs, ratios 0.5, 0.7 and 0.9), with the published methods at their pre-specified settings plus the exploratory hindsight-tuned versions.
- **Predictions** (uncensored, ratio 0.7):
  - **C1:** R5c is cheaper than the best published method on Rossmann and on M5 (each > 0, interval excluding 0).
  - **C2:** on the fresh epidemic countries, R5c is cheaper than the √T moving window when pooled (bootstrap over countries).
  - **C3 (censored, 0.7):** R5c is cheaper than KM-SAA and than Chen Algorithm 2 on Rossmann and on M5.
- **Exploratory:** against the hindsight-tuned 7-day window and ES (expected to win on the epidemic series), and the original R5 method.

## 2026-11-06 — R5b/R5c engineering note (no design change)

- The Kaplan–Meier quantile was a Python loop called every day for every series, and on M5 it would have taken hours per critical ratio. It is replaced by a vectorised version that returns identical values: 0 mismatches in 3,000 random cases, with and without weights.
- R5c's censored runs are limited to critical ratio 0.7, the ratio of the pre-registered C3. The R5c countries run, already in progress, also produces 0.5 and 0.9.
- The slow R5c and R5b runs on Rossmann and M5 were stopped before producing any comparison and restarted with the fast code. Their progress lines had shown only baseline totals. R5b on Rossmann and M5 will be rerun after R5c.

## 2026-11-06 — R6 pre-registration: lost-sales inventory with lead times on real demand (Zipkin's model), before any R6 run

- **Why.** Zipkin (2008) is the canonical lost-sales test bed with lead times, and its policies are the literature's standard heuristics:
  - base-stock;
  - constant order;
  - myopic (Zipkin 2008);
  - capped base-stock (Xin 2021);
  - projected inventory level (van Jaarsveld & Arts 2021).

  It is defined with known i.i.d. demand. Real demand shifts, and lost sales are unobserved, so ordering for the lead time requires inferring the demand state; this is where regimes should matter more than in the newsvendor. Our simulator reproduces the published test-bed costs (base-stock, capped base-stock and constant-order policy within 0.5%; commit of 2026-11-06).
- **Data:** R5's 600 M5 series (integer daily unit sales; 300 mid- and 300 low-volume; R5 and R5c use them for the newsvendor, a different decision problem).
- **Protocol** (online):
  - The first 365 days are a burn-in, observed uncensored; costs start on day 366.
  - Every 91 days, every model is refitted or re-estimated on all observed past days.
  - After the burn-in, lost sales are unobserved (censored): the policy sees sales and stockout flags.
  - Grid: lead times L ∈ {1, 2, 4}, h = 1, p ∈ {4, 9, 19}.
  - Cost per series is reported per unit of the series' burn-in mean demand.
- **Shared decision rule** (all forecasting methods):
  - Zipkin's myopic policy: order q to minimise the expected cost in the period the order arrives, E[p (D_{t+L} − (I + q))⁺ + h ((I + q) − D_{t+L})⁺].
  - I is the on-hand stock just before the arrival, projected from the current stock and pipeline with each method's predictive demand pmfs for days t, …, t + L − 1.
  - Equivalently, q = the critical-ratio quantile of D_{t+L} − I, floored at 0.
- **Forecasting methods** (predictive pmf of each day's demand):

  | Method | Predictive pmf |
  |---|---|
  | **ours** | 3-state Poisson HMM with a weekday profile (R4's model), fitted on uncensored observed days; filter with the censored likelihood; pmf for day t + k is Σ_i (b_t T^{k+1})_i Poisson(λ_i s_wday) |
  | mw (Keskin et al.) | Kaplan–Meier-corrected empirical distribution of the last ⌈√T⌉ days' weekday-adjusted sales, rescaled by the day's weekday factor |
  | saa | the same over all past days |
  | es | Poisson with the exponentially smoothed level (α = 0.1, stockout-corrected) times the weekday factor |

- **Classical static heuristics** (parameters optimised once, by simulation on the burn-in year's empirical demand, then held fixed):
  - base-stock S;
  - capped base-stock (S, r), Xin (2021), grid-optimised.
- **Primary quantity:** ours' total cost against the best of mw, saa and es under the same myopic rule, pooled over series and the 9 (L, p) settings, at the primary setting L = 2, p = 9 and over all settings, with a bootstrap over series.
- **Secondary:** against the static base-stock and capped base-stock; by lead time and penalty; zero-stock days.
- **Prediction, written now (P6):** ours is cheaper than the best forecasting baseline at L = 2, p = 9, and the gain grows with the lead time.
- **Code:** `scripts/r6_lost_sales.py`; aggregates go to `results/r6/`.

## 2026-11-06 — R5c note: orders floored at zero (conservative bug found while drawing a figure)

- Our level-tracking method returns expm1(level + deviation quantile), which can lie slightly below 0 (between −1 and 0) on low-volume days. A negative order is never better than ordering nothing, so the bug only overstates our own costs.
- From now on orders are floored at 0 (`r5c_level_regimes.py`).
- The R5c runs in progress for Rossmann, M5 and the countries keep the unfloored version. Their results are therefore slightly pessimistic for our method, and are reported as they are.

## 2026-11-06 — R5 runtime note: Rossmann and M5 graded from deterministic recomputation

- R5's Rossmann and M5 processes spent over an hour on the exploratory hindsight-tuned NSAA variants: 6 extra passes, each testing every past start date daily. They were stopped before producing any output.
- R5's pre-registered predictions compare totals:
  - P1: ours is cheaper than NSAA on every dataset at 0.7;
  - P2: ours is cheaper than the best published method on ≥ 3 of 4 datasets.
- The published baselines are deterministic and identical in R5c's runner, which computes them for Rossmann and M5 (raw and weekday-adjusted). R5's original level-band method is computed for Rossmann and M5 by `scripts/r5_grade.py` with the R5 code unchanged, and R5 is graded on totals from these.
- The hindsight-tuned variants for Rossmann and M5 come from R5c: the 7-day window and ES with α = 0.3.

## 2026-11-06 — R6 amendment before any R6 result is read: a learned baseline (HDPO)

- Deep learning for inventory is the obvious reviewer request (Gijsbrechts et al. 2022 used A3C). The current state of the art for neural inventory policies is hindsight differentiable policy optimisation (Alvo, Russo, Kanoria & Lee 2023), which backpropagates the total cost through the inventory simulator on historical demand.
- **Added baseline `hdpo`:**
  - One network per (L, p), pooled over the 600 series, with units scaled by each series' burn-in mean.
  - Inputs: on-hand stock, orders in transit, the last 14 days of sales and stockout flags, and the weekday.
  - Trained on the burn-in year: 300 Adam steps on random 120-day windows; the checkpoint is the best full-year cost.
  - Run online with the R6 protocol (censored observation, no retraining).
- R6's primary comparison is unchanged. HDPO is a secondary comparison, reported alongside.
- **Code:** `scripts/r6_hdpo.py`. Smoke-tested on synthetic demand only.

## 2026-11-06 — R5c results so far (countries and Rossmann complete; M5 running)

- **Fresh countries** (Our World in Data daily tests per 1,000, 55 countries, US excluded). Cost reduction of R5c relative to each method; positive = R5c cheaper; bootstrap over countries.

  | Comparison | Ratio 0.5 | Ratio 0.7 | Ratio 0.9 | Countries better (0.7) |
  |---|---|---|---|---|
  | best published (An et al.'s shrinking window, weekday-adjusted) | +3.4% [−4.3, +11.7] | −0.7% [−12.8, +10.6] | −9.0% [−22.2, +4.5] | 35/55 |
  | √T moving window (Keskin et al.) | | **+15.4% [+4.0, +26.1]** | | 46/55 |
  | NSAA (Chen et al.) | | +55.4% | | |
  | ES α = 0.1 | | +22.7% | | |
  | hindsight 7-day window | | −35.2% [−45.0, −24.2] | | 6/55 |
  | hindsight ES | | +12.4% | | |
  | censored: KM-SAA (Huh et al.) | +42.5% | **+47.3% [+40.9, +53.4]** | +50.6% | 54/55 |
  | censored: Chen Algorithm 2 | +62.8% | +75.2% | +87.4% | 55/55 |
  | censored: ES-cens | | +83.5% | | |

  - **C2 met** (cheaper than the √T moving window, pooled).
  - On these trending epidemic series, a short window tuned in hindsight is still better uncensored. Under censoring, R5c beats every published method.
- **Rossmann** (1,115 stores, never used in development):

  | Comparison | Ratio 0.5 | Ratio 0.7 | Ratio 0.9 | Stores better (0.7) |
  |---|---|---|---|---|
  | best published (Keskin et al.'s moving window, weekday-adjusted) | +15.2% | **+14.4% [+13.9, +14.9]** | +10.2% | 1,083/1,115 |
  | NSAA (Chen et al.), adjusted | | +19.2% | | |
  | ES α = 0.1 | | +33.1% | | |
  | hindsight 7-day window | | +27.0% [+26.4, +27.6] | | 1,103/1,115 |
  | hindsight ES | | +32.9% | | |
  | censored: KM-SAA (Huh et al.) | | **+26.6% [+25.7, +27.5]** | | 1,099/1,115 |
  | censored: Chen Algorithm 2 | | **+78.2% [+77.9, +78.5]** | | 1,115/1,115 |
  | censored: ES-cens | | +78.7% | | |

  - **C1 met for Rossmann; C3 met for Rossmann.**
- **R5 (original method) and R5b on the two development series**, for the record:
  - Uncensored at 0.7: COVID −42.3% and ILI −0.2% against the best published method; +53.9% and +52.8% against NSAA.
  - Censored at 0.7: COVID −114.6% against KM-SAA and −58.1% against Chen Algorithm 2; ILI +44.2% and +92.0%.
  - R5's P2 failed, as noted before; it will be graded formally with M5.
- These runs keep the unfloored orders (see the note above), which is slightly pessimistic for R5c.

## 2026-11-07 — Outcomes: R5 graded (P1 met, P2 not met), R5c complete (C1 not met, C2 and C3 met), R6 (P6 not met), with an exploratory robustness check

- **R5 (original level-band method), pre-registered.**
  - **P1 met:** cheaper than NSAA on all four datasets at 0.7 (COVID +53.9%, ILI +52.8%, Rossmann +38.2%, M5 +9.0%).
  - **P2 not met:** cheaper than the best published method on 2 of 4. Against Keskin et al.'s weekday-adjusted moving window at 0.7: COVID −42.3%, ILI −0.2%, Rossmann **+17.2%**, M5 +0.0% (marginally positive).
  - Rossmann and M5 totals were computed by `scripts/r5_grade.py` from R5's unchanged code; baselines come from R5c's deterministic runs.
- **R5c on M5** (600 items), against the best published method:

  | Setting | Result |
  |---|---|
  | uncensored 0.5 | −3.9% [−4.9, −2.9] |
  | uncensored 0.7 | **−8.7% [−13.3, −5.0]**, 125/600 better |
  | uncensored 0.9 | −21.6% |
  | censored 0.7, vs KM-SAA | **+15.9% [+11.3, +20.8]**, 433/600 |
  | censored 0.7, vs Chen Algorithm 2 | +54.5%, 599/600 |
  | censored 0.7, vs ES-cens | +44.1% |

  - **C1 not met:** Rossmann +14.4%, M5 −8.7%.
  - **C2 met:** countries, +15.4% against the √T window.
  - **C3 met:** censored, against KM-SAA and Chen Algorithm 2 on Rossmann and on M5.
- **Reading of R5 and R5c together.**
  - Each method suits a different kind of series. Level-band regimes (R5) suit retail series that revisit demand states: Rossmann +17.2%, M5 level. The level-tracking variant (R5c) suits trending series. On intermittent M5 counts uncensored, it loses to the window's empirical quantile.
  - With censored sales, the regime filter with the censored likelihood beats the published censored-demand methods on every dataset.
- **Exploratory robustness check** (point estimates, censored, 0.7). The obvious combination of two published ideas, a Kaplan–Meier estimate over Keskin et al.'s moving window (weekday-adjusted), was not among R5c's baselines. R5c-censored against it:

  | Dataset | Ours vs KM window | KM window total | KM-SAA total |
  |---|---|---|---|
  | countries | +1.3% | | |
  | Rossmann | +5.8% | | |
  | M5 | **+18.3%** | 2.47M | 2.39M |

  The censored claim therefore survives the strongest obvious baseline, by a small margin on two of the three datasets.
- **R6** (lost sales with lead times, 600 M5 series, censored). Total cost relative to Keskin et al.'s moving window with KM correction (the best forecaster in 7 of 9 settings):

  | Comparison | Result |
  |---|---|
  | ours vs moving window | −3.8% to −12.2% in every setting; **−7.3% [−9.2, −5.5]** at L = 2, p = 9 |
  | ours vs static base-stock | +11–16% |
  | ours vs capped base-stock | +12–17% |
  | ours vs HDPO (Alvo et al.) | −0.3% to −6.8% |
  | HDPO vs moving window | −1.6% to −8.4%, except +3.0% at L = 4, p = 4 |

  - **P6 not met.** The gap does not shrink with the lead time; it grows to −12% at L = 4, p = 19.
  - **Diagnosis.** R6's forecaster (a Poisson HMM fitted only on stockout-free days) underestimates demand, because high-demand days are the ones censored: fill rate 0.814 against the window's 0.867. The Poisson form is also misspecified for intermittent and overdispersed counts.
  - It is not the R5c forecaster, which beat the KM window in the censored newsvendor.

## 2026-11-07 — R6b pre-registration: the frozen R5c forecaster in the lead-time benchmark, before running it

- **Why.** R6's pre-registered forecaster (Poisson HMM fitted only on stockout-free days) lost to the KM moving window. The forecaster that beat the KM window in the censored newsvendor is R5c's, which was frozen on COVID-US and NYC ILI and never tuned on M5 lead-time data. It has a tracked level, deviation regimes, Kaplan–Meier libraries per regime, and a filter with the censored likelihood.
- **Design.**
  - R5c's model unchanged: α = 0.3, K = 4, 5 EM starts.
  - R6's protocol unchanged: the 600 series, a 365-day uncensored burn-in, models refitted every 91 days on all observed past days, censored after the burn-in, Zipkin's myopic rule, costs in burn-in-mean units.
  - The predictive pmf of day t + k (k = 0..L) is the mixture over regimes r, with weights (b_{t−1} A^{k+1})_r, of each regime's KM library mapped to demand units: expm1(level + weekday offset + deviation) × scale, rounded. The level is held constant over the lead time.
- **Primary:** L = 2, p = 9, R6b against the KM moving window, bootstrap over series.
- **Prediction R6b-P:** R6b is not worse than the KM moving window, meaning the interval's lower bound is above −2%.
- **Secondary:** the other 8 settings, run as compute allows, and against HDPO.
- **Code:** `scripts/r6b_r5c_forecaster.py`.

## 2026-11-07 — R5d pre-registration: the censored newsvendor with equal information, two added baselines, intervals for every comparison

- **Why.**
  - **Correction.** In R5b and R5c, the censored baselines (KM-SAA, Chen Algorithm 2, ES-cens) were censored from day 1, while our method saw the 60-day burn-in uncensored. This asymmetry favours us. Every censored number reported so far carries it: the paper's last two newsvendor columns, and the supervisor summary's "27–78%".
  - The KM moving-window check was exploratory, with point estimates only.
  - The classic censored-demand learning method was missing: the adaptive subgradient method (AIM) of Huh & Rusmevichientong (2009).
- **Design.**
  - The three R5c confirmation panels: 55 countries, 1,115 Rossmann stores, 600 M5 items. Critical ratio 0.7; costs after the 60-day burn-in, in burn-in-mean units.
  - **Equal information:** every method observes days 0–59 uncensored, and afterwards only sales with stockout flags.
  - **Candidate:** R5c-censored unchanged (α = 0.3, K = 4), with the current code, whose orders are floored at 0 (the bug fix noted earlier; R5c's reported runs were unfloored). A check compares its totals with R5c's run.
  - **Baselines:** each runs raw and on weekday-adjusted demand (weekday factors fixed from the uncensored burn-in), and the better of the two is chosen in hindsight.
    - KM-SAA (Huh, Levi, Rusmevichientong & Orlin 2011).
    - A KM estimate over Keskin et al.'s moving window, w = ⌈√T⌉.
    - Chen et al. (2025) Algorithm 2, κ = 1.
    - AIM (Huh & Rusmevichientong 2009): projected subgradient steps driven only by the stockout indicator, warm-started at the burn-in quantile. The step is γ/√n or a constant γ, with γ ∈ {0.01, 0.03, 0.1, 0.3, 1}; the schedule and γ are chosen in hindsight.
    - Exponential smoothing with the stockout correction (raw).
  - **"Best published, chosen in hindsight":** the cheapest of all of the above on each panel.
- **Predictions** (bootstrap over series, 2,000 resamples):
  - **R5d-1 (primary):** on each of the three panels, R5c-censored is cheaper than the best published censored method chosen in hindsight (lower bound > 0).
  - **R5d-2:** on each panel, it is cheaper than KM-SAA and than Chen Algorithm 2 with equal information (lower bounds > 0). This re-tests C3.
  - **Known before this run:** the exploratory KM-window check (online weekday factors, burn-in uncensored, point estimates) gave us +1.3% on countries, +5.8% on Rossmann and +18.3% on M5. R5d-1 may therefore fail on the countries.
- **Reporting.** The paper and the summary will use R5d's censored numbers, whatever they show.
- **Code:** `scripts/r5d_censored_equal.py`.
  - With the burn-in disabled, its Chen and ES implementations reproduce R5b's exactly.
  - AIM converges to the true quantile on i.i.d. demand.
  - The smoke test ran on synthetic demand only.
- **Correction to the R6 amendment:** HDPO is by Alvo, Russo & Kanoria (arXiv:2306.11246). A fourth author was named in error.
- **Amendment (2026-11-07), after the countries panel had run and before Rossmann and M5.**
  - **What I saw.** The first version on the countries: ours +12.1% [+5.6, +18.6] against the best baseline, the raw KM window. That number is superseded by the amended run.
  - **The problem.** With weekday factors fixed from the burn-in, the KM window was weaker than in the exploratory check: total cost 216k, against about 192k when the factors are re-estimated online.
  - **The change.**
    - KM-SAA, the KM window and AIM get a third variant whose weekday factors are re-estimated from observed sales every 7 days, as in R5's `adjusted` and in the exploratory check.
    - Chen Algorithm 2 keeps only its raw and fixed variants; it is far behind.
    - This can only strengthen the baselines.
  - **Two implementation notes.**
    - Stockouts are tested in adjusted units, so the existing variants reproduce exactly (largest relative difference 5e-16).
    - The candidate is deterministic, so its per-series costs are computed once and cached (`ours.csv`).

## 2026-11-07 — R5e pre-registration: does the regime part of R5c matter? (no-regime ablation, K = 1 vs K = 4)

- **Why.** R5c's development grid was K ∈ {2, 3, 4}, so K = 1 was never run. The newsvendor gains could come from the tracked level and the censored level update alone, and a reviewer will ask. On the synthetic smoke-test demand (two Poisson regimes lasting about 33 days), K = 1 was slightly cheaper than K = 4 (1,377 vs 1,392 censored), because the tracked level adapts within days.
- **Design.**
  - K = 1 against the frozen K = 4, with everything else identical: α = 0.3, burn-in weekday offsets, KM libraries of past deviations, the censored level update, refits every 28 days.
  - R5d's equal-information protocol, critical ratio 0.7, the three panels, uncensored and censored.
  - The censored K = 4 costs are R5d's candidate costs, from the same code.
  - `fit_ghmm_batch` gains a K = 1 guard (transition matrix [[1]]). The K > 1 path is unchanged. With K = 1 the fit is the Gaussian maximum-likelihood fit on uncensored deviations; this was checked.
- **Predictions** (bootstrap over series):
  - **R5e-1 (censored):** K = 4 is cheaper than K = 1 on at least two of the three panels (lower bound > 0).
  - **R5e-2 (uncensored):** K = 4 is cheaper than K = 1 on Rossmann (lower bound > 0).
- **Reporting.** The paper reports this as the no-regime ablation whatever it shows. If the regimes do not matter, the newsvendor section will attribute the gain to the tracked level with the censored update, not to regimes.
- **Code:** `scripts/r5e_no_regime_ablation.py`; smoke test on synthetic demand only.
- **Amendment 2 (2026-11-07), after the amended countries panel and before Rossmann and M5.**
  - **What I saw on the countries (amendment 1).**
    - The best baseline is the KM window with online factors; ours is +1.3% [−9.7, +8.7] against it.
    - Against the others: KM-SAA +47.4%, Chen +75.2%, AIM +20.6% [+1.7, +32.6].
  - **The changes.**
    - AIM's hindsight-best step was γ = 1, the top of the grid, so the grid is extended to γ = 3 and 10.
    - For parity with the uncensored table's hindsight-window column, the KM window also gets lengths of 7, 14, 28, 56 and 112 days, each raw, fixed and online. These are reported as "KM window, length tuned in hindsight" and enter the hindsight best.
  - Both changes can only strengthen the baselines.

## 2026-11-07 — R6b outcome (primary): not met. The frozen R5c forecaster loses to the KM moving window by 10.5%

- **Primary** (L = 2, p = 9, 600 M5 series): R6b against the KM moving window is −10.5% [−11.8, −9.1], cheaper on 124 of 600 items. **R6b-P is not met**: the lower bound, −11.8%, is below −2%.
- **Against the other methods at L = 2, p = 9:**
  - ES −8.3%; SAA +4.2%.
  - R6's Poisson-HMM forecaster −3.0% [−5.1, −0.7]; HDPO −3.5% [−5.3, −1.7].
  - Base-stock +10.6%; capped base-stock +11.4%.
- **Diagnosis.** R6b over-orders: fill rate 0.929 against the window's 0.885 (R6's forecaster under-ordered, at 0.844).

  | Against the KM window | Low-volume items (0.5–3 units a day) | Mid-volume items (3–30 units a day) |
  |---|---|---|
  | R6b | −16.6% | −3.1% |
  | R6's Poisson HMM | −0.7% | −15.2% |
  | HDPO | −3.2% | −10.9% |

  The log-scale Gaussian deviation model fits intermittent counts poorly at the high quantiles the lead-time problem needs (critical ratio 0.9). This is consistent with R5c's −21.6% on M5 at 0.9 in the newsvendor.
- **Reading.**
  - On Zipkin's lost-sales benchmark with M5 demand, neither regime-aware forecaster beats the KM moving window, and neither does HDPO.
  - Choosing between the two forecasters by volume group is a post-hoc idea and would at best tie the window. It is not pursued.
- The secondary settings are still running.
- **Correction to the R6 outcomes entry.** R6's forecaster lost to the moving window by 1.9–12.2% (−1.9% at L = 4, p = 4), not 3.8–12.2%. The latter range was against the best forecaster.

## 2026-11-07 — R5f pre-registration: the uncensored newsvendor against adaptive baselines tuned in hindsight

- **Why.** R5d gave the censored comparison hindsight-tuned windows and quantile tracking. The uncensored comparison, which holds our best real-data result (Rossmann +14.4% against the best published method), faced only the published methods as specified plus one hindsight window length (7 days). It should face the same bar.
- **Design.**
  - Uncensored, critical ratio 0.7, 60-day burn-in, the three R5c panels.
  - **Our costs:** R5e's K = 4 uncensored column (R5c's code, orders floored at 0).
  - **Baselines,** each raw and weekday-adjusted with online factors (R5's `adjusted`), the best of each family chosen on the evaluation data:
    - moving windows of 7, 14, 28, 56 and 112 days and ⌈√T⌉;
    - exponential smoothing with ratio quantiles, α ∈ {0.05, 0.1, 0.2, 0.3, 0.5};
    - online quantile tracking (AIM's update, which uses only whether demand exceeded the order, so it is the same rule with demand observed), constant or 1/√n step, γ ∈ {0.01, …, 10}.
  - **"Best of all":** the cheapest variant over all families.
- **Known before this run** (R5c at 0.7):
  - Rossmann: √T adjusted window +14.4%, 7-day adjusted window +27.0%, raw ES (α 0.1, 0.3) about +33%.
  - Countries: the 7-day adjusted window beats us by 35%.
  - M5: the √T adjusted window beats us by 8.7%.
  - Untested: windows of 14–112 days, adjusted ES, quantile tracking.
  - On the synthetic smoke-test demand, adjusted ES (α 0.2) was slightly cheaper than R5c (1,330 vs 1,341).
- **Prediction R5f-1 (primary):** on Rossmann, R5c is cheaper than the best baseline tuned in hindsight (bootstrap over stores, lower bound > 0). No prediction for the countries or M5, where simpler methods are already known to win.
- **Reporting.** The paper's uncensored column will add "best tuned in hindsight", whatever it shows.
- **Code:** `scripts/r5f_uncensored_hindsight.py`; smoke test on synthetic demand only.

## 2026-11-07 — R6b secondary outcomes: all nine settings run; R6b loses to the KM window in every one

- The bootstrap is now seeded per setting. The primary interval is −10.5% [−11.9, −9.1]; the first grading gave [−11.8, −9.1].
- **R6b against the other methods, over the 9 settings (L ∈ {1, 2, 4} × p ∈ {4, 9, 19}):**

  | Against | Range |
  |---|---|
  | KM moving window | −4.3% to −17.4%, worse in every setting |
  | The best forecaster (ES at L = 4, p = 4 and 9) | −10.2% and −19.0% |
  | R6's Poisson-HMM forecaster | −7.7% to +0.9% (ties at L = 1) |
  | HDPO | −13.1% to −1.1% |
  | SAA | +1.2% to +6.6% |
  | Base-stock | +4.4% to +15.2% |
  | Capped base-stock | +5.4% to +16.1% |

- **Fill rates:** R6b 0.911, the highest of all methods (KM window 0.867, HDPO 0.816, R6's forecaster 0.814). R6b over-orders in every setting.
- **Reading.** On Zipkin's lost-sales benchmark with M5 demand, a Kaplan–Meier moving window is the best forecaster, and neither of our regime-aware forecasters nor HDPO beats it. This is reported as a failure. The lead-time benchmark is closed for this paper; no forecaster is tuned on these 600 series.
- **R5f amendment (2026-11-07), after grading Rossmann.**
  - **What I saw.** R5f-1 is **not met** on Rossmann: the best hindsight baseline, weekday-adjusted ES with α = 0.5, is cheaper than ours by 1.2% [−1.7, −0.8]; ours is cheaper in 531 of 1,115 stores.
  - Against the rest: the √T window +14.4% (reproduces R5c), windows tuned in hindsight +12.9%, quantile tracking tuned in hindsight +9.6%.
  - **The change.** α = 0.5 was the top of the grid, so the grid is extended to 0.7 and 0.9 and the baselines are rerun on all three panels.
  - This can only strengthen the baseline, so R5f-1 stays not met.

## 2026-11-07 — Partial outcomes, countries and Rossmann: R5d, R5e, R5f (M5 still running)

- **R5d (censored, equal information), against the best baseline chosen in hindsight:**
  - Countries: the online KM window, +1.3% [−9.7, +8.7]. **R5d-1 not met.**
  - Rossmann: AIM with a constant step of 0.1 and online factors, +1.6% [+0.9, +2.2]. R5d-1 met.
  - **R5d-2 met on both panels.**
    - Countries: KM-SAA +47.4%, Chen +75.2%.
    - Rossmann: KM-SAA +10.3% [+9.5, +11.3], Chen +74.7%.
  - Other Rossmann comparisons: KM window as published +6.0%, KM window length tuned in hindsight +5.4%, ES-cens +41.5%.
  - **The correction matters.** On Rossmann, KM-SAA was +26.6% under the old asymmetric protocol and is +10.3% with equal information.
- **R5e (four regimes against one):**

  | Panel | Censored | Uncensored |
  |---|---|---|
  | Countries | +2.1% [−0.2, +4.6] | +3.5% [+0.5, +7.3] |
  | Rossmann | +4.3% [+3.9, +4.6], 946/1,115 | **+11.1% [+10.7, +11.4], 1,096/1,115** |

  - **R5e-2 met.** R5e-1 needs M5.
  - On Rossmann (censored), the regimes are worth more than the margin over the best baseline (4.3% against 1.6%).
- **R5f (uncensored, adaptive baselines tuned in hindsight):**

  | Panel | √T window as published | Window tuned in hindsight | Quantile tracking tuned | ES tuned in hindsight |
  |---|---|---|---|---|
  | Countries | +15.4% | −35.2% (7 days) | +10.8% | −30.0% |
  | Rossmann | +14.4% (reproduces R5c) | +12.9% | +9.6% | **−4.4% [−4.8, −3.9]** (α 0.7, adjusted; ours better in 304/1,115) |

  - **R5f-1 not met.**
- **Reading.**
  - Our policy is a level tracker plus regime-aware case libraries. The libraries add 4–11% over the same tracker without regimes.
  - The tracker itself (log-scale EWMA, α = 0.3) is slower than the best smoothing on these panels. α = 0.3 was the top of R5c's development grid; K = 4 was also at its edge.
  - So against simple methods tuned on the evaluation data, our policy loses on the uncensored panels, and with only sales observed it is level with them or slightly ahead.
- **Next idea (not run; it would need its own pre-registration and fresh data).** Put the regime-aware libraries on top of the strongest simple forecaster (weekday-adjusted ES, α selected online by past cost, with no test-set tuning), and test whether the libraries improve that existing model.

## 2026-11-07 — R8 pre-registration: every method tuned in hindsight, ours included

- **Why.**
  - R5f showed that a weekday-adjusted ES tuned on the evaluation data beats our frozen policy on Rossmann (−4.4%).
  - The baselines got hindsight tuning, while our level-tracking speed stayed frozen at α = 0.3, the top of R5c's development grid.
  - A symmetric comparison tunes ours the same way.
- **Design.**
  - R5c with α ∈ {0.1, 0.3, 0.5, 0.7, 0.9}, everything else frozen (K = 4, refits every 28 days, 5 EM starts).
  - α is chosen per panel and setting on the evaluation data, as the lowest pooled cost.
  - **Baselines:** R5f's best variant (uncensored) and R5d's best variant (censored), each chosen in hindsight over their own grids.
  - Critical ratio 0.7. Countries and Rossmann first, M5 as compute allows.
  - The α = 0.3 costs come from R5e (uncensored) and R5d (censored), same code.
- **Predictions** (bootstrap over series):
  - **R8-1:** Rossmann uncensored: ours with α tuned in hindsight is cheaper than the best baseline tuned in hindsight (lower bound > 0).
  - **R8-2:** Rossmann censored: the same.
  - No prediction for the countries or M5.
- **Reporting.**
  - Labelled "all methods tuned on the evaluation data", next to the comparisons as specified. It is an upper-bound comparison of model classes, not a deployable result.
  - Selecting α online by past cost would be deployable; it needs fresh data.
- **Code:** `scripts/r8_symmetric_tuning.py`. Each run is R5c's `run_level` with a different α; there is no new modelling code.
- **Correction to the partial outcomes above.** The countries line for R5d was graded before amendment 2 added short windows.
  - After amendment 2, the best censored baseline on the countries is the KM window of **7 days** with online factors, and ours is **−25.3% [−41.8, −13.8]** against it (7/55 countries). R5d-1 stays not met.
  - The +1.3% figure is against the √T KM window as published.
- **R8, countries (graded).** Our best α is the frozen 0.3 in both settings; 0.1, 0.5, 0.7 and 0.9 are all worse. Against the best baseline tuned in hindsight:
  - uncensored, the 7-day adjusted window: −35.2%;
  - censored, the 7-day online KM window: −25.3%.
  - On these trending series, short windows beat every variant of ours.

## 2026-11-07 — R8b pre-registration (before R8's Rossmann runs finish): tuning on other series, a deployable protocol

- **Why.** Tuning every method on the evaluation data (R5d, R5f, R8) is an upper bound that no retailer can use. A retailer can tune on some stores or items and deploy on the others.
- **Design.** A pure re-analysis of the per-series costs already computed in R5d, R5f and R8; no new runs.
  - Each panel's series are split at random into 30% tuning and 70% evaluation (seed 20261107).
  - Each method picks its variant on the tuning series, by the lowest pooled cost:
    - ours, its α from {0.1, 0.3, 0.5, 0.7, 0.9};
    - the baselines, the best variant over all their families and parameters.
  - The chosen variants are compared on the evaluation series, with a bootstrap over evaluation series.
  - The split is repeated with 20 seeds to show its variability; the primary result uses the first split.
  - Uncensored and censored, critical ratio 0.7, on every panel where R8's grid is complete.
- **Predictions.**
  - **R8b-1:** Rossmann uncensored: ours is cheaper than the baselines' chosen variant on the evaluation stores (lower bound > 0).
  - **R8b-2:** Rossmann censored: the same.
- **Known before writing this:** the countries R8 grid (our α = 0.3 best; short windows win by 25–35%), and the hindsight comparisons of R5d and R5f. Not known: any R8 Rossmann run with α ≠ 0.3.

## 2026-11-07 — R8 and R8b outcomes on Rossmann: with only sales observed, ours wins under both fair protocols; with demand observed, tuned smoothing wins

- **Our costs over the α grid on Rossmann:**

  | Setting | α = 0.1 | 0.3 | 0.5 | 0.7 | 0.9 |
  |---|---|---|---|---|---|
  | Uncensored | **124,933** | 125,995 | 127,054 | 128,324 | 131,218 |
  | Censored | **137,780** | 142,595 | 141,520 | 139,525 | 140,442 |

- **Faster tracking does not help us.** The gap to smoothing on uncensored Rossmann is not about α.
- **R8, everything tuned on the evaluation data:**
  - Uncensored: ours (α 0.1) against adjusted ES (α 0.7), −3.5% [−3.9, −3.0], 386/1,115. **R8-1 not met.**
  - Censored: ours (α 0.1) against AIM (constant step 0.1, online factors), **+4.9% [+4.3, +5.5]**, 835/1,115. **R8-2 met.**
- **R8b, every method tuned on 30% of the stores and scored on the other 70%:**
  - Uncensored: −3.4% [−3.9, −2.8], 278/781; −3.9% to −3.2% over 20 splits. **R8b-1 not met.**
  - Censored: **+5.0% [+4.3, +5.8]**, 597/781; +4.3% to +5.1% over 20 splits. **R8b-2 met.** The tuning stores choose α = 0.1 for us and the same AIM variant for the baselines in every split.
- **Countries:** our α = 0.3 is already the best; short windows win by 24–36% under both protocols.
- **Reading.**
  - In the realistic retail case, where only sales are observed, the regime-aware case-based policy beats the best of the published and adaptive methods tuned the same way by 5% on 1,115 Rossmann stores. That holds both in hindsight and with tuning on other stores, which is deployable.
  - When demand is observed, weekday-adjusted smoothing remains 3.5% better.
- **Diagnostic for the next step.** In R5d's baselines, re-estimating the weekday profile online instead of fixing it from the burn-in lowers costs by 1.5–3% on Rossmann and up to 13% on the countries. Our policy fixes its weekday offsets from the burn-in.

## 2026-11-07 — R9 pre-registration: online weekday offsets (R5c-v2), confirmed on fresh M5 panels

- **Why.**
  - R8 showed that the gap to tuned smoothing on uncensored Rossmann is not about tracking speed.
  - In R5d's baselines, re-estimating the weekday profile online instead of fixing it from the burn-in lowers costs by 1.5–3% on Rossmann and up to 13% on the countries.
  - R5c fixes its weekday offsets from the 60-day burn-in.
- **The change (v2).** The weekday offsets are re-estimated every 7 days from the observed history: demand when uncensored, sales when censored, as the baselines' online factors are. Nothing else changes: α = 0.3, K = 4, refits every 28 days, 5 EM starts. With the offsets fixed, the new code reproduces R5c exactly (largest difference 0.0 on synthetic demand, both settings).
- **Fresh panels** from the M5 hierarchy, never used to evaluate any method of ours:
  - **store × department** (level 9): all 70 series; median burn-in mean 236 units a day.
  - **item × state** (level 11): 600 series sampled with seed 2 among the 3,369 with a burn-in mean of 3–300 units a day.
  - Each series starts at its first sale; critical ratio 0.7; 60-day burn-in.
- **Baselines.** Computed per series:
  - the published methods as specified (uncensored: SAA, √T moving window, shrinking window, NSAA, each raw or adjusted; censored: KM-SAA, KM window, Chen Algorithm 2, ES-cens, each raw, fixed or online-adjusted);
  - R5f's families (uncensored) and R5d's families (censored, equal information), tuned in hindsight.
- **Runs.**
  - v2 with K = 4 at α = 0.3, both settings: the primary candidate.
  - v1 (R5c unchanged) with K = 4 at α = 0.3: the effect of the online offsets.
  - v2 with K = 1 at α = 0.3: the regimes ablation.
  - v2 with K = 4 at α ∈ {0.1, 0.5}: for the R8b protocol.
- **Predictions** (bootstrap over series):
  - **R9-1 (primary):** with only sales observed, v2 is cheaper than the best published censored-demand method as specified, on each fresh panel (lower bound > 0).
  - **R9-2:** with demand observed, v2 is cheaper than the best published method as specified, on each fresh panel.
  - **R9-3:** v2 is cheaper than v1 (lower bound > 0) in at least 3 of the 4 panel × setting cells.
  - **R9-4:** K = 4 is cheaper than K = 1 for v2 in at least 3 of the 4 cells.
  - **R9-5:** with only sales observed and both tuned on other series (R8b protocol, α from {0.1, 0.3, 0.5}), v2 is cheaper than the best baseline on each fresh panel.
  - Reported without prediction: the comparisons tuned in hindsight, and the uncensored R8b comparison.
- **Also run, as exploratory and labelled so:** v2 on Rossmann and the countries. The change was motivated by those panels.
- **Code:** `scripts/r9_online_offsets.py`.
- **R9 amendment (2026-11-07), before any of our R9 runs finished.**
  - **Change.** For speed, the R9 code now filters the beliefs through each refit point for all series at once, and uses closed-form normal densities instead of `scipy.stats` calls. The slow version would take many hours per run on 600 long series.
  - **Reproduction.** Uncensored, it still reproduces R5c exactly. Censored, the different floating-point summation order flips a few ties between an order and a past sale: on the synthetic check, 2 of 2,160 days change, and total cost changes by −6×10⁻⁶.
  - **Consequence.** "v1" is therefore R5c up to rounding-level ties. The R9 runs were restarted with this code; the baselines, which do not use it, were not.

## 2026-11-07 — R10 pre-registration: the censored newsvendor result at other service levels (critical ratios 0.5 and 0.9)

- **Why.** The censored win under fair tuning (R8b: +5.0% on Rossmann) is at critical ratio 0.7 only. A reviewer will ask whether it depends on the service level.
- **Design.**
  - R5d's equal-information protocol at critical ratios 0.5 and 0.9, with every R5d baseline family recomputed at each ratio.
  - **Ours:** R5c via R9's fast code with fixed weekday offsets, which equals R5c up to rounding-level ties, over the level-speed grid {0.1, 0.3, 0.5, 0.7, 0.9}.
  - **Grading:** R8b's protocol (every method tuned on 30% of the series, scored on the other 70%; split 0 primary, 20 splits for spread), plus tuning in hindsight.
  - **Panels:** Rossmann (primary); the countries and M5 as compute allows.
- **Prediction R10-1 (primary):** on Rossmann, under the R8b protocol, ours is cheaper than the best baseline at both 0.5 and 0.9 (lower bounds > 0). No prediction for the other panels; short windows won on the countries at 0.7.
- **Code:** `scripts/r10_critical_ratios.py`, checked on synthetic demand. R9's `run_level` gained a critical-ratio argument whose default leaves its output unchanged (re-checked).

## 2026-11-07 — R5d outcome on M5 (censored, equal information)

- **M5 (600 items):**

  | Ours against | Result |
  |---|---|
  | KM-SAA | **+0.4% [−5.6, +4.9]**, a tie (+15.9% under the old asymmetric protocol) |
  | KM window as published | +18.6% [+14.3, +23.0] |
  | KM window, length tuned in hindsight (112 days) | +7.8% [+0.6, +14.0] |
  | Chen et al. Algorithm 2 | +54.7% |
  | ES-cens | +36.5% |
  | AIM, constant step 0.3, tuned in hindsight (the best baseline) | **−9.0% [−13.5, −5.5]** |

  Check: this run's candidate costs 0.5% less than R5c's run (orders floored at 0).
- **Final R5d grading over the three panels.**
  - **R5d-1** (beats the best baseline tuned in hindsight): met on Rossmann (+1.6%); not met on the countries (−25.3%) or M5 (−9.0%).
  - **R5d-2** (beats KM-SAA and Chen): met on Rossmann and the countries; **not met on M5**, where KM-SAA is a tie. Chen is beaten everywhere (+54.7% to +75.2%).
- **Reading.** With equal information, the published censored-demand methods as specified are beaten by 10–75% on Rossmann and the countries. On intermittent M5 items, our method ties KM-SAA and loses to a tuned subgradient method. The earlier "16–78%" claim is withdrawn.

## 2026-11-07 — R11 pre-registration: buying protection by turbulence regime (calibration before any learning)

- **Why.** In real hedging with the underlying alone, the regimes we can identify only shade the hedge ratio, by 0.02–0.03 (D3, R1, R3), so regime awareness could not pay. By the paper's own criterion, it should pay where the regime changes the action. A hedger who can buy protection faces such a choice:
  - in calm markets, a wing's premium is wasted;
  - in turbulent ones, gaps make delta hedging leak, and the wing caps the loss.
- **Design.**
  - The v3 panel (SPY, QQQ, IWM, XLF), with 20-day episodes and a short listed at-the-money call. R3's accounting: 2 bp spot costs, CRSP total-return gains.
  - **The wing:** the listed call on the same expiry with the smallest strike ≥ 1.05 × the initial spot that is quoted on the episode's first and last days.
    - Found for 96–99% of episodes. The median ask is 0.11% of spot for SPY, 0.41% for QQQ, 0.59% for IWM and 0.40% for XLF.
    - k wings are bought at the ask on day 0 and sold at the bid on the last day, or settled at intrinsic value when the episode ends on the expiry date. The spot position is the net delta of the call and the wings.
    - Quotes come from OptionMetrics (licensed). Per-episode arrays stay in `~/deephedging/.deephedging_real_runs/protorl_r11/`; only aggregates are committed.
  - **Regime:** R3's volatility HMM, fitted on returns before 2016, with the causal belief at the episode start.
  - **Analytic policies**, with k from {0, 0.25, 0.5, 0.75, 1, 1.5, 2} chosen by training-year CVaR5 (before 2016):
    - delta only (k = 0);
    - **blind:** one k for all episodes;
    - **regime, MAP at the start:** k_calm and k_turb, each chosen on the training episodes of its regime;
    - **regime, stakes blend:** SIW's stakes weight between k_calm and k_turb.
- **Primary quantity.** V = the CVaR5 gap, in basis points of the initial spot, of the stakes-blend policy over the blind policy on the validation and analysis windows (2016–2021). It is pooled as the mean over tickers, with a moving-block bootstrap (block length 20) for the interval.
- **Rule, fixed now.**
  - **Material** if V ≥ +5 bp and its 95% interval lies above 0. Then a learning comparison is pre-registered separately: ProtoHedge with spot and wing actions, single-library against regime-aware with SIW, plus Deep Hedging with and without the belief, on 2022–2024 and 2025.
  - Otherwise, a documented null.
- **Known before this run.** R3 used these windows to select spot-only hedgers, and 2022–2025 were its confirmation windows. No wing policy has been computed on any window.
- **Code:** `scripts/r11_protection_calibration.py` (`--extract`, `--calibrate`).

## 2026-11-07 — R11 outcome: a documented null. A tail-risk hedger wants about one wing per call in both regimes

- **Number of wings chosen on the training years:**

  | Ticker | Regime-blind | Calm | Turbulent | Wing cost |
  |---|---|---|---|---|
  | SPY | 1.0 | 1.5 | 1.0 | 11 bp |
  | QQQ | 1.0 | 1.0 | 0.75 | 41 bp |
  | IWM | 1.0 | 1.0 | 1.0 | 59 bp |
  | XLF | 1.0 | 0.5 | 1.0 | 40 bp |

  The regime does not change the action in a consistent direction.
- **Primary result.** The stakes blend against the blind policy gives V = +0.9 bp [−4.0, +6.5] (per ticker +4.8, −8.6, 0.0, +7.5). MAP at the start gives +1.6 bp [−4.1, +7.5]. **Not material:** this is a documented null, so no learning comparison is run on this design.
- **Exploratory, not regime-related.** The wing itself is valuable on 2016–2021. One wing per call (a call spread) raises CVaR5 from −155 to −112 bp (SPY), −171 to −105 (QQQ), −112 to −86 (IWM) and −123 to −113 (XLF), at a mean cost of 0–28 bp.
- **Reading.** Under a tail objective, protection pays in calm and turbulent markets alike, so the turbulence regime does not change the best protection. This is the fourth real-data hedging design (D3, R1, R3, R11) in which the identifiable regimes do not change the best action. It is consistent with the paper's criterion.

## 2026-11-07 — R7 pre-registration: HDPO's own real-data benchmark (Favorita), reimplemented

- **Why.** HDPO (Alvo, Russo & Kanoria, arXiv:2306.11246) is the current neural method for inventory control, and its real-data benchmark is public. The question: can an interpretable case-based policy, whose every order is an exact combination of real training situations' targets, match HDPO on HDPO's own benchmark?
- **Implementation.** The authors' code may not be executed on this machine (permission), so the benchmark is reimplemented in our own code from their configuration and from reading their code.
  - **Data:** the first 32,768 Favorita weekly traces, with their train, dev and test periods; 16 weeks of history, and the first 16 periods not scored.
  - **Random draws:** their costs and lead times, reproduced exactly with numpy seeds 28 and 41.
  - **Simulation:** zero initial inventory, their order of events, profit and lost demand.
  - **Loaded as data:** their data files and the pre-trained forecaster's weights.
  - The 106 negative weekly values (returns) are kept as in their data. Our policy's features treat them as zero.
- **Methods.**
  - **HDPO:** their data-driven network (26 raw inputs, 64×64 ELU, ReLU output, output bias 1), Adam lr 0.003, batch 8,192.
  - **Ours:** a case-based order-up-to policy over K = 64 real training situations chosen by k-means++ seeding, lr 0.01.
  - **The published newsvendor heuristic,** using their forecaster.
  - **The just-in-time oracle,** used only to normalise.
- **Deviation, for compute.** Early-stopping patience is 100 epochs instead of 500, with a cap of 1,000 epochs, for every trainable method. Their paper reports HDPO within 1% of its final dev profit after 100–280 gradient steps (25–70 epochs). Dev profit is checked every 10 epochs, and the best dev model is kept.
- **Seeds:** 3 per trainable method.
- **Reproduction check** (not a prediction about ours). HDPO's dev profit should come near the paper's 81% of just-in-time. That figure (Table 13) is for a fixed underage cost of 9; our setting draws the cost around 9.
- **Predictions** (paired bootstrap over the 32,768 traces, seed-averaged test profits):
  - **R7-1:** the case-based policy's test profit is within 2% of HDPO's (lower bound of the relative difference above −2%).
  - **R7-2:** the case-based policy beats the published newsvendor heuristic (lower bound > 0).
- **Smoke runs** (dev only, 1–3 epochs) were pipeline checks, not results: HDPO 252 per period, case policy 358, newsvendor 349, just-in-time 468.
- **Code:** `scripts/r7_favorita_benchmark.py`. Per-trace profits go to `results/r7/raw` (git-ignored); summaries are committed.

## 2026-11-07 — R5e final (all three panels) and R5f on M5

- **R5e, four regimes against one, same policy:**

  | Panel | Demand observed | Only sales observed |
  |---|---|---|
  | Rossmann | **+11.1% [+10.7, +11.4]**, 1,096/1,115 | **+4.3% [+3.9, +4.6]**, 946/1,115 |
  | Countries | +3.5% [+0.5, +7.3] | +2.1% [−0.2, +4.6] |
  | M5 items | −0.3% [−1.2, +0.4] | −0.3% [−1.1, +0.6] |

  - **R5e-1 not met:** with only sales observed, the lower bound is above 0 on Rossmann only (1 of 3; 2 needed).
  - **R5e-2 met:** Rossmann, demand observed.
  - **Reading.** The regimes pay where demand has recurring states (stores with promotions and holidays), and give nothing on intermittent item-level counts.
- **R5f on M5,** reported without a prediction. Ours (K = 4, demand observed) against each family's best variant:
  - √T window as published: −8.5% (reproduces R5c's −8.7%);
  - window length tuned in hindsight (28 days): −9.5%;
  - smoothing tuned in hindsight: −7.6%;
  - quantile tracking tuned in hindsight: −6.8%.

## 2026-11-07 — Machine restart: runs in progress lost and relaunched with checkpoints (no change to any protocol)

- **What was lost.** The laptop restarted at about 15:33 and stopped every run in progress:
  - all six R7 training runs (HDPO and the case-based policy, three seeds each);
  - the four R9 runs on item × state;
  - the R9 store × department chain, after six of its ten runs;
  - the R10 Rossmann chain, after the 0.5 baselines and α = 0.1.
- **What was kept.** Outputs are written only when a run finishes, so no file was left half-written. Every finished output is unchanged.
- **Change (implementation only).** R9/R10's `run_level` now saves its full state at refit points, at most every 10 minutes. R7's trainer saves model, optimiser, best model and random-number state at every dev check. A rerun resumes from the saved state.
  - **Check:** a run crashed on purpose mid-way and resumed gives exactly the uninterrupted output. Largest difference 0.0 for R9 censored and uncensored, with offsets online and fixed; identical parameters for R7's HDPO and case-based trainers.
- **Relaunch.** The lost runs restart from scratch with unchanged settings, through `scripts/lanes.py` (job list in `configs/lanes/nov7.txt`; finished outputs are skipped).

## 2026-11-07 — X5 pre-registration: regime-aware ProtoHedge vs ProtoHedge on ProtoHedge's simulated benchmarks, fresh seeds and paths, across the strength of stochastic volatility

- **Why.**
  - X2 is the paper's improvement over ProtoHedge on ProtoHedge's own benchmarks: test CVaR5 +3.7% [+2.9, +4.5] in the stochastic-volatility world, +0.9% in Black–Scholes.
  - X2 used one set of seeds and paths, and one strength of stochastic volatility.
  - The theory says the gain should grow as the regimes' best actions move apart: here, as volatility varies more. D2 showed the other end, where a conservative fixed volatility does as well as knowing the regime.
- **Design.** X2's design unchanged (code reused: `scripts/run_x5_protohedge_sweep.py` calls X2's task; protocol `configs/x5_protocol.yaml`), except:
  - **Worlds:** Black–Scholes, and the stochastic-volatility world at vol-of-vol 0.25, 0.5 (X2's world) and 1.0. Realised and implied vol-of-vol move together; everything else stays at the simple world's defaults.
  - **Fresh** model seeds 3–5 and path seeds 311–313 (X2 used 0–2 and 301–303).
  - **Agents:** regime-aware ProtoHedge with stakes (ours), single-library ProtoHedge (16 cases), regime-aware with averaging, Deep Hedging.
- **Smoke test** (3 epochs, 500 paths; pipeline check only). The HMM's fitted volatilities separate as vol-of-vol grows: Black–Scholes 19.1/19.8%, 0.25: 18.7/20.9%, 0.5: 18.1/21.9%, 1.0: 14.1/29.3%.
- **Predictions** (test CVaR5 change of ours against single-library ProtoHedge, CVaR averaged over seeds, bootstrap over test paths):
  - **X5-1 (confirmation of X2):** in X2's world (vol-of-vol 0.5), ours beats ProtoHedge (lower bound > 0).
  - **X5-2 (dose–response):** the gain is larger at vol-of-vol 1.0 than at 0.25 (lower bound of the difference > 0; independent paths per world).
  - **X5-3:** in Black–Scholes, ours is non-inferior (lower bound > −1%).
  - **X5-4:** ours beats ProtoHedge (lower bound > 0) in at least 3 of the 4 worlds.
  - Reported without prediction: against averaging and against Deep Hedging.
- **Expectation, written now.** X2's +3.7% may shrink on fresh paths, but should stay positive. At vol-of-vol 1.0, the gain should be clearly larger. Deep Hedging may still have the thinnest tails.

## 2026-11-07 — X5-1 outcome (interim: the other three worlds still running); R9 exploratory, Rossmann with demand observed

- **X5-1 met.** In X2's world (stochastic volatility, vol-of-vol 0.5), on fresh seeds 3–5 and fresh paths, regime-aware ProtoHedge beats single-library ProtoHedge on test CVaR5 by **+6.4% [+5.4, +7.3]** (bootstrap over 20,000 test paths, CVaR averaged over seeds).
  - CVaR5: ours −0.1567 (seeds −0.155, −0.156, −0.159), ProtoHedge −0.1674 (−0.162, −0.168, −0.172). Ours is better on every seed and varies less across seeds.
  - The mean P&L is unchanged (−0.0466 vs −0.0468), so the gain is in the tail, not bought with the mean. CVaR50 is −0.0796 vs −0.0821.
  - The HMM's volatilities on training returns are 18.4% and 22.0%.
  - Larger than X2's +3.7% on the original seeds. Both are within the spread one would expect from seed variation in ProtoHedge itself (its CVaR5 ranges over 0.011 across our three seeds).
  - X5-2 to X5-4 are graded when the other worlds finish. Nothing in the protocol changes.
- **R9 exploratory (labelled so in R9's pre-registration): v2 on Rossmann, demand observed, α = 0.3 (not tuned).** The online weekday offsets close the gap to tuned smoothing on the stores:
  - v2 vs v1 (R5c): **+7.2% [+6.9, +7.5]**, 1059/1115 stores cheaper;
  - v2 vs the best published method as specified (√T window, weekday-adjusted): +20.6% [+20.2, +21.0], all 1115 stores;
  - v2 vs the best family tuned in hindsight over all stores (exponential smoothing α = 0.7, weekday-adjusted): **+3.1% [+3.0, +3.3]**, 983/1115 stores. Before this change we lost to it by 3.5–4.4%.
  - **Caveat, as pre-registered.** Rossmann motivated the change, so this is exploratory. The confirmatory tests are R9-1..R9-5 on the fresh M5 panels; R9-2 (store×department, uncensored) already shows +8.9% against published.
  - The censored Rossmann run and the countries are still running.

## 2026-11-08 — R9 exploratory, Rossmann with only sales observed

- **v2 (online weekday offsets), α = 0.3 (not tuned), censored Rossmann**, under equal information:
  - against v1 (R5c): +1.6% [+1.1, +2.1], 621/1115 stores cheaper;
  - against the best published censored method as specified (KM moving window with online weekday factors): **+7.4% [+7.0, +7.8]**, 1018/1115;
  - against the best family tuned in hindsight over all stores (AIM, constant step 0.1, online factors): **+3.1% [+2.7, +3.5]**, 809/1115. v1 had +1.6% against it.
- On Rossmann, v2 now leads tuned baselines in both settings: +3.1% with demand observed and +3.1% with only sales observed.
- Still exploratory: Rossmann motivated the change. The R8b-style comparison (α tuned on 30% of stores) is graded once the α = 0.1 censored run is in. The countries run next.

## 2026-11-08 — R9 exploratory, the countries; two further speeds added (before running them)

- **v2, α = 0.3 (not tuned), 55 countries' daily COVID cases:**
  - **demand observed:** +17.4% [+11.9, +23.4] against v1 (54/55); +30.1% against the published √T window; **−11.7% [−25.1, −1.3]** against the 7-day window tuned in hindsight (30/55). v1 was 35% behind it.
  - **only sales observed:** +10.8% [+2.9, +19.4] against v1 (53/55); +11.9% against the best published censored method; **−11.8% [−16.1, −6.7]** against the tuned 7-day KM window (16/55). v1 was 25% behind it.
  - The online offsets close more than half the gap, but on this fast-moving series a short window still wins.
- **Added, before running:** v2 on the countries at α = 0.1 and 0.5 in both settings, R9-5's grid, for the R8b-style comparison (both tuned on 30% of the countries). About 5 minutes each. Exploratory, like the rest of this part. Jobs: `configs/lanes/r9_explore_countries.txt`.
- **Outcome of the added speeds (countries).** Tuned on 30% of the countries, v2 picks α = 0.3 again in both settings, and the 7-day window still wins on the other 70%: **−13.7% [−29.0, −0.2]** with demand observed, **−12.8% [−17.0, −8.3]** with only sales observed. Faster smoothing does not help (total cost by α ∈ {0.1, 0.3, 0.5}: 0.15/0.14/0.14 and 0.19/0.17/0.18 million). The countries remain the panel where a short window beats ours. A COVID wave is a trend, not a recurring state, so the regimes' structure does not fit it.

## 2026-11-08 — R9 outcome, part 1: R9-1 not met, R9-2 met, R9-5 not met (R9-3 and R9-4 wait for the item × state ablations)

- **R9-1 (primary) not met.** With only sales observed, v2 against the best published censored method as specified:
  - item × state: **+19.3% [+17.7, +20.9]** (KM-SAA with online factors), 522/600 series cheaper;
  - store × department: +2.4% [−2.1, +5.4] (KM window with online factors), 40/70. The lower bound is below 0, so R9-1 fails.
- **R9-2 met.** With demand observed, against the best published method as specified: store × department **+8.9% [+5.9, +12.3]** (√T window, adjusted); item × state **+6.2% [+5.2, +7.2]** (shrinking window, adjusted), 373/600.
- **R9-5 not met.** With only sales observed, both tuned on 30% of series: store × department +1.2% [−4.1, +5.3] against AIM. Not met whatever item × state gives.
- **R9-3, so far:** v2 beats v1 in both store × department cells (+6.1% [5.2, 7.0] and +4.5% [3.2, 5.7]); the item × state v1 runs are queued.
- **R9-4, so far:** regimes help with demand observed (+1.3% [0.3, 2.7]) and hurt with only sales observed (−1.7% [−2.5, −1.0], 9/70) on store × department. Both item × state cells must be positive.
- **Reported without prediction, against families tuned in hindsight** (an advantage the baselines have and ours does not):
  - item × state: **+2.0% [+1.3, +2.9]** with demand observed (ES 0.2, adjusted), +0.2% [−0.6, +1.2] with only sales observed (AIM);
  - store × department: +0.5% [−1.6, +2.1] and −1.6% [−5.3, +1.1].
  - So on the fresh Walmart panels, v2 ties or beats every tuned baseline, where v1 lost to them by 6.8–9.5% on R5f's M5 items. Uncensored R8b on store × department: +1.8% [−2.0, +4.4].

## 2026-11-08 — X5 outcome: 2 of 4. The gain over ProtoHedge reproduces in ProtoHedge's stochastic-volatility benchmark but does not grow with vol-of-vol

Test CVaR5 change of regime-aware ProtoHedge (stakes) against single-library ProtoHedge; seeds 3–5, fresh paths; + = less tail risk.

| World | HMM vols | Change | 95% interval |
|---|---|---|---|
| Black–Scholes | 19.3 / 19.4% | −0.09% | [−0.40, +0.20] |
| SV, vol-of-vol 0.25 | 18.8 / 20.5% | −0.54% | [−0.78, −0.30] |
| SV, vol-of-vol 0.5 (X2's, the default) | 18.4 / 22.0% | **+6.38%** | [+5.38, +7.34] |
| SV, vol-of-vol 1.0 | 14.8 / 31.5% | −0.21% | [−0.84, +0.46] |

- **X5-1 met** (reported earlier). **X5-3 met:** −0.09%, lower bound −0.40% > −1%.
- **X5-2 not met:** gain(1.0) − gain(0.25) = +0.33% [−0.34, +1.05].
- **X5-4 not met:** a gain only in the default world (1 of 4).
- **Mean P&L** is the same in every world (within 0.0005). At vol-of-vol 1.0, CVaR50 is slightly better (−0.0810 vs −0.0828).
- **What the per-path diagnostics show** (recorded in each run; not a new test):
  - In Black–Scholes and at vol-of-vol 0.25, **no test path ends in the HMM's volatile state** (the late-volatile CVaR is undefined), and the volatile library is built by the fallback, from the states with the highest belief in it. So the regime-aware hedger is in effect one 8-case library, and parity is what it should give there.
  - At vol-of-vol 1.0 the regimes separate (14.8% and 31.5%), but in the paths ending in the volatile state, ours and ProtoHedge have the same tail: CVaR5 −0.220 vs −0.224.
  - In the default world, ours is far better there: −0.156 vs −0.188.
- **Reading.** The improvement over ProtoHedge is real and reproducible in ProtoHedge's own stochastic-volatility benchmark: +3.7% on X2's seeds and paths, +6.4% on fresh ones, six seeds in all.
  - It does not follow the dose–response the theory suggested.
  - Where the volatility varies more, the hedge already sees the implied volatility, and two volatility states add nothing over it. This is the same reason as in the four real-data hedging nulls.
  - The paper must state the gain as specific to that benchmark, not as growing with stochastic volatility.
- Regime averaging and Deep Hedging (reported without prediction) are still running.

## 2026-11-08 — R7 outcome: reproduction passes; R7-1 narrowly not met (−2.33%), R7-2 met (+15.4%)

Test profit per period on HDPO's Favorita benchmark (32,768 weekly traces, scored weeks 150–170), seed-averaged:

| Method | Dev | Test | Test, % of just-in-time |
|---|---|---|---|
| Just-in-time oracle | 467.97 | 442.49 | 100% |
| HDPO (3 seeds) | 389.31 | 358.82 | 81.1% |
| Case-based order-up-to policy, 64 real cases (3 seeds) | 380.68 | 350.45 | 79.2% |
| Published newsvendor heuristic | 349.31 | 303.78 | 68.7% |

- **Reproduction check passes.** HDPO reaches 83.2% of just-in-time on dev and 81.1% on test; the paper reports 81.3% (Table 13). The reimplementation is faithful.
- **R7-1 not met, narrowly:** case vs HDPO **−2.33% [−2.44, −2.23]**. The lower bound is below −2%.
  - It is a plateau, not a compute cap. Two case seeds reached the 1,000-epoch cap, but their dev profit had gained only about 0.2 over the last 300 epochs. The third stopped early at 711.
  - The three seeds agree within 0.15 on test (350.38–350.52); HDPO's within 0.3.
- **R7-2 met:** case vs the published newsvendor heuristic **+15.4% [+15.1, +15.7]**.
- **Reading.** On the current neural method's own real-data benchmark, an interpretable policy whose every order is an exact combination of 64 real training situations keeps 97.7% of HDPO's profit. It closes 85% of the gap between the published heuristic and HDPO. The pre-registered 2% margin is missed by a third of a point.
- Training time includes the 4-hour pause on 7–8 November (no effect on results).

## 2026-11-08 — R10 outcome: met. The censored win under fair tuning holds at critical ratios 0.5 and 0.9

Rossmann, only sales observed, equal information. Ours is R5c with fixed offsets, the R8b protocol (every method tuned on 30% of the stores, scored on the other 70%; split 0 primary):

| Critical ratio | Ours vs best baseline, tuned on 30% | 95% interval | 20 splits | Stores better | Tuned in hindsight |
|---|---|---|---|---|---|
| 0.5 | **+2.0%** (ours α 0.1; AIM, constant step 0.1, online factors) | [+1.1, +2.9] | +1.1 to +2.5% | 540/781 | +2.2% [+1.4, +2.9] |
| 0.7 (R8b) | +5.0% | [+4.3, +5.8] | +4.3 to +5.1% | — | +4.9% |
| 0.9 | **+7.4%** (ours α 0.3; 14-day KM window, online factors) | [+6.5, +8.2] | +7.2 to +8.1% | 637/781 | +7.8% [+7.1, +8.5] |

- **R10-1 met:** both lower bounds are above 0, and every split is positive.
- **The lead grows with the service level.** The censored likelihood matters more the further into the tail the order must reach, where a sales-only window sees the least.
- The other panels were not run (compute went to R7/R9/X5).

## 2026-11-08 — X5, the comparisons reported without prediction: averaging and Deep Hedging

Test CVaR5 change of regime-aware ProtoHedge (stakes) against each agent; + = ours has less tail risk:

| World | vs averaging | vs Deep Hedging | CVaR5: DH / ProtoHedge / ours |
|---|---|---|---|
| Black–Scholes | +0.27% [+0.12, +0.40] | +0.02% [−0.58, +0.65] | −0.0605 / −0.0605 / −0.0605 |
| SV 0.25 | +0.33% [−0.17, +0.85] | −7.89% [−9.33, −6.48] | −0.157 / −0.169 / −0.170 |
| SV 0.5 | +0.60% [+0.32, +0.87] | −3.86% [−4.79, −3.00] | −0.151 / −0.167 / −0.157 |
| SV 1.0 | +0.15% [−1.66, +1.97] | −14.10% [−17.38, −10.89] | −0.153 / −0.175 / −0.175 |

- **The gain over ProtoHedge in the default world comes from the per-regime libraries, not the rule.** Averaging the same libraries gets most of it (−0.1576 against ProtoHedge's −0.1674); stakes adds a further 0.6%. Stakes is ahead of averaging in every world, significantly in two.
- **Deep Hedging keeps the thinnest tails under stochastic volatility,** as in X2. In the default world, ours closes about 60% of ProtoHedge's gap to Deep Hedging (0.0107 of 0.0165); elsewhere the case-based hedgers close none of it. In Black–Scholes all four agents tie.
- **Reading for the paper.** Case-based hedging (ProtoHedge) has a real cost under stochastic volatility: 7–14% more tail risk than Deep Hedging. Regime libraries recover most of it in ProtoHedge's default benchmark only.

## 2026-11-08 — R9 outcome, part 2: R9-3 met (4/4), R9-4 not met (2/4). Final R9 tally: R9-2 and R9-3 met; R9-1, R9-4 and R9-5 not met

The item × state ablations (v1, and v2 at α 0.1 and 0.5) are done.

| Cell | v2 vs v1 (R9-3) | v2 K = 4 vs K = 1 (R9-4) |
|---|---|---|
| store × dept., demand observed | +6.1% [+5.2, +7.0], 69/70 | +1.3% [+0.3, +2.7], 48/70 |
| store × dept., only sales observed | +4.5% [+3.2, +5.7], 61/70 | −1.7% [−2.5, −1.0], 9/70 |
| item × state, demand observed | **+6.2% [+5.8, +6.6]**, 590/600 | **+0.8% [+0.6, +1.0]**, 364/600 |
| item × state, only sales observed | **+4.9% [+4.6, +5.3]**, 560/600 | **−1.0% [−1.3, −0.7]**, 127/600 |

- **R9-3 met (4 of 4).** Online weekday offsets beat fixed ones by 4.5–6.2% in every cell, on 87–99% of series.
- **R9-4 not met (2 of 4).** The split is the same on both panels: four regimes beat one when demand is observed and lose when only sales are observed. This matches R5e (four regimes beat one censored only on Rossmann). A likely cause, not tested: under censoring each regime's case library has fewer exact observations, so its Kaplan–Meier quantile is noisier than one pooled library's.
- **R8b-style, item × state** (both tuned on 30% of series, scored on 70%; reported without prediction for this panel): demand observed **+3.8% [+3.0, +4.7]**, 349/420 (v2 α 0.1 vs ES 0.2, adjusted); only sales observed −0.5% [−1.5, +0.5] (v2 α 0.1 vs AIM). R9-5 was already not met on store × department; item × state is a tie.
- **Final R9 reading.** Online weekday offsets are a clear improvement (R9-3) and beat the best published method with demand observed on both fresh panels (R9-2). With only sales observed, v2 beats the published methods on item × state by 19% but not on store × department, and it ties AIM tuned on other series. The regimes are worth about 1% with demand observed and cost about 1–2% without.

## 2026-11-08 — R9 exploratory, Rossmann under R8b's protocol (exploratory: Rossmann motivated the change)

v2 at α ∈ {0.1, 0.3, 0.5} and every baseline family tuned on 30% of the stores, scored on the other 70% (split 0):
- **Demand observed:** v2 (α 0.3) vs ES 0.7 (weekday-adjusted): **+3.2% [+3.0, +3.5]**, 693/781 stores. Under the same protocol v1 was 3.5% behind (R8b-1 not met).
- **Only sales observed:** v2 (α 0.1) vs AIM (constant step 0.1, online factors): **+7.4% [+6.9, +7.9]**, 694/781. v1 was +5.0% (R8b-2).
- So with weekday offsets updated online, our method leads on Rossmann in both settings under fair tuning. Exploratory; the confirmatory evidence is R9's fresh M5 panels, where the uncensored lead under this protocol is +1.8% [−2.0, +4.4] (store × dept.) and +3.8% [+3.0, +4.7] (item × state).

## 2026-11-08 — X6 pre-registration: ProtoHedge's own configuration. Reproduce the paper's gap to Deep Hedging, then test regime-aware ProtoHedge there (before any X6 run)

- **Researcher's request.** Check that our ProtoHedge and Deep Hedging match the gap the ProtoHedge paper reports, and only then confirm our improvement over ProtoHedge, in both Black–Scholes and stochastic volatility, testing different settings of our model.
- **Why our setup may not reproduce the paper.** The ProtoHedge paper (Faloughi, Guo & Luk, ICAIF 2025, Tables 1–2) uses a different configuration from X2/X5:
  - 20 steps of dt = 0.02, where we used 10;
  - 800 epochs, where we used 400;
  - K = 100 (Black–Scholes) or 500 (stochastic volatility) prototypes, where we used 16;
  - it reports CVaR at 50%, its training objective, where we graded CVaR5.
  - Batch size 32, Adam 1e-3, the CVaR50 objective and the world's other parameters (costs, trade bounds, a 4-step option, vol 0.2, vol-of-vol 0.5, mean reversion 2.0 / 0.1) already match.
- **The gap we have, and the gap the paper reports.** In X5's default world (16 cases, 10 steps), ProtoHedge's CVaR50 is 7.6% worse than Deep Hedging's (−0.0821 against −0.0763). The paper reports −0.33%, and −0.40% in Black–Scholes. So X2/X5 compared against a ProtoHedge much weaker than the published one, and their gains may not survive against the published configuration.
- **Design** (`configs/x6_protocol.yaml`, `scripts/run_x6_protohedge_paper.py`; the timing and smoke tests are not used):
  - Worlds: the paper's Table 1, i.e. the simple world with 20 steps, in Black–Scholes (K = 100) and stochastic volatility (K = 500).
  - Paths: 10,000 training, 1,000 validation, 20,000 test; fresh path seeds 321–323.
  - Training: 800 epochs; fresh model seeds 6–10.
  - Every case-based agent has the same total number of cases K.
- **Agents.**
  - Main, both worlds:
    - Deep Hedging;
    - ProtoHedge with K cases;
    - regime-aware ProtoHedge, two regime libraries of K/2 with the stakes rule;
    - the same libraries averaged.
  - Settings of our model (stochastic volatility only):
    - three regimes with libraries of about K/3 (a 3-state HMM; `MultiRegimeProtoHedgeAgent`, which equals the two-regime agent at R = 2, checked);
    - X5's library size: 8 cases per regime against a 16-case ProtoHedge.
- **Grading.** Relative change in CVaR_α, with CVaR averaged over the 5 seeds; + = less risk. Bootstrap over test paths (2000 replicates, seed [20261108, world]).
- **Gate X6-0 (replication).** In each world, ProtoHedge's test CVaR50 point estimate is within 1% of Deep Hedging's ((PH − DH)/|DH| > −1%; paper: −0.40%, −0.33%). If the gate fails in a world, that world's X6-1 to X6-3 are reported, but they are not a test in the paper's regime. The failure itself is reported as a failure to reproduce the published gap.
- **Predictions** (regime-aware ProtoHedge with the stakes rule against ProtoHedge):
  - **X6-1 (primary), stochastic volatility:** less tail risk in CVaR5, lower bound > 0.
  - **X6-2, stochastic volatility:** non-inferior in CVaR50, the paper's metric (lower bound > −1%).
  - **X6-3, Black–Scholes:** non-inferior in CVaR5 (lower bound > −1%).
  - **X6-4, stochastic volatility, X5's library size:** 8 cases per regime beat a 16-case ProtoHedge in CVaR5, lower bound > 0. This is X5-1 at the paper's horizon.
- **Reported without prediction:**
  - every agent against Deep Hedging;
  - stakes against averaging;
  - three regimes against two and against ProtoHedge;
  - ProtoHedge with K cases against 16;
  - CVaR1 (the paper's tail metric in its Figure 2) and the mean;
  - our absolute CVaR50 levels against the paper's implied utilities (Deep Hedging about −0.058 in Black–Scholes and −0.090 in stochastic volatility).
- **Expectation, written now.** A 500-case ProtoHedge should be much closer to Deep Hedging, leaving less room for regime libraries. I expect the gate to pass or nearly pass in Black–Scholes, and X6-1's gain to be smaller than X5's +6.4%, possibly not significant. If it vanishes, the improvement over ProtoHedge claimed in the paper is limited to small libraries, and the paper must say so.
- **Compute.** 55 runs, about 130 CPU-hours (timing test: 12 s per epoch for a 500-case ProtoHedge, 18 s for the regime agent, 2.5 s for Deep Hedging, plus about 15 minutes of setup). Run on 8 workers through `configs/lanes/x6.txt`.

## 2026-11-09 — X6 outcome: Black–Scholes reproduces the paper's gap, stochastic volatility does not; regime-aware ProtoHedge loses in the paper's configuration (gate SV failed; X6-1, X6-2, X6-4 not met; X6-3 met)

All 55 runs finished (no failures). Graded by `scripts/run_x6_protohedge_paper.py --grade` (results/x6/SUMMARY.md, comparisons.csv). Change in CVaR averaged over seeds 6–10, + = less risk, 95% bootstrap interval over the 20,000 test paths.

| Pre-registered check | Result | Verdict |
|---|---|---|
| X6-0 BS: ProtoHedge (100 cases) within 1% of Deep Hedging in CVaR50 (paper −0.40%) | +0.14% [+0.05, +0.22] | passed |
| X6-0 SV: ProtoHedge (500 cases) within 1% of Deep Hedging in CVaR50 (paper −0.33%) | −21.3% [−22.5, −20.1] | **failed** |
| X6-1 SV (primary): regime-aware beats ProtoHedge in CVaR5 | −14.1% [−15.1, −13.2] | not met |
| X6-2 SV: non-inferior in CVaR50 (lower bound > −1%) | −10.6% [−11.0, −10.2] | not met |
| X6-3 BS: non-inferior in CVaR5 (lower bound > −1%) | −0.02% [−0.21, +0.15] | met |
| X6-4 SV, 8 per regime vs a 16-case ProtoHedge, CVaR5 | −4.6% [−6.0, −3.1] | not met |

- **Replication.** Deep Hedging reproduces the paper's implied utilities exactly (CVaR50 −0.0583 in BS, −0.0901 in SV, against about −0.058 and −0.090). Our ProtoHedge reproduces the paper in Black–Scholes (it ties Deep Hedging) but not under stochastic volatility: −0.1093 against the paper's ≈ −0.0903. With the paper's unhedged utility (≈ −0.125), our 500-case ProtoHedge recovers about half of Deep Hedging's improvement over not hedging; the paper's recovers almost all of it. This is a failure to reproduce the published gap. By the pre-registered rule, X6-1 to X6-3 in SV are reported but are not a test in the paper's regime.
- **More cases do not help our ProtoHedge.** A 16-case ProtoHedge beats the 500-case one in SV (CVaR5 −0.210 against −0.230, i.e. 500 cases are −9.4% [−9.9, −8.98]). The paper chose K = 500 for this world by cross-validation, so in its implementation more cases helped; in ours they do not. The gap is therefore likely in training or in a setting the paper's code uses and ours does not, not in the number of prototypes. The features match the paper's (spot and option price, their deltas, time to maturity). Not diagnosed.
- **Regime-aware ProtoHedge in the paper's configuration** (reported, even though the SV gate failed): worse than ProtoHedge in every tail metric (CVaR50 −10.6%, CVaR5 −14.1%, CVaR1 −16.3%); better on only 2 of 5 seeds. Training is unstable across seeds: CVaR5 of the regime agent ranges from −0.192 to −0.417 (ProtoHedge −0.197 to −0.309; Deep Hedging −0.163 to −0.164). On paths ending in the volatile state it is also worse (CVaR5 −0.267 against −0.223). The fitted states are 16.9% and 26.1% volatility.
- **Reported without prediction.** Stakes against averaging: CVaR5 −0.5% [−1.2, +0.2] (tie), CVaR50 −4.7%. Three regimes: better than two (+10.7% CVaR5) but still worse than ProtoHedge (−1.9% [−2.9, −0.9]). Every case-based agent is far behind Deep Hedging in SV (ProtoHedge −40.5% in CVaR5). In BS all four hedgers tie (every difference within 0.25%). The mean P&L is close for all agents (−0.0586 to −0.0629 in SV).
- **Against the expectation written before the runs.** The gate passed in BS as expected. In SV it failed by far more than expected. X6-1's gain did not just shrink: it reversed, also with X5's small libraries (X6-4). So X5's +6.4% is specific to X2's configuration (10 steps, 400 epochs) and does not hold at the paper's 20-step horizon.
- **Consequence for the paper.**
  - Withdraw the claim of an improvement over ProtoHedge "on its own benchmark". Report X2/X5 as a shorter configuration of ProtoHedge's markets, and X6 as (a) a failure to reproduce the published stochastic-volatility gap and (b) a loss for regime-aware ProtoHedge in the published configuration.
  - The table "when regime-aware decisions pay" gets: SV hedging, no gain over the strongest regime-blind policy (Deep Hedging).
  - The wording "ProtoHedge's own benchmarks" is removed from the abstract, the section title, the appendix and the ledger.
- **Not done (needs a decision).** Diagnose why our 500-case ProtoHedge falls short of the paper's: compare with the options in the original code (learned distance weights, similarity temperature, movable prototypes), then rerun the SV block (about 1 day of compute). If X6 is rerun after a fix, that rerun gets its own pre-registration; this outcome stands.

## 2026-11-10 — X7 pre-registration: ProtoHedge's original code (protohedge-main) against the paper's Table 2 (before any full run)

- **Researcher's request.** Run ProtoHedge's original code, check that it reproduces the paper, then build our method on top of it and try to improve on ProtoHedge.
- **The code.** `protohedge-main/` (Faloughi, MIT licence; a fork of Buehler's Deep Hedging, TensorFlow), added by the researcher. It is third-party and kept out of git (`.gitignore`), imported through the shim `.ph_pkg/deephedging`. It runs in a new environment, `ph_tf213` (TensorFlow 2.13.1, the version in the authors' notebook output; TFP 0.21, cdxbasics 0.2.141, numpy 1.24.3). Read before running: no network, subprocess or file access beyond its own training cache.
- **What reading it showed, before any run.**
  - The architecture matches the paper and our PyTorch port: fixed standardised prototypes, a Dense(32, relu)–Dense(D) encoder applied to states and prototypes, softmax over minus the squared distance, soft-clipped learned actions.
  - **The prototypes are states visited by a trained Deep Hedging agent** (`prototypes_extraction.ipynb`: delta = cumsum(DH actions) − actions). Our X2/X5/X6 cases were states of a Black–Scholes delta hedge with the option held at zero. Under stochastic volatility Deep Hedging trades the option (in a 2-epoch smoke run its mean option holding is already 0.67), so our cases did not cover the states a good hedger visits. This is the leading explanation of X6's failure to reproduce; in Black–Scholes, with the spot only, the two sources nearly coincide, which matches X6 reproducing the paper there.
  - The paper's utility is the gym's per-path OCE utility (CVaR at 50% with the learned threshold), averaged; the training loss is −utility − utility0 (0.214 ≈ 0.090 + 0.125 in the authors' SV log). Their notebooks evaluate on fresh test worlds (seeds 21–50, 5,000 paths); `run_train.py` compares on the training world. We report both.
- **Design** (`scripts/x7_ph_orig.py`; the 2-epoch smoke runs are deleted and not used):
  - Worlds: their `SimpleWorld_Spot_ATM`, 20 steps, 10,000 training paths with the default seed, validation `world.clone(samples=1000)`, Black–Scholes and stochastic volatility.
  - Deep Hedging: the notebooks' config (depth 3, softplus, CVaR via lmbda = 1, 800 epochs, batch 32, Adam; SV adds lr 1e-3, clipvalue 1, global_clipnorm 1).
  - Prototypes: the notebook procedure on the trained Deep Hedging agent's states (StandardScaler, KMeans(random_state = 0), medoids); K = 100 (BS), 500 (SV), and 16 for reference.
  - ProtoHedge: `agent_type = "protopnet"` with the notebooks' trainer config.
  - Model seeds 0, 1, 2 (TensorFlow and numpy seeds; the authors did not seed initialisation). ProtoHedge seed s uses the prototypes of Deep Hedging seed s.
  - Test: 10 fresh worlds (seeds 21–30, 5,000 paths each, as their SV notebook), 50,000 paths per world.
- **Gate X7-0 (reproduction).** In each world, ProtoHedge's mean test utility is within 1% of Deep Hedging's ((PH − DH)/|DH| > −1%; paper −0.40%, −0.33%).
- **Check X7-1.** Deep Hedging's improvement over the unhedged utility is within ±0.005 of the paper's (+0.0457 BS, +0.0344 SV).
- **Reported without prediction.** In-sample numbers; per-seed gaps; ProtoHedge with 16 prototypes; CVaR5 and CVaR1 of the gains.
- **Expectation, written now.** X7-0 passes in both worlds (the code is the authors'). If it fails under stochastic volatility, the published gap is not reproducible from the released code either.
- **What follows (each pre-registered separately).** (i) If X7-0 passes, our PyTorch port is rerun with Deep-Hedging-visited prototypes, to confirm that the prototype source explains X6. (ii) Regime-aware ProtoHedge is implemented on top of the original code (per-regime prototype libraries from Deep-Hedging-visited states, the stakes rule with the HMM belief). It is developed on separate seeds and test worlds, then confirmed on fresh ones.
- **Compute.** 6 chains (2 worlds × 3 seeds) of Deep Hedging, ProtoHedge at the paper's K and with K = 16, about 3 hours each, on 6 workers (`configs/lanes/x7.txt`).

## 2026-11-10 — R12 pre-registration: the censored newsvendor at high service levels on all five panels, with the regime and rule ablations (before any run)

- **Researcher's request.** A real-data experiment where our work genuinely shows improvement, verified for mistakes and unrealistic assumptions before running.
- **Why high service levels.** On Rossmann, with only sales observed and every method tuned on 30% of the stores, our lead over the best published method grows with the service level: +2.0% at a critical ratio of 0.5, +5.0% at 0.7 and +7.4% at 0.9 (R10, R8b). The censored likelihood matters more the further into the tail the order must reach. A tail service level also makes mistakes lopsided, one of the three conditions under which our theory says the regimes and the stakes rule should matter. R10 ran only Rossmann.
- **Design** (`scripts/r12_high_service.py`):
  - **Setting.** R5d's equal-information protocol: every method sees the same uncensored 60-day burn-in, then only sales min(D, q) and the stockout flag. Perishable daily newsvendor, cost h(q − D)⁺ + b(D − q)⁺ with h = 1 and b = cr/(1 − cr), demand scaled by the burn-in mean.
  - **Critical ratios.** 0.7, 0.9 and 0.95 (0.95 is new on every panel).
  - **Panels.**

    | Panel | Series | Days | Demand | Previous use |
    |---|---|---|---|---|
    | Rossmann | 1,115 | 592–942 | customers, open days | R5–R10; 0.7 and 0.9 seen |
    | OWID countries | 55 | 512–884 | COVID-19 tests per thousand | R5c–R8b, at 0.7 |
    | M5 items | 600 | 1,594–1,941 | units sold, item × store | R5c–R5e, at 0.7 |
    | M5 item × state | 600 | 439–1,941 | units sold | R9, at 0.7 |
    | M5 store × department | 70 | 1,940 | units sold | R9, at 0.7 |

  - **Ours.** R9's v2, frozen: R5c with online weekday offsets, K = 4 demand regimes, and the stakes rule (the cr-quantile of the belief-weighted mixture of the regime case libraries), with level speed α ∈ {0.1, 0.3, 0.5, 0.7, 0.9}.
  - **Ablations,** at cr 0.95 only, each with its own α tuned the same way:
    - K = 1 (no regimes);
    - averaging (the belief-weighted average of per-regime quantiles);
    - MAP (the most likely regime's quantile).
  - **Baselines.** Every R5d family as published, with raw, fixed or online weekday factors (52 variants): KM-SAA, KM moving windows, Chen et al. Algorithm 2, ES with the stockout fix, AIM with decaying and constant steps.
- **Tuning protocols.**
  - **Temporal (primary; new, with no look-ahead).** Each method's variant (ours: α) is chosen on the first half of every series' scored days and scored on the second halves.
  - **R8b (secondary).** Chosen on 30% of the series (whole period), scored on the other 70%; split 0, plus 20 splits for spread.
  - **Hindsight (reported).**
  - Intervals: bootstrap over series (2,000 replicates).
- **Checks run before this entry** (`--check`, all passed), on 12 random Rossmann and 12 random M5 item × state series at cr 0.95:
  1. The new rule option leaves the default output bit-identical, and the three rules coincide at K = 1.
  2. No look-ahead: multiplying demand after day 210 by random factors leaves every order through day 210 unchanged, for all three rules and every baseline variant.
  3. Only sales are seen: raising demand on every stockout day (212–424 days per check) leaves every order unchanged, for all three rules and every baseline variant.
  4. The cost function.
- **Assumptions, stated rather than fixed.**
  - Observed sales, customers or tests are treated as demand (trace-driven simulation; real stockouts in the data are not observable).
  - The perishable daily newsvendor has no carry-over and no lead time; lead times were R6, where a KM window won.
  - Orders are continuous.
  - Rossmann customers stand for demand for a capacity decision.
  - These are the setting of the published censored-newsvendor methods we compare against.
- **Predictions** (temporal protocol, ours = K = 4 with the stakes rule):
  - **R12-1 (primary).** Rossmann, cr 0.95: ours is cheaper than the best baseline (lower bound > 0).
  - **R12-2.** At cr 0.95, ours beats the best baseline (lower bound > 0) on at least 3 of the 5 panels.
  - **R12-3.** Ours' lead over the best baseline is larger at 0.95 than at 0.7 on at least 4 of the 5 panels.
  - **R12-4 (regimes).** Rossmann, cr 0.95: K = 4 is cheaper than K = 1 (lower bound > 0).
  - **R12-5 (rule).** At cr 0.95, stakes is non-inferior to averaging (lower bound > −1%) on at least 4 of the 5 panels, and beats MAP on Rossmann (lower bound > 0).
- **Reported without prediction.** Every comparison at 0.7 and 0.9; R8b and hindsight results; series-better counts; averaging against the best baseline.
- **Expectation, written now.**
  - R12-1 likely holds (R10's trend).
  - R12-2 is uncertain: at 0.7 a short window won on the countries and AIM on the M5 items.
  - R12-4 is uncertain: four regimes beat one by 4% censored on Rossmann at 0.7 (R5e), but lost 1–2% on M5 (R9-4). Per-regime Kaplan–Meier tails are noisier at high ratios.
  - Stakes should not lose to averaging, and should beat MAP.
- **Compute.** 150 runs of ours plus 15 baseline jobs, about 80 CPU-hours, through `configs/lanes/r12.txt` (primary cells first).

## 2026-11-10 — X8 development plan (not confirmatory): regime-aware ProtoHedge on the original code

- **Code.** `src/protorl/finance/tf_regime_proto.py` and `scripts/x8_regime_ph_orig.py`. Our agent uses the original `ClusteredProtoLayer`, one per regime (K/2 Deep-Hedging-visited prototypes each, split by the HMM belief at the state, one shared scaler). The original trainer, gym and extraction are used, and nothing in `protohedge-main` is modified. The agent is injected by patching the gym's `AgentFactory` name at import, and it keeps `agent_type = "protopnet"` so the gym skips its extra soft-clip, as for ProtoHedge. The belief is the causal 2-state HMM P(volatile) before each decision, added as a per-step world feature.
- **Development runs.**
  - Stochastic volatility, model seeds 0–2. These reuse X7's Deep Hedging and ProtoHedge from its training cache.
  - Scored on development test worlds 41–45 (5,000 paths each), which X7 does not use.
  - Agents: regime-aware with stakes and with averaging, ProtoHedge given the belief as a feature, Deep Hedging given the belief, and X7's ProtoHedge and Deep Hedging re-evaluated.
- **Purpose.** Find a configuration of our method that improves on the original ProtoHedge. Any variant chosen here is then pre-registered and confirmed on fresh model seeds and fresh test worlds 61–70 (`--phase confirm`). Development results are reported as development only.
- **Smoke tests** (2 epochs, separate caches, deleted): the regime agent, ProtoHedge given the belief and Deep Hedging given the belief all run end to end. Fitted states: 17% and 26% volatility.

## 2026-11-11 — X7 outcome: gate X7-0 not met on the three-seed mean, because ProtoHedge fails to train on one seed of three in each world; the other two seeds reproduce Table 2. X7-1 met

| World | DH − unhedged (paper) | PH − unhedged (paper) | PH vs DH, mean of 3 seeds (paper) | PH vs DH per seed |
|---|---|---|---|---|
| Black–Scholes | +0.04514 (+0.04570) | +0.04081 (+0.04547) | −7.50% (−0.40%) | s0 −0.22%, s1 −21.99%, s2 −0.30% |
| Stochastic vol. | +0.03306 (+0.03440) | +0.02841 (+0.03410) | −5.16% (−0.33%) | s0 +0.03%, s1 −15.37%, s2 −0.15% |

Test utility on 10 fresh worlds (seeds 21–30, 50,000 paths); in-sample numbers agree (−6.83%, −3.88%). Full table: `results/x7/SUMMARY.md`.

- **Gate X7-0 not met** in either world as pre-registered (the threshold was −1% on the three-seed mean).
- **X7-1 met.** Deep Hedging's gain over the unhedged utility is within 0.0006 (BS) and 0.0013 (SV) of the paper's.
- **Why the mean fails.** ProtoHedge seed 1 stalls on a worse plateau in both worlds; its Deep Hedging, which supplies its prototypes, is as good as the other seeds' (SV test utility −0.09021 vs −0.09036, −0.09023). In SV its training loss sits near 0.230 from epoch 5 to 800, against a best of 0.213 for seeds 0 and 2. The trainer keeps the epoch with the lowest training loss, so this is the best seed 1 reached. Seeds 0 and 2 reproduce the paper's gap in both worlds (−0.22% and −0.30% in BS; +0.03% and −0.15% in SV, against −0.40% and −0.33%). The authors did not seed initialisation and report one run per world, so a one-in-three failure rate is compatible with their table.
- **The released code with the authors' prototype extraction therefore reproduces the paper on two of three seeds.** Our X6 port, with prototypes from a Black–Scholes delta hedge holding the option at zero, was 21% behind on every seed. This supports the prototype source as the explanation of X6. It was not tested separately in our port: that rerun was conditional on X7-0 passing, and it is not needed now that X8 builds on the original code.
- **Reported without prediction.**
  - On its successful seeds, ProtoHedge matches Deep Hedging on CVaR50, the objective both are trained on. It has fatter tails under stochastic volatility: CVaR5 of the gains −0.1777 and −0.1734 vs −0.1632 and −0.1623 (8.9% and 6.8% worse), and CVaR1 18.5% and 15.2% worse. In Black–Scholes the tails are close (CVaR5 2.4% and 3.0% worse).
  - ProtoHedge with 16 prototypes is erratic across seeds: within 0.1% of Deep Hedging on SV seed 0, 6% behind on SV seed 2, and up to 26% behind in BS.
- **Consequence for X8.** ProtoHedge's training failures dominate seed-to-seed variation, so X8's confirmation must report, pre-registered:
  - the mean over all seeds, failures included;
  - the failure rate of each method;
  - the comparison on the tails.
  It also needs more seeds than three.

## 2026-11-11 — X8 development outcome (not confirmatory): regime-aware ProtoHedge has lighter tails than the original ProtoHedge on all three seeds; it ties on the paper's metric when ProtoHedge trains well

Stochastic volatility, ProtoHedge's published configuration and original code, model seeds 0–2, development test worlds 41–45 (25,000 paths). Higher CVaR of the gains = less risk. Full table: `results/x8/SUMMARY_dev.md`.

| Regime-aware (stakes) vs | Metric | Change | 95%, seeds and paths | Seeds better |
|---|---|---|---|---|
| ProtoHedge | CVaR50 (≈ the paper's utility) | +2.33% | [−0.88%, +7.07%] | 2/3 |
| ProtoHedge | CVaR5 | +5.28% | [+1.69%, +10.24%] | 3/3 |
| ProtoHedge | CVaR1 | +8.36% | [+4.43%, +13.09%] | 3/3 |
| ProtoHedge with the belief as a feature | CVaR5 | +0.56% | [−6.83%, +9.67%] | 1/3 |
| ProtoHedge with the belief as a feature | CVaR1 | +5.69% | [−10.88%, +24.35%] | 1/3 |
| Regime-aware with averaging | CVaR1 | +9.49% | [−1.73%, +24.41%] | 2/3 |
| Deep Hedging | CVaR5 | −7.69% | [−13.14%, −3.57%] | 0/3 |

- **Per seed.** On seeds 0 and 2, where ProtoHedge trains well:
  - CVaR50: the regime agent ties ProtoHedge on seed 0 (−0.08938 vs −0.08939) and is 0.9% behind on seed 2.
  - Tails: CVaR5 is better by 1.8% and 2.6%, and CVaR1 by 5.0% and 5.6%.
  - On seed 1, where ProtoHedge fails (16% behind Deep Hedging), the regime agent also trains poorly (7% behind) but less so.
  - The intervals that include seeds come from three seeds and are rough.
- **The belief does much of the work.** ProtoHedge with the belief as a fourth feature gets most of the CVaR5 gain. The regime agent's edge over it is in CVaR1, on the mean only: 1 of 3 seeds.
- **Stakes vs averaging.** Stakes has lighter tails (CVaR1 +9.5%), and averaging has a slightly better CVaR50 (+1.0%), as the stakes rule predicts. Averaging also overfits more: on seed 0 it is 3.9% better than stakes in-sample but 1.1% worse on test.
- **Nothing in the method was changed after these runs.** The confirmation below runs this configuration as it is: K/2 = 250 prototypes per regime, stakes = the HMM's per-regime return variances, the original trainer.
- The new-seed code path (each seed's Deep Hedging writes all prototype files; dependent jobs wait for it) was smoke-tested on seed 99 with 2 epochs, and the outputs were deleted.

## 2026-11-11 — X8 confirmation pre-registration: regime-aware ProtoHedge vs the original ProtoHedge on fresh seeds and fresh test worlds (before any confirmation run)

- **Setting.** As in X7 and X8 development: stochastic volatility, ProtoHedge's `SimpleWorld_Spot_ATM` (20 steps, 10,000 training paths, default seed), its trainer and the configuration of its SV notebook (CVaR50 objective, 800 epochs, batch 32, Adam lr 1e-3, clipvalue 1, global_clipnorm 1). The authors' prototype extraction, K = 500.
- **Model seeds 3–12**, new. Each seed trains its own Deep Hedging, from which the prototypes of ProtoHedge, of ProtoHedge given the belief, and of the regime libraries are extracted.
- **Test worlds 61–70** (5,000 paths each, 50,000 in all), never used before.
- **Agents.**
  - `regime_stakes`: ours, as in development.
  - `ph`: the original ProtoHedge.
  - `ph_belief`: ProtoHedge given the HMM belief as a fourth feature.
  - `regime_avg`: ours with averaging in place of the stakes rule.
  - `dh`: Deep Hedging, the unconstrained reference.
- **Statistic.** The relative change in CVaR_α of the per-path test gains, averaged over seeds (+ = less risk). Intervals: the 95% bootstrap resampling model seeds and then test paths within each seed (2,000 replicates, seed 20261110). A path-only interval, with the trained models fixed, is reported alongside.
- **Hypotheses** (each is met if the lower bound of the seeds-and-paths interval clears the threshold):
  - **X8-1 (primary).** Regime-aware vs ProtoHedge, CVaR5: lower bound > 0.
  - **X8-2.** Same pair, CVaR1: lower bound > 0.
  - **X8-3 (non-inferiority on the paper's metric).** Same pair, CVaR50: lower bound > −1%.
  - **X8-4 (more than the belief input).** Regime-aware vs ProtoHedge given the belief, CVaR5: lower bound > 0.
  - **X8-5 (the stakes rule).** Stakes vs averaging, CVaR1: lower bound > 0.
- **Reported without prediction.**
  - Failure rate of each agent: test utility more than 3% behind the same seed's Deep Hedging.
  - Mean utility.
  - Every pair against Deep Hedging.
  - ProtoHedge given the belief vs ProtoHedge.
  - Per-seed results, in-sample results, and the number of seeds on which each agent is better.
- **Expectations, from development.**
  - X8-1 and X8-2 met.
  - X8-3 uncertain: on the seeds where ProtoHedge trains well, development was −0.0% and −0.9%.
  - X8-4 probably not met.
  - X8-5 uncertain.
- **Not tested.** Black–Scholes, where there is no regime to infer (X6-3 found non-inferiority there with our port).
- **Compute.** 50 jobs on 6 workers (`configs/lanes/x8_confirm.txt`), about 118 CPU-hours: Deep Hedging for each seed first, then the primary pair, then ProtoHedge given the belief, then averaging.

## 2026-11-12 — X8 confirmation outcome: X8-1 and X8-2 met (lighter tails than the original ProtoHedge); X8-3 narrowly not met; X8-4 and X8-5 not met, so the gain comes from the belief input, not from the regime libraries or the stakes rule

- **Run.** All 50 pre-registered jobs finished (model seeds 3–12, test worlds 61–70, 50,000 paths). Nothing was changed after the pre-registration. Graded with `scripts/x8_regime_ph_orig.py --grade --phase confirm`; full tables in `results/x8/SUMMARY_confirm.md`.
- **Hypotheses** (seeds-and-paths 95% interval; path-only interval in brackets after it):

  | | Comparison | Metric | Change | 95%, seeds and paths | 95%, paths | Seeds better | Verdict |
  |---|---|---|---|---|---|---|---|
  | X8-1 (primary) | regime-aware vs ProtoHedge | CVaR5 | +4.17% | [+1.23%, +7.04%] | [+3.71%, +4.61%] | 9/10 | **met** |
  | X8-2 | regime-aware vs ProtoHedge | CVaR1 | +9.53% | [+1.48%, +17.18%] | [+8.52%, +10.59%] | 9/10 | **met** |
  | X8-3 | regime-aware vs ProtoHedge | CVaR50 (paper's metric) | +0.05% | [−1.15%, +1.90%] | [−0.09%, +0.19%] | 2/10 | **not met** (lower bound −1.15% against −1%) |
  | X8-4 | regime-aware vs ProtoHedge given the belief | CVaR5 | −0.23% | [−3.46%, +2.36%] | [−0.50%, +0.03%] | 5/10 | **not met** |
  | X8-5 | stakes vs averaging | CVaR1 | −0.72% | [−10.08%, +8.89%] | [−1.44%, −0.00%] | 3/10 | **not met** |

- **Matches the expectations** written before the run: X8-1 and X8-2 met, X8-4 not met. X8-3 and X8-5 were marked uncertain and are not met.
- **X8-3.** The point estimate is a tie (+0.05%, and the path-only interval contains 0). The seeds-and-paths interval is wide because one seed of each agent trained badly: ProtoHedge seed 12 is 8.2% behind its Deep Hedging, ours seed 5 is 3.1% behind. The lower bound misses the −1% margin by 0.15 points, so non-inferiority on the paper's metric is not shown.
- **What carries the gain.** ProtoHedge given the belief as a fourth feature gains as much as ours (CVaR5 +4.39% [+2.36%, +6.78%], 10/10 seeds; CVaR1 +9.93% [+2.73%, +17.61%]), and ours vs it is a tie. Averaging gains as much as the stakes rule. In this hedging world the improvement over ProtoHedge comes from giving the prototype hedger the causal regime belief. The two per-regime libraries and the stakes rule add nothing measurable on top. This differs from R12 Rossmann, where stakes beats averaging by 8.9%.
- **Against Deep Hedging** (reported without prediction). Deep Hedging still has the lightest tails. Ours is −6.74% in CVaR5 and −13.54% in CVaR1 against it; ProtoHedge is −11.38% and −25.50%. Ours closes 41% of ProtoHedge's CVaR5 gap to Deep Hedging and 47% of its CVaR1 gap. On CVaR50 every prototype agent is within 1% of Deep Hedging on average.
- **Failure rate** (test utility more than 3% behind the same seed's Deep Hedging): 1/10 for each prototype agent (ProtoHedge seed 12, ProtoHedge given the belief seed 9, averaging seed 10, ours seed 5); Deep Hedging 0/10. With X7's SV seeds, ProtoHedge failed 2 of 13 runs.
- **Correction to X7** (the X7 pre-registration, line "the authors did not seed initialisation", and the X7 outcome). The authors do set seeds: their gym calls `tf.random.set_seed(423423423)` at construction, which overrides the seed our runner set just before. Keras 2.13's unseeded initialisers draw their seeds from Python's `random` module, which neither their notebooks nor our runner seed. Two processes with identical numpy and TensorFlow seeds therefore start from different weights; with `random.seed(0)` added they start from the same weights. So our "model seed" labels in X7 and X8 are labels for independent random restarts, not reproducible seeds, and the authors' published runs are not reproducible from their seeds either. ProtoHedge seed 1 failing in both X7 worlds was a coincidence of two independent restarts. The X7 and X8 statistics are unaffected: each seed is still an independent training run, which is what the seeds-and-paths interval assumes.
- **Consequence.** The hedging result that can be claimed is: regime information cuts the original ProtoHedge's tail risk (CVaR5 −4%, CVaR1 −10%) with no measurable cost on the paper's metric at the point estimate, and closes 40–47% of its tail gap to Deep Hedging, whether it enters as a feature or through per-regime libraries. The per-regime libraries and the stakes rule are not supported in this world. Next, as the user asked on 2026-11-11: a reproducible rerun of the paper's configuration with the paper's seeds and Python's `random` seeded in our runner (their code unchanged), then our method on those same seeds, pre-registered first.

## 2026-11-13 — X9 development plan (not confirmatory): case hedgers that store target holdings, to improve on the original ProtoHedge

- **Why.** X8 confirmed lighter tails than ProtoHedge, but only through the belief input, and did not show non-inferiority on the paper's metric. The user asked (2026-11-13) for a plan to iterate on that improves on ProtoHedge. ProtoHedge keeps its code and the paper's training settings.
- **Diagnostic** (inference only; seed 0; development test worlds 41 and 42; `scripts/x9_diagnostic.py`, whose numpy replay of the gym matches Deep Hedging's gains to 1e-7):
  - ProtoHedge stores a trade with each case, and the gym adds the trade to the holding. To hold a target it must output target minus current holding, a linear function of the holding that a weighted average of constants only approximates.
  - On ProtoHedge's worst 5% of paths its spot holding is 0.23–0.32 away from Deep Hedging's, against 0.09–0.10 on average. These paths are not concentrated in high realised volatility (18–28% fall in the top quintile).
  - Untrained case libraries on ProtoHedge's 500 case states, with a fixed Gaussian kernel (τ = 0.2), world 41:

    | Policy | CVaR50 | CVaR5 | CVaR1 |
    |---|---|---|---|
    | Deep Hedging | −0.0899 | −0.1622 | −0.2048 |
    | ProtoHedge, trained | −0.0899 | −0.1771 | −0.2489 |
    | Cases store Deep Hedging's trade, untrained | −0.0965 | −0.1768 | −0.2323 |
    | Cases store Deep Hedging's holding after the trade, untrained | −0.0910 | −0.1636 | −0.2067 |

    World 42 shows the same pattern (holdings: −0.0897/−0.1590/−0.1936; Deep Hedging −0.0887/−0.1579/−0.1953).
  - ProtoHedge's training loss is lowest at epoch 161 on seeds 0 and 2 and worse afterwards; the trainer keeps the best epoch. By epoch 100 it is within 0.3–0.5% of that best.
- **Model** (ours; `src/protorl/finance/tf_case_hedge.py`). `CaseHedgeAgent` on the original `ClusteredProtoLayer`:
  - **Target form:** a case stores the holding to reach, so the trade is the weighted case holding minus the current holding.
  - **Optional teacher initialisation:** case values start at the seed's Deep Hedging holding at each case state. ProtoHedge already takes its case states from that Deep Hedging.
  - **Optional residual metric:** the projection is x/√τ plus the original MLP, with its last layer starting at zero, so training starts from the diagnostic's kernel.
  - Optional belief library (X8's).
  - Case states, extraction, gym, trainer, objective, world, epochs, batch and optimiser are ProtoHedge's SV settings. Every X9 run seeds Python's `random`, numpy and TensorFlow before the gym is built, so X9 runs are reproducible.
- **Iteration protocol** (`scripts/x9_case_hedge.py`):
  - Development uses only model seeds 0–2 and test worlds 41–45. These are X8 development's paths, so X8's 800-epoch ProtoHedge, Deep Hedging and belief runs are references on identical paths.
  - **Round 1** (pilot, 100 epochs, an eighth of the paper's budget; seeds 0–2):
    - ProtoHedge at 100 epochs, as the same-budget reference;
    - `target`, `target_res`, `target_teacher`, `target_teacher_res`;
    - `trade_teacher_res`: the ablation that separates the form from the teacher;
    - `target_belief`, `target_teacher_res_belief`;
    - `target_teacher_res` untrained (0 epochs).
  - **Later rounds** may change any part of our model: form, initialisation, metric, τ, belief or regime libraries and rule, at most 500 cases, and our optimiser schedule (reported with ProtoHedge given the same schedule).
  - At most 4 rounds. Every variant tried is listed in the X9 outcome and in the paper.
  - **Selection:** the variant with the best mean CVaR5 relative to ProtoHedge over development seeds at 800 epochs, among those whose mean CVaR50 is at most 0.2% below ProtoHedge's. On ties, the simplest.
- **Then.** A separate confirmation pre-registration with the chosen variant frozen: fresh test worlds 71–80; the model seeds, and whether X8's trained ProtoHedge and Deep Hedging are reused, decided there; hypotheses on CVaR50 (the paper's metric), CVaR5 and CVaR1 against ProtoHedge, and reported against Deep Hedging.
- **Smoke tests** (2 epochs, 1,000 test paths, separate caches, then deleted). Every variant and the untrained run complete end to end. The variants learn in the expected order after 2 epochs, test CVaR50: ProtoHedge −0.294, target −0.142, `target_teacher_res` −0.089, `trade_teacher_res` −0.091 (CVaR1 −0.215 against −0.194 for the target form). The HMM fit, identical in every job, is cached in `results/x9/hmm_SV.pkl`.
- **Compute.** 3 workers at nice 10 (`configs/lanes/x9_pilot.txt`), beside R12's 3 workers and the user's own jobs.

## 2026-11-14 — X9 round 1 outcome and round 2 plan (development, not confirmatory)

- **Round 1** (100 epochs, model seeds 0–2, test worlds 41–45; `results/x9/SUMMARY_pilot.md`). Each value is the mean over seeds of that seed's CVaR on 25,000 test paths. The 800-epoch rows are X8 development's runs on the same paths.

  | Agent | Epochs | CVaR50 | CVaR5 | CVaR1 |
  |---|---|---|---|---|
  | Deep Hedging (X8) | 800 | −0.08955 | −0.1615 | −0.2037 |
  | ProtoHedge (X8) | 800 | −0.09412 | −0.1836 | −0.2496 |
  | ProtoHedge | 100 | −0.09424 | −0.1776 | −0.2267 |
  | `target` | 100 | −0.09047 | −0.1640 | −0.2082 |
  | `target_teacher` | 100 | −0.09110 | −0.1677 | −0.2150 |
  | `target_teacher_res` | 100 | −0.09153 | −0.1690 | −0.2149 |
  | `target_teacher_res`, untrained | 0 | −0.09060 | −0.1623 | −0.2035 |
  | `target_teacher_res_belief` | 100 | −0.09193 | −0.1708 | −0.2214 |
  | `target_belief` | 100 | −0.09206 | −0.1717 | −0.2194 |
  | `trade_teacher_res` | 100 | −0.09228 | −0.1790 | −0.2397 |
  | `target_res` | 100 | −0.09564 | −0.1825 | −0.2352 |

- **The target form gives the tail gain.**
  - `target` differs from ProtoHedge only in what a case stores. Its layer, initialisation, cases, trainer and settings are ProtoHedge's.
  - After 100 epochs, `target` has lighter tails than ProtoHedge after 800, on all 3 seeds: CVaR5 +10.7% [+9.6, +11.6], CVaR1 +16.6% [+14.7, +18.7] (intervals over paths). Against ProtoHedge at 100 epochs the gains are +7.7% and +8.2%, also 3/3 seeds.
  - `target` is still 1.6% behind Deep Hedging on CVaR5 (0/3 seeds).
  - The same model storing trades instead (`trade_teacher_res`, CVaR5 −0.1790) keeps ProtoHedge-like tails. Storing holdings (`target_teacher_res`) gives −0.1690. So the form, not the teacher, does the work.
- **CVaR50 is not yet at ProtoHedge's level on ProtoHedge's good seeds.**
  - Pooled over seeds, `target` is +3.9% above ProtoHedge on CVaR50. That comes from ProtoHedge's seed 1, which stalls at −0.1035.
  - On seeds 0 and 2, `target` is 0.8% and 1.0% below ProtoHedge (−0.0901 and −0.0904, against −0.0894 and −0.0895).
  - `target`'s training and validation losses are still falling together at epoch 100: validation 0.2134–0.2136 at its best, against 0.2114–0.2241 for ProtoHedge and 0.2129–0.2131 for Deep Hedging, each at its best over 800 epochs.
- **Teacher initialisation overfits under ProtoHedge's trainer.**
  - Training loss falls to 0.208–0.210 by epoch 100.
  - For `target_teacher` and `target_teacher_res`, validation loss is lowest early, at epochs 5–19 (one run at 96), at 0.2127–0.2132. That is level with Deep Hedging's best. On the five early runs it then rises, to 0.2148–0.2254 at epoch 100.
  - The trainer keeps the epoch with the lowest training loss, so the trained teacher variants end worse than the untrained one.
  - The untrained `target_teacher_res` (Deep Hedging's holdings at the cases under a fixed Gaussian kernel) is within 0.5% of Deep Hedging on CVaR5 and 1.2% on CVaR50.
  - Random-initialised variants show no gap between training and validation loss at epoch 100.
- **Dropped:**
  - the residual metric without the teacher: it stalls on seed 1, at −0.1063;
  - the belief input: seed 1 at −0.0961. X8 also found no gain from the belief for Deep Hedging.
- **Diagnostics** (inference only; seeds 0 and 2, test world 41):
  - Trading costs are 0.0005–0.0014 per path, against a CVaR50 of about 0.09. The CVaR50 differences remain with costs added back (seed 0, frictionless CVaR50: Deep Hedging −0.0893, ProtoHedge −0.0891, `target` −0.0897). So the gap is hedging error, not costs.
  - Response of the post-trade holding to the current holding (median finite difference, seed 0):

    | Policy | Spot | Option |
    |---|---|---|
    | Deep Hedging | +0.005 | +0.77 |
    | ProtoHedge | +0.01 | +0.99 |
    | `target` | −0.05 | −1.78 |
    | untrained `target_teacher_res` | +0.33 | +0.45 |

    The untrained kernel is sticky in the spot holding, which explains its CVaR50. Trained `target` follows the market state in the spot, but overshoots in the option, where Deep Hedging keeps most of its position.
- **Round 2** (before any round-2 run; `configs/lanes/x9_round2.txt`, in this order):
  1. `target` at 800 epochs (`--phase dev`), seeds 0–2. This is the selection candidate.
  2. Pilots at 100 epochs, seeds 0–2:
     - `aim`: the target form with a learned trading rate per instrument. The trade is ρ ⊙ (weighted case holding − holding), with ρ ∈ (0, 1) through a sigmoid, starting at 0.9. A case then stores the holding to aim for: partial adjustment towards an aim portfolio (Gârleanu and Pedersen 2013). With ρ = 1 this is the target form; a small option rate keeps most of the option position, as Deep Hedging does.
     - `aim_mkt`: `aim` with cases matched on the market state only, their holding coordinates dropped.
     - `target_mkt`: the target form, with cases matched on the market state.
     - `target_regime`: the target form on X8's two regime libraries (250 cases each), combined through the belief by stakes. This is the paper's framework with holdings stored.
  3. `target_teacher` at 800 epochs, seeds 0–2.
  4. ProtoHedge at 800 epochs with X9's seeding, seeds 0–2.
- **Two selections per run.** From round 2 on, every run also records the weights of the epoch with the lowest validation loss and evaluates them as `<variant>+val`, beside the trainer's own choice (lowest training loss).
  - The validation world is the one the trainer already evaluates every epoch, 1,000 paths.
  - The record adds attributes to the trainer's progress object and changes nothing the trainer does.
  - ProtoHedge gets the same record (step 4).
- **Selection rule**, unchanged, with the references stated now:
  - A variant with the trainer's selection is compared with X8's ProtoHedge at 800 epochs, as in round 1.
  - A `+val` variant is compared with ProtoHedge selected by validation (`ph+val@800`).
  - X9's seeded ProtoHedge at 800 epochs is reported beside both.
  - CVaR50 is also reported per seed against ProtoHedge's seeds that did not stall, because the pooled CVaR50 condition is loose while ProtoHedge stalls on a development seed.
- **Promotion to round 3.** A round-2 pilot gets 800-epoch runs if, at 100 epochs, its mean CVaR50 is above `target`'s (−0.09047) and its mean CVaR5 is no more than 0.5% below `target`'s (−0.1640).
- **Smoke tests** (2 epochs, 1,000 test paths, then deleted):
  - `aim`, `aim_mkt`, `target_mkt`, `target_regime` and ProtoHedge in the development phase run end to end and write both records.
  - ProtoHedge's 2-epoch result equals round 1's (CVaR50 −0.2937), so the recorder leaves training unchanged.
  - The trading rates train: they start at 0.9 and are 0.85–0.89 after 2 epochs.
  - The market-state variants match on 3 features instead of 5.
- **Compute.** 5 workers at nice 10, beside R12's 3 workers (R12 at 124 of 165 jobs) and the user's own jobs.

## 2026-11-14 — X9 round 2 outcome and round 3 plan (development, not confirmatory)

- **`target` at 800 epochs** (development seeds 0–2, test worlds 41–45; `results/x9/SUMMARY_dev.md`). Each value is the mean over seeds of that seed's CVaR on 25,000 test paths.

  | Agent | CVaR50 | CVaR5 | CVaR1 | Per seed CVaR50 |
  |---|---|---|---|---|
  | Deep Hedging (X8), 800 | −0.08955 | −0.1615 | −0.2037 | −0.08965, −0.08950, −0.08950 |
  | ProtoHedge (X8), 800 | −0.09412 | −0.1836 | −0.2496 | −0.08939, −0.10351 (stalls), −0.08947 |
  | `target`, 100 | −0.09047 | −0.1640 | −0.2082 | −0.09010, −0.09091, −0.09039 |
  | `target`, 800 | −0.09023 | −0.1699 | −0.2204 | −0.08986, −0.09019, −0.09064 |
  | `target+val`, 800 | −0.09032 | −0.1685 | −0.2153 | −0.09006, −0.09018, −0.09070 |

  - Against ProtoHedge at 800 epochs, `target` at 800 has CVaR5 +7.5% [+6.4, +8.4] (2/3 seeds) and CVaR1 +11.7% [+9.8, +14.0] (3/3 seeds). Pooled CVaR50 is +4.1%, from ProtoHedge's stalled seed 1.
  - On ProtoHedge's seeds that did not stall, `target`'s CVaR50 is 0.5% (seed 0) and 1.3% (seed 2) below ProtoHedge's. On seed 2 its CVaR5 is 0.5% below ProtoHedge's too (−0.1719 against −0.1710).
  - From 100 to 800 epochs, `target` gains 0.3% on CVaR50 and loses 3.6% on CVaR5 and 5.9% on CVaR1.
  - The validation selection changes little: validation is lowest at epochs 544–752.
  - The first 100 epochs of each 800-epoch run repeat its 100-epoch pilot exactly (identical training and validation losses), so X9's seeding makes training deterministic.
  - Under the selection rule, `target` at 800 qualifies (pooled CVaR50 above ProtoHedge's), with CVaR5 +7.5%.
- **Pilots** (100 epochs, seeds 0–2; `results/x9/SUMMARY_pilot.md`):

  | Variant | CVaR50 | CVaR5 | CVaR1 | Promoted |
  |---|---|---|---|---|
  | `target` (round 1) | −0.09047 | −0.1640 | −0.2082 | (the reference) |
  | `aim` | −0.09037 | −0.1643 | −0.2076 | yes |
  | `aim_mkt` | −0.09068 | −0.1620 | −0.2044 | no: CVaR50 |
  | `target_mkt` | −0.09072 | −0.1619 | −0.2032 | no: CVaR50 |
  | `target_regime` | −0.09504 | −0.1834 | −0.2424 | no: seed 1 stalls (−0.1020), seed 2 at −0.0931 |

  - Under the promotion rule stated before round 2 (CVaR50 above −0.09047, CVaR5 at least −0.16482), `aim` goes to 800 epochs.
  - Matching cases on the market state gives the lightest tails so far: `target_mkt` is within 0.3% of Deep Hedging on CVaR5 and CVaR1, at 100 epochs. Its CVaR50 is lower.
  - The learned trading rates start at 0.9. At epoch 95–99:
    - `aim`: spot 0.87–0.92, option 0.74–0.81;
    - `aim_mkt`: spot 0.89, option 0.61–0.70.
    The option rate is still falling, towards Deep Hedging's sticky option holding (median response of its post-trade option holding to the current one: 0.77, i.e. a rate near 0.23).
  - The `+val` records are within 0.1% of the trainer's on CVaR50; validation is lowest at epochs 77–97.
- **Diagnosis: the 500-case target form overfits at 800 epochs.** Losses at the trainer's selected epoch (from the training caches):

  | Model | Epoch | Training loss | Validation loss | Validation − training |
  |---|---|---|---|---|
  | Deep Hedging | 779–783 | 0.2141–0.2143 | 0.2130–0.2135 | −0.0007 to −0.0012 |
  | ProtoHedge, seeds 0 and 2 | 161 | 0.2128, 0.2133 | 0.2114, 0.2122 | −0.0014, −0.0011 |
  | `target`, 100 epochs | 90–95 | 0.2145–0.2154 | 0.2135–0.2137 | −0.0010 to −0.0017 |
  | `target`, 800 epochs | 695–791 | 0.2126–0.2133 | 0.2132–0.2147 | +0.0001 to +0.0013 |
  | `target_mkt`, 100 epochs | 94–99 | 0.2130–0.2135 | 0.2129–0.2139 | −0.0001 to +0.0006 |
  | `aim_mkt`, 100 epochs | 95–99 | 0.2128–0.2134 | 0.2132–0.2140 | +0.0004 to +0.0008 |

  - On these worlds, models that do not overfit have validation loss 0.0007–0.0017 below training loss.
  - `target` at 800 epochs fits the training paths better than Deep Hedging (training loss 0.2126–0.2133 against 0.2141–0.2143), but its validation loss is above its training loss. The excess, about 0.001–0.0025, is 0.5–1.2% of the loss: the size of its per-seed CVaR50 shortfall against ProtoHedge.
  - The market-state variants overfit by 100 epochs already.
  - ProtoHedge reaches a similar training loss without the excess.
- **Round 3** (before any round-3 run; 800 epochs, development seeds 0–2; `configs/lanes/x9_round3.txt`, interleaved by seed):
  1. `aim`, promoted by round 2's rule. Its records carry the learned rates.
  2. `target_k100`: the target form with 100 cases instead of 500, against the overfitting.
     - The cases come from the authors' extraction (k-means medoids of the states the seed's Deep Hedging visits on the training world) with K = 100, ProtoHedge's library size in its Black–Scholes world.
     - The library is written once per seed to `results/x9/prototypes/SV_s<seed>_K100.pkl`.
     - Everything else is `target`'s.
  - Both selections are recorded, as in round 2.
  - Round 2's `target_teacher` and ProtoHedge at 800 epochs keep running.
- **Round 4**, the last, is chosen from the 800-epoch development results of rounds 2 and 3 and stated here before it runs. The selection rule is unchanged.
- **Smoke tests** (2 epochs, 200 test paths per world, then deleted): `target_k100` and `aim` run end to end in the development phase and write both records. The 100-case library has 100 cases and the same scaler as the 500-case library (the same Deep Hedging states). After 2 epochs `target_k100` is at test CVaR50 −0.141, as `target` was in round 1's smoke test (−0.142). `aim`'s records carry its rates (spot 0.854, option 0.867 after 2 epochs).
- **Compute.** Round 3 starts on the 2 workers freed by round 2's extra lane. A second runner on the same list adds 2 more workers when round 2's `target_teacher` runs end; the records check and per-run lock keep any run from being trained twice. X9 stays at 7 workers or fewer, at nice 15, beside R12 (125 of 165 jobs done, 3 workers) and the user's own jobs.

## 2026-11-14 — X9 round 3, extended (development, not confirmatory; before any of its runs)

- **Round 2's last runs: `target_teacher` at 800 epochs** (seeds 0–2, test worlds 41–45; `results/x9/SUMMARY_dev.md`):

  | Agent | CVaR50 | CVaR5 | CVaR1 | Per seed CVaR50 | Validation epoch |
  |---|---|---|---|---|---|
  | Deep Hedging (X8), 800 | −0.08955 | −0.1615 | −0.2037 | −0.08965, −0.08950, −0.08950 | |
  | ProtoHedge (X8), 800 | −0.09412 | −0.1836 | −0.2496 | −0.08939, −0.10351 (stalls), −0.08947 | |
  | `target_teacher`, 800 | −0.09419 | −0.1817 | −0.2380 | −0.09475, −0.09466, −0.09316 | |
  | `target_teacher+val`, 800 | −0.08987 | −0.1624 | −0.2052 | −0.08940, −0.09093, −0.08928 | 18, 95, 9 |

  - With the trainer's selection the teacher-initialised form overfits. By the trainer's epoch (524–732) its training loss is 0.2067–0.2083, against Deep Hedging's 0.2141–0.2143. Its validation loss is 0.2180–0.2193 by then; it was lowest (0.2127 on every seed) at epochs 9–95.
  - `target_teacher+val` against ProtoHedge at 800 epochs: CVaR50 +4.5% [+4.2, +4.9] (2/3 seeds), CVaR5 +11.5% (3/3), CVaR1 +17.8% (3/3).
  - Against Deep Hedging: −0.36%, −0.59% and −0.76% on the three metrics, with 2 of 3 seeds better on each.
  - On seeds 0 and 2 it is at or above both baselines on every metric. On seed 1, where validation is lowest at epoch 95, its CVaR50 is 1.6% below Deep Hedging's.
  - Under the selection rule it now leads: CVaR5 +11.5% against `target`'s +7.5%.
- **Round 3's first result: `target_k100`, seed 0, 800 epochs.**
  - `target_k100`: CVaR50 −0.08997, CVaR5 −0.1637, CVaR1 −0.2082.
  - The 500-case `target` on the same seed: −0.08986, −0.1679, −0.2186.
  - ProtoHedge on the same seed: −0.08939, −0.1745, −0.2386.
  - At the trainer's epoch, its validation loss is 0.0003 below its training loss (the 500-case form's is above it). It trains 3.5 times faster (3.6 h).
- **Diagnostic 2** (inference only; `scripts/x9_diagnostic_mixed.py`; seed 0, worlds 41 and 42; untrained distilled cases on the 500 case states, Gaussian kernel τ = 0.2).
  - The gym credits each step's option trade with a fresh call that matures 4 steps later, so the option "holding" (the sum of past option trades) is not a position in one contract.
  - Each instrument is stored either as Deep Hedging's trade or as its holding after the trade:

    | Spot, option stored as | World 41 CVaR50 / CVaR5 / CVaR1 | World 42 CVaR50 / CVaR5 / CVaR1 |
    |---|---|---|
    | Deep Hedging | −0.08990 / −0.1622 / −0.2048 | −0.08871 / −0.1579 / −0.1953 |
    | trade, trade (ProtoHedge's form) | −0.09652 / −0.1768 / −0.2323 | −0.09502 / −0.1699 / −0.2143 |
    | holding, holding (X9's target form) | −0.09102 / −0.1636 / −0.2067 | −0.08974 / −0.1590 / −0.1936 |
    | holding, trade | −0.09106 / −0.1639 / −0.2081 | −0.08972 / −0.1591 / −0.1941 |
    | trade, holding | −0.09657 / −0.1767 / −0.2317 | −0.09506 / −0.1697 / −0.2144 |

  - The spot's form is the whole difference; the option's makes at most 0.05% on CVaR50.
  - Deep Hedging barely trades the option, which costs about 12 times the spot per unit: the median trade is 0.001–0.002 per step, and the median number of live options at the last step is 0.01.
  - The "spot held, option traded" form is therefore not trained.
- **Round 3, extended** (seeds 0–2, test worlds 41–45, both selections recorded, development phase):
  1. `target_teacher` fine-tuned for 10, 20 and 40 epochs instead of 800.
     - On 1,000 validation paths, the validation selection picks epochs anywhere from 9 to 95. A fixed short budget does not depend on that choice.
     - Training is deterministic, so these runs repeat the first epochs of the 800-epoch runs.
  2. `target_teacher_k100`: the teacher initialisation on round 3's 100-case library, at 800 epochs, against the overfitting.
     - Its teacher values are Deep Hedging's holdings at the 100 case states, written once per seed to `results/x9/prototypes/SV_s<seed>_K100_teacher.pkl`.
- **Selection rule, amended before any of these runs:** our variants may train for fewer epochs than ProtoHedge's 800, never more. The rule is otherwise unchanged:
  - the best mean CVaR5 relative to ProtoHedge at 800 epochs over development seeds;
  - among variants whose mean CVaR50 is at most 0.2% below ProtoHedge's;
  - ties go to the simplest.
- **Round 4**, the last, is chosen from rounds 2 and 3 (with this extension) and stated here before it runs.
- **Smoke test** (2 epochs, 200 test paths, then deleted): `target_teacher_k100` runs end to end and writes both records. Its 100 cases are those of round 3's library (the extraction is deterministic). After 2 epochs it is at test CVaR50 −0.0896 on 1,000 test paths.
- **Compute.**
  - The 9 short runs (`configs/lanes/x9_round3_ext_a.txt`, about 2.5 h) run on the worker freed by round 2's ProtoHedge seed 0, which ended at 22:12. X9 stays at 7 workers.
    - That run (X9's seeding, 800 epochs) is at CVaR50 −0.09024, CVaR5 −0.1806, CVaR1 −0.2527, with both selections at epoch 467.
    - X8's ProtoHedge on the same seed, with another initialisation, was at −0.08939, −0.1745, −0.2386.
  - `target_teacher_k100` (`configs/lanes/x9_round3_ext_b.txt`) starts when X9 is back to 6 workers or fewer.
  - All at nice 15, beside R12 (3 workers) and the user's own jobs.

## 2026-11-15 — X9 round 3, extended: short fine-tuning outcome (development, not confirmatory), and round 4 plan (before any round-4 run)

- **`target_teacher` fine-tuned for 10, 20 and 40 epochs** (seeds 0–2, test worlds 41–45; `results/x9/SUMMARY_dev.md`).
  - Training is deterministic: each short run repeats the first 10, 20 or 40 epochs of its 800-epoch run exactly (identical training and validation curves on all 9 runs).
  - Mean over seeds of each seed's CVaR on 25,000 test paths. "Epoch kept" is the trainer's choice (lowest training loss), or the lowest validation loss for `+val`:

    | Agent | Epochs | CVaR50 | CVaR5 | CVaR1 | Per seed CVaR50 | Epoch kept |
    |---|---|---|---|---|---|---|
    | Deep Hedging (X8) | 800 | −0.08955 | −0.1615 | −0.2037 | −0.08965, −0.08950, −0.08950 | |
    | ProtoHedge (X8) | 800 | −0.09412 | −0.1836 | −0.2496 | −0.08939, −0.10351, −0.08947 | |
    | `target_teacher` | 10 | −0.08936 | −0.1613 | −0.2035 | −0.08941, −0.08938, −0.08928 | 9, 9, 9 |
    | `target_teacher+val` | 10 | −0.08938 | −0.1609 | −0.2028 | −0.08941, −0.08944, −0.08928 | 9, 4, 9 |
    | `target_teacher` | 20 | −0.08935 | −0.1612 | −0.2038 | −0.08940, −0.08941, −0.08925 | 18, 18, 19 |
    | `target_teacher+val` | 20 | −0.08937 | −0.1608 | −0.2027 | −0.08940, −0.08944, −0.08928 | 18, 4, 9 |
    | `target_teacher` | 40 | −0.08978 | −0.1627 | −0.2072 | −0.08995, −0.08974, −0.08965 | 39, 37, 39 |
    | `target_teacher+val` | 40 | −0.08943 | −0.1614 | −0.2040 | −0.08940, −0.08961, −0.08928 | 18, 31, 9 |
    | `target_teacher+val` | 800 | −0.08987 | −0.1624 | −0.2052 | −0.08940, −0.09093, −0.08928 | 18, 95, 9 |

  - `target_teacher+val` at 20 epochs, against ProtoHedge (X8) at 800 (95% intervals over test paths):
    - CVaR50 +5.05% [+4.70, +5.37], 2/3 seeds;
    - CVaR5 +12.37% [+11.40, +13.24], 3/3;
    - CVaR1 +18.80% [+16.88, +20.86], 3/3.
  - The same against Deep Hedging (X8) at 800: CVaR50 +0.20% [+0.10, +0.28], CVaR5 +0.37% [+0.18, +0.55], CVaR1 +0.47% [+0.09, +0.86], each 3/3 seeds.
  - `target_teacher` at 10 epochs, with the trainer's own selection:
    - against ProtoHedge: +5.06%, +12.15%, +18.49%;
    - against Deep Hedging: CVaR50 +0.21% [+0.12, +0.30] (3/3), CVaR5 +0.12% [−0.06, +0.31] (2/3), CVaR1 +0.10% [−0.29, +0.50] (2/3).
- **Reading.**
  - Started from Deep Hedging's holdings and fine-tuned for 10–20 epochs with ProtoHedge's trainer, the 500-case hedger matches its teacher, Deep Hedging, and has lighter tails than ProtoHedge on every seed.
  - On ProtoHedge's two good seeds, CVaR50 is level with ProtoHedge: −0.08940 against −0.08939 on seed 0, −0.08928 against −0.08947 on seed 2. The pooled CVaR50 gain comes from ProtoHedge's stalled seed 1.
  - The window is narrow. The trainer's selection is fine up to 20 epochs. At 40 it keeps epochs 37–39, past the overfitting onset: all three seeds are then below Deep Hedging on every metric (CVaR50 −0.26%, CVaR5 −0.77%, CVaR1 −1.75%).
  - Within 20 epochs, the validation selection keeps the same epochs as at 800 on seeds 0 and 2. On seed 1 it keeps epoch 4 instead of 95.
  - Under the selection rule, `target_teacher+val` at 20 epochs leads, on CVaR5 against ProtoHedge:

    | Variant | CVaR5 vs ProtoHedge |
    |---|---|
    | `target_teacher+val`, 20 | +12.37% |
    | `target_teacher+val`, 10 | +12.32% |
    | `target_teacher`, 20 | +12.18% |
    | `target_teacher`, 10 | +12.15% |
    | `target_teacher+val`, 800 | +11.52% |

    These differences, within 0.3 points, are far inside the path intervals (about ±1 point). The rule never stated a tie threshold, so it is applied as written: the highest mean CVaR5 wins.
- **Other round-3 runs finished since 2026-11-14** (800 epochs; trainer's selection, then `+val`):
  - `aim`, seed 0: −0.09018 / −0.1698 / −0.2240 (epoch 790). `+val` (epoch 460): −0.09004 / −0.1647 / −0.2092. On the same seed, `target` is at −0.08986 / −0.1679 / −0.2186.
  - `target_k100`, seed 0: `+val` (epoch 83) is at −0.09040 / −0.1643 / −0.2071.
  - ProtoHedge rerun with X9's seeding, seed 1: −0.09816 / −0.1927 / −0.2666 (epoch 396). `+val` (epoch 394): −0.09973 / −0.1930 / −0.2533. It stalls on this seed as X8's did (−0.10351).
  - Still running: `aim` seeds 1–2, `target_k100` seeds 1–2, `target_teacher_k100` seeds 0–2, ProtoHedge rerun seed 2.
- **Round 4, the last development round** (seeds 0–2, test worlds 41–45, both selections recorded; `configs/lanes/x9_round4.txt`, in this order):
  1. `trade_teacher` at 20 and 10 epochs.
     - This is ProtoHedge's form, where a case stores a trade, with the teacher initialisation: the case values start at Deep Hedging's soft-clipped trade at each case state. Layer, learned metric, 500 cases, trainer and settings are ProtoHedge's.
     - It differs from `target_teacher` only in what a case stores, so it separates the form from the teacher at the leader's budgets.
     - Round 1's version of this ablation (`trade_teacher_res`, residual metric, 100 epochs) was past the overfitting onset.
     - It is also a candidate under the selection rule.
  2. `target_teacher_k100` at 20 and 10 epochs, beside its 800-epoch runs, which are running.
- **Selection** is made once rounds 3 and 4 are complete, by the rule as amended on 2026-11-14 (fewer epochs than ProtoHedge's 800 allowed, never more). Then comes a separate confirmation pre-registration with the chosen variant frozen, committed before any confirmation run:
  - fresh test worlds 71–80;
  - the model seeds, and the reuse of X8's trained Deep Hedging and ProtoHedge, decided there.
- **Smoke test** (2 epochs, 200 test paths per world, then deleted). `trade_teacher` runs end to end and writes both records.
  - The teacher library it rebuilds equals the one the runs use exactly.
  - After 2 epochs: test CVaR50 −0.0912, CVaR5 −0.1695, CVaR1 −0.2177. Training loss after the first epoch is 0.2185, against 0.2149 for `target_teacher` on the same seed (same training world).
- **Compute.** The 12 runs (about 2 h) use one worker. They start when X9 is at 6 or fewer training processes: ProtoHedge's seed-2 rerun ends about 02:00. Nice 15, beside R12 and the user's own jobs.

## 2026-11-15 — X9 rounds 3 and 4: outcome and selection (development, not confirmatory)

Seeds 0–2, test worlds 41–45 (`results/x9/SUMMARY_dev.md`). Changes are relative changes in mean CVaR (+ = less risk) against ProtoHedge (X8) or Deep Hedging (X8) at 800 epochs on the same paths. Intervals are 95% over test paths unless marked "seeds and paths".

- **Round 4: the form ablation.** `trade_teacher` is ProtoHedge's form (cases store trades) with the same teacher initialisation, budget and selection as the leader.

  | Agent | CVaR50 | CVaR5 | CVaR1 | Per seed CVaR5 |
  |---|---|---|---|---|
  | Deep Hedging (X8) | −0.08955 | −0.1615 | −0.2037 | −0.1616, −0.1619, −0.1609 |
  | ProtoHedge (X8) | −0.09412 | −0.1836 | −0.2496 | −0.1745, −0.2052, −0.1710 |
  | `target_teacher+val@20` (holdings) | −0.08937 | −0.1608 | −0.2027 | −0.1614, −0.1606, −0.1605 |
  | `trade_teacher+val@20` (trades) | −0.08958 | −0.1686 | −0.2226 | −0.1695, −0.1677, −0.1687 |
  | `trade_teacher@20` | −0.08952 | −0.1679 | −0.2218 | −0.1689, −0.1682, −0.1667 |
  | `trade_teacher+val@10` (= `@10`) | −0.08977 | −0.1658 | −0.2152 | −0.1664, −0.1669, −0.1641 |

  - Holdings against trades, both `+val@20`:
    - CVaR5 +4.61%, seeds and paths [+4.03%, +5.18%], 3/3 seeds;
    - CVaR1 +8.92% [+7.72%, +10.30%], 3/3;
    - CVaR50 +0.23% [−0.03%, +0.52%], 3/3.
  - With the trainer's selection at 20 epochs: CVaR5 +4.01%, CVaR1 +8.10%. At 10 epochs (`+val`): CVaR5 +2.93%, CVaR1 +5.74%.
  - The trade form against Deep Hedging at 20 epochs (`+val`): CVaR5 −4.44% [−5.40%, −3.61%], 0/3; CVaR1 −9.28%, 0/3; CVaR50 −0.04%.
  - Against ProtoHedge it still gains CVaR5 +8.13% and CVaR1 +10.84% (3/3). Its tails get worse with training: CVaR5 is −0.1658 at 10 epochs and −0.1686 at 20.
  - The two forms reach the same training loss. Both start at 0.249 before training (the learned similarity starts random). After 1 epoch they are at 0.2149 (holdings) and 0.2185 (trades); after 20, at 0.2136 and 0.2134.
  - So at the same value of the training objective (CVaR50), the holding form has much lighter tails. This is consistent with diagnostic 2 (untrained cases, Gaussian kernel), where the holding form is near Deep Hedging and the trade form is far from it.
  - A reading, not tested: a trade-form policy's errors add up along a path, while a holding-form policy aims at a holding at every step, so its errors do not.
- **Round 4: `target_teacher_k100` at short budgets** (100 cases).
  - It is close to the 500-case form, slightly worse in the tail: `+val@20` CVaR50 −0.08935, CVaR5 −0.1612, CVaR1 −0.2037.
  - Against the 500-case `+val@20`: CVaR5 −0.25% [−0.36%, −0.14%], 0/3; CVaR1 −0.50%, 0/3.
  - Against ProtoHedge: CVaR5 +12.15%, CVaR1 +18.39% (3/3).
- **Round 3's remaining runs** (800 epochs):

  | Agent | CVaR50 | CVaR5 | CVaR1 | CVaR5 vs Deep Hedging | Epochs kept |
  |---|---|---|---|---|---|
  | `target` (round 2, for reference) | −0.09023 | −0.1699 | −0.2204 | | |
  | `aim` | −0.09007 | −0.1695 | −0.2190 | −5.01%, 0/3 | 790, 617, 383 |
  | `aim+val` | −0.09024 | −0.1673 | −0.2142 | −3.60%, 0/3 | 460, 260, 584 |
  | `target_k100` | −0.08998 | −0.1629 | −0.2064 | −0.93%, 0/3 | 783, 364, 615 |
  | `target_k100+val` | −0.09014 | −0.1632 | −0.2065 | −1.09%, 1/3 | 83, 363, 577 |
  | `target_teacher_k100` | −0.09148 | −0.1745 | −0.2257 | −8.07%, 0/3 | 600, 677, 786 |
  | `target_teacher_k100+val` | −0.08964 | −0.1650 | −0.2127 | −2.22%, 1/3 | 12, 138, 12 |

  - The learned trading rate does not help: at 800 epochs `aim` is level with `target` on CVaR5 (−0.1695 against −0.1699).
  - 100 cases curb the overfitting of the random-start form (`target_k100` CVaR5 −0.1629 against `target`'s −0.1699), but it stays below Deep Hedging (CVaR50 −0.48%, CVaR5 −0.93%).
  - With the teacher initialisation, 100 cases do not prevent the overfitting at 800 epochs. The validation selection keeps a poor epoch on seed 1 (epoch 138, CVaR5 −0.1727).
- **ProtoHedge rerun with X9's seeding** (800 epochs, the authors' code and settings), now on all three seeds.
  - Trainer's selection: −0.09280 / −0.1882 / −0.2725. Validation selection: −0.09334 / −0.1900 / −0.2717.
  - Against X8's runs of the same seeds (−0.09412 / −0.1836 / −0.2496): CVaR50 is better, because seed 1 stalls less (−0.09816 against −0.10351). CVaR5 is worse on seeds 0 and 2 (−0.1806 and −0.1915 against −0.1745 and −0.1710).
  - The validation selection does not help ProtoHedge: CVaR50 −0.58%, CVaR5 −0.96% against its trainer's selection.
  - The leader against the reruns (3/3 seeds each; trainer's / validation selection of ProtoHedge):
    - CVaR5 +14.55% / +15.35%;
    - CVaR1 +25.60% / +25.39%;
    - CVaR50 +3.69% / +4.25%.
- **Case fidelity** (diagnostic, inference only, from the training caches; `fidelity()`, reported in the confirmation).
  - Measure: the absolute gap between the position a case's stored value implies after the trade and Deep Hedging's position after its trade at the case's state, in units of each instrument. The implied position is the stored holding, or the case state's holding plus the stored trade.
  - Median over cases, mean over seeds:

    | Agent | Spot gap | Option gap |
    |---|---|---|
    | `target_teacher+val@20` | 0.026 | 0.014 |
    | `trade_teacher+val@20` | 0.033 | 0.009 |
    | `target_teacher@800` (overfit) | 0.137 | 0.038 |
    | ProtoHedge (X8, random start, 800 epochs) | 0.312 | 0.362 |

  - For scale, Deep Hedging's median trade at the case states is 0.026 (spot) and 0.003 (option).
  - In both teacher-initialised forms, each case keeps what Deep Hedging holds at that real state, to within about one typical trade.
  - ProtoHedge's stored trades are about 12 typical trades from what Deep Hedging trades there, so they cannot be read one by one as the action at the case's state.
  - The 90th percentiles of the spot gap are 0.063 (holdings) and 0.125 (trades).
- **Selection** (the rule as amended on 2026-11-14, applied as written):
  - the best mean CVaR5 against ProtoHedge at 800 epochs, among agents whose mean CVaR50 is at most 0.2% below ProtoHedge's;
  - our variants may train for fewer epochs, never more;
  - no tie threshold was stated, so the highest point estimate wins.

  All 24 development agents meet the CVaR50 condition, because ProtoHedge's mean includes its stalled seed.

  | Rank | Agent | CVaR5 vs ProtoHedge | CVaR50 vs ProtoHedge |
  |---|---|---|---|
  | 1 | `target_teacher+val@20` | +12.37% | +5.05% |
  | 2 | `target_teacher+val@10` | +12.32% | +5.04% |
  | 3 | `target_teacher@20` | +12.18% | +5.07% |
  | 4 | `target_teacher_k100+val@20` | +12.15% | +5.07% |
  | 5 | `target_teacher@10` | +12.15% | +5.06% |
  | 6 | `target_teacher+val@40` | +12.06% | +4.99% |
  | 7–8 | `target_teacher_k100@10` and `+val@10` (same epochs) | +12.06% | +5.05% |
  | 9 | `target_teacher_k100@20` | +11.97% | +5.06% |
  | 10 | `target_teacher+val@800` | +11.52% | +4.52% |

  The rest, in order:

  | Agent | CVaR5 vs ProtoHedge |
  |---|---|
  | `target_teacher@40` | +11.36% |
  | `target_k100@800` | +11.23% |
  | `target_k100+val@800` | +11.08% |
  | `target_teacher_k100+val@800` | +10.09% |
  | `trade_teacher@10` (= `+val@10`) | +9.67% |
  | `aim+val@800` | +8.88% |
  | `trade_teacher@20` | +8.51% |
  | `target+val@800` | +8.22% |
  | `trade_teacher+val@20` | +8.13% |
  | `aim@800` | +7.64% |
  | `target@800` | +7.46% |
  | `target_teacher_k100@800` | +4.94% |
  | `target_teacher@800` | +1.01% |

  - **Selected: `target_teacher` fine-tuned for 20 epochs with the validation selection (`target_teacher+val@20`).** It has ProtoHedge's 500 cases, its layer, learned metric, trainer and settings, with case values that start at Deep Hedging's holdings.
  - The first nine agents are within 0.4 points of each other, far inside the path intervals (about ±1 point). The choice among them is the literal rule's.
  - Check of the frozen grading code (not evidence): the confirmation's grade (`grade_confirm`, 2,000 replicates) run on development data meets all seven hypotheses below. For example, X9-1 is +12.37%, seeds and paths [+6.09%, +21.62%], and X9-6 is +0.20% [+0.06%, +0.31%].
- **Compute.**
  - Round 4: 12 runs on one worker, 01:52–03:17.
  - Round 3's last run ended at 05:26: `target_teacher_k100` seed 2, started at 02:01 on the slot ProtoHedge's rerun freed.

## 2026-11-15 — X9 confirmation pre-registration: the frozen case hedger against the original ProtoHedge and Deep Hedging on fresh test worlds (before any confirmation run)

- **Frozen variant**, selected in development by the rule (previous entry): `target_teacher` fine-tuned for 20 epochs, validation selection (`target_teacher+val@20`).
  - It has ProtoHedge's 500 cases, ClusteredProtoLayer, learned metric, trainer and settings.
  - Each case stores the holding to reach (trade = weighted case holding − current holding), not the trade.
  - Each case value starts at Deep Hedging's holding after its trade at the case's state.
  - Of the 20 epochs, it keeps the one with the lowest validation loss on ProtoHedge's own validation world.
  - In development (seeds 0–2, worlds 41–45), against ProtoHedge at 800 epochs (95% intervals over paths, then over seeds and paths):
    - CVaR5 +12.37% [+11.44%, +13.34%] [+6.09%, +21.62%], 3/3 seeds;
    - CVaR1 +18.80% [+16.85%, +20.85%] [+11.58%, +28.20%], 3/3;
    - CVaR50 +5.05% [+4.70%, +5.41%] [−0.08%, +13.54%], 2/3.
  - Against Deep Hedging: CVaR50 +0.20% [+0.06%, +0.31%], CVaR5 +0.37% [+0.06%, +0.74%], CVaR1 +0.47% [−0.10%, +1.14%] (seeds and paths), each 3/3.
- **Setting.** As in X7–X9: the stochastic-volatility world of ProtoHedge's paper.
  - ProtoHedge's `SimpleWorld_Spot_ATM`: 20 steps, 10,000 training paths, default seed.
  - Its trainer and the configuration of its SV notebook: CVaR50 objective, batch 32, Adam lr 1e-3, clipvalue 1, global_clipnorm 1.
  - Its validation world (1,000 paths), and the authors' prototype extraction with K = 500.
- **Model seeds 3–12**, X8 confirmation's seeds.
  - Their Deep Hedging and ProtoHedge (800 epochs, the authors' code and settings) are reused as X8 trained them. They are restored read-only from X8's caches, with a guard that raises if an epoch starts (`--refs`). The smoke test below left both seed-3 cache files byte-identical.
  - Our variant is new on these seeds:
    - its cases are ProtoHedge's 500 cases of the seed (the authors' extraction from that seed's Deep Hedging, X8's files);
    - its teacher is that same Deep Hedging;
    - it is trained with ProtoHedge's trainer for 20 epochs, seeded as in X9 (Python `random`, numpy, TensorFlow).
- **Test worlds 71–80** (5,000 paths each, 50,000 in all). They have never been used: X7 used 21–30, development 41–45, X8's confirmation 61–70.
- **Agents** (`CONFIRM` in `scripts/x9_case_hedge.py`).
  - `ours`: `target_teacher+val@20`.
  - `ours (trainer's selection)`: the same runs with the trainer's own choice (lowest training loss), `target_teacher@20`.
  - `trade form`: `trade_teacher+val@20`, the ablation of the form. It is the same model storing trades (ProtoHedge's form), with the same teacher initialisation (Deep Hedging's trade at each case state), budget and selection.
  - `ph`: the original ProtoHedge (X8's runs).
  - `dh`: Deep Hedging (X8's runs), the teacher and the unconstrained reference.
- **Statistic.** As X8: the relative change in CVaR_α of the per-path test gains, with each agent's CVaR averaged over seeds (+ = less risk).
  - Decisions use the 95% bootstrap interval that resamples model seeds, then test paths within each seed (2,000 replicates, seed 20261115).
  - The path-only interval is reported alongside.
- **Hypotheses** (`HYPOTHESES`; met if the lower bound of the seeds-and-paths interval clears the threshold):
  - **X9-1 (primary).** `ours` vs ProtoHedge, CVaR5: > 0.
  - **X9-2.** Same pair, CVaR1: > 0.
  - **X9-3 (non-inferiority on the paper's metric).** Same pair, CVaR50: > −1% (X8-3's margin).
  - **X9-4 (matches its teacher on the paper's metric).** `ours` vs Deep Hedging, CVaR50: > −0.5%.
  - **X9-5 (matches its teacher in the tail).** `ours` vs Deep Hedging, CVaR5: > −1%.
  - **X9-6 (better than Deep Hedging on the paper's metric).** `ours` vs Deep Hedging, CVaR50: > 0.
  - **X9-7 (the form carries the tail gain).** `ours` vs `trade form`, CVaR5: > 0.
- **Reported without prediction** (`PAIRS`, the agent table, `fidelity()`):
  - `ours` vs Deep Hedging and vs `trade form`, on all three metrics;
  - `ours (trainer's selection)` vs ProtoHedge and vs Deep Hedging;
  - `trade form` vs ProtoHedge and vs Deep Hedging;
  - ProtoHedge vs Deep Hedging;
  - failure rate (test utility more than 3% behind the seed's Deep Hedging) and mean utility;
  - per-seed results and seeds better;
  - case fidelity (inference only, from the training caches): for `ours`, `ours (trainer's selection)`, `trade form` and ProtoHedge, the gap between each case's implied position and Deep Hedging's at the case's state, with its median and 90th percentile over cases per instrument, averaged over seeds.
    - In development: 0.026 / 0.014 (spot / option median) for `ours`, 0.033 / 0.009 for `trade form`, 0.312 / 0.362 for ProtoHedge.
- **Expectations, from development and X8.**
  - In development, `ours` is level with Deep Hedging.
  - In X8's confirmation, ProtoHedge is behind Deep Hedging by 0.99% on CVaR50, 11.4% on CVaR5 (0 of 10 seeds better) and 25.5% on CVaR1, with one failure (seed 12).
  - If `ours` matches Deep Hedging on these seeds, it is ahead of ProtoHedge by about 10% on CVaR5 and 20% on CVaR1, and by about 1% on CVaR50 (mostly from seed 12).
  - X9-6 is the uncertain one: development's +0.20% is small.
  - X9-7: development gives +4.61% [+4.03%, +5.18%], 3/3.
- **Not tested.**
  - ProtoHedge with the validation selection on these seeds. It would need 10 new 800-epoch runs, and in development it did not help ProtoHedge: CVaR50 −0.58%, CVaR5 −0.96% against its trainer's selection.
  - Black–Scholes.
- **Smoke test** (before this entry; development worlds, 200 paths, seed 3; files deleted afterwards):
  - `target_teacher` for 2 epochs builds seed 3's teacher library from X8's Deep Hedging (restored read-only) and records both selections. Test CVaR50/5/1: −0.08948 / −0.1587 / −0.1950.
  - `--refs` restores X8's seed-3 Deep Hedging and ProtoHedge in 7 s and 10 s: −0.08904 / −0.1597 / −0.1972 and −0.0894 / −0.1720 / −0.2359.
  - Both X8 cache files keep their md5 and modification time.
  - The frozen grade (`--grade --phase confirm` calls `grade_confirm`) ran end to end on development data (previous entry).
- **Compute.** `configs/lanes/x9_confirm.txt`, one lane runner with 2 workers at nice 10, beside R12 (3 workers) and the user's own jobs:
  - first the references (inference only, about 1 min per seed);
  - then `ours` for seeds 3–12 (about 11 min each under the current load);
  - then the ablation;
  - about 4 CPU-hours in all.

## 2026-11-15 — X9 confirmation outcome: all seven hypotheses met

- **Run.** 05:52–07:17, `configs/lanes/x9_confirm.txt`, one runner with 2 workers. All 30 jobs finished, none failed. Results are in `results/x9/SUMMARY_confirm_confirmation.md` (`--grade --phase confirm`, the frozen grade).
  - X8's 20 cache files of seeds 3–12 keep their modification times (2026-11-11 and 2026-11-12), and seed 3's keep their md5.
  - Our variant kept the validation epochs 4–16 of its 20 (the trainer's selection, epochs 18–19). Each run trained for 4–9 minutes.
- **Agents** (means over model seeds 3–12, test worlds 71–80, 50,000 paths per seed):

  | Agent | Utility | CVaR50 | CVaR5 | CVaR1 | Failures |
  |---|---|---|---|---|---|
  | `ours` (`target_teacher+val@20`) | −0.09012 | −0.09010 | −0.1627 | −0.2054 | 0/10 |
  | `ours (trainer's selection)` | −0.09026 | −0.09025 | −0.1638 | −0.2075 | 0/10 |
  | `trade form` (`trade_teacher+val@20`) | −0.09072 | −0.09070 | −0.1740 | −0.2346 | 0/10 |
  | ProtoHedge (X8, 800 epochs) | −0.09159 | −0.09156 | −0.1845 | −0.2670 | 1/10 (seed 12) |
  | Deep Hedging (X8, 800 epochs) | −0.09027 | −0.09026 | −0.1638 | −0.2088 | 0/10 |

- **Hypotheses** (95% interval over seeds and paths; met if its lower bound clears the threshold):

  | | Comparison | Metric | Threshold | Change | Seeds and paths | Paths | Seeds better | Verdict |
  |---|---|---|---|---|---|---|---|---|
  | X9-1 (primary) | ours vs ProtoHedge | CVaR5 | > 0 | +11.82% | [+10.29%, +13.49%] | [+11.16%, +12.48%] | 10/10 | **met** |
  | X9-2 | ours vs ProtoHedge | CVaR1 | > 0 | +23.05% | [+19.38%, +27.34%] | [+21.67%, +24.43%] | 10/10 | **met** |
  | X9-3 | ours vs ProtoHedge | CVaR50 | > −1% | +1.60% | [+0.66%, +3.18%] | [+1.40%, +1.80%] | 10/10 | **met** |
  | X9-4 | ours vs Deep Hedging | CVaR50 | > −0.5% | +0.18% | [+0.12%, +0.24%] | [+0.12%, +0.24%] | 10/10 | **met** |
  | X9-5 | ours vs Deep Hedging | CVaR5 | > −1% | +0.69% | [+0.20%, +1.33%] | [+0.54%, +0.83%] | 8/10 | **met** |
  | X9-6 | ours vs Deep Hedging | CVaR50 | > 0 | +0.18% | [+0.12%, +0.24%] | [+0.12%, +0.24%] | 10/10 | **met** |
  | X9-7 | ours vs trade form | CVaR5 | > 0 | +6.47% | [+5.47%, +7.36%] | [+5.87%, +7.04%] | 10/10 | **met** |

- **Reported without prediction** (seeds and paths intervals):
  - `ours` vs Deep Hedging, CVaR1: +1.62% [+0.32%, +3.41%], 8/10.
  - `ours` vs `trade form`: CVaR50 +0.66% [+0.51%, +0.83%], CVaR1 +12.44% [+10.08%, +14.66%], 10/10 each.
  - `ours (trainer's selection)`:
    - vs ProtoHedge: CVaR50 +1.43% [+0.50%, +2.97%] (9/10), CVaR5 +11.25% (10/10), CVaR1 +22.29% (10/10);
    - vs Deep Hedging, level: CVaR50 +0.01% [−0.09%, +0.12%] (5/10), CVaR5 +0.05% (4/10), CVaR1 +0.64% (4/10).
  - `trade form`:
    - vs ProtoHedge: CVaR50 +0.94% (8/10), CVaR5 +5.72%, CVaR1 +12.11% (10/10);
    - vs Deep Hedging: −0.48%, −6.18%, −12.37%, 0/10 on each.
  - ProtoHedge vs Deep Hedging: CVaR50 −1.44% [−3.08%, −0.50%], CVaR5 −12.62%, CVaR1 −27.86%, 0/10 on each. This is close to X8's confirmation on worlds 61–70 (−0.99%, −11.38%, −25.50%).
  - Case fidelity, median gap over cases, spot / option:
    - `ours`: 0.026 / 0.014 (90th percentile 0.066 / 0.042);
    - `ours (trainer's selection)`: 0.034 / 0.016;
    - `trade form`: 0.041 / 0.010;
    - ProtoHedge: 0.319 / 0.252 (90th percentile 0.532 / 0.408);
    - Deep Hedging's median trade at the case states: 0.024 / 0.003.
- **Reading.**
  - **The improvement over ProtoHedge replicates** on 10 new model seeds and fresh test worlds, on every seed and every metric: CVaR5 +11.8%, CVaR1 +23.1%, CVaR50 +1.6%.
  - The CVaR50 gain was hypothesised only as non-inferiority, but its seeds-and-paths interval is above zero. It holds on all 10 seeds, including the nine where ProtoHedge does not fail. Development's +5.05% had been inflated by ProtoHedge's stalled seed.
  - **Ours is also slightly ahead of its teacher, Deep Hedging:** CVaR50 +0.18% (10/10, X9-6), CVaR5 +0.69% (8/10), CVaR1 +1.62% (8/10, reported).
    - The trainer's own selection is level with Deep Hedging, so this small edge comes with the validation selection: the 20-epoch fine-tune stopped at the lowest validation loss.
    - This is a small margin over an unconstrained network. The constrained, case-based policy matching its teacher is the main point.
  - **The form carries the tail gain** (X9-7). With the same teacher, budget and selection, storing trades instead of holdings loses 6.5% on CVaR5 and 12.4% on CVaR1, on every seed. The trade form is below Deep Hedging on every seed and metric, though still ahead of ProtoHedge.
  - **The cases stay readable.** Each case keeps Deep Hedging's holding at its real state to about one typical trade. ProtoHedge's stored trades are 13 typical spot trades from what Deep Hedging trades there.
  - **Compute.** Ours fine-tunes for 20 epochs on top of the trained Deep Hedging, which ProtoHedge's case extraction also needs. ProtoHedge trains for 800 epochs on top of it. Under this machine's load, that is 4–9 minutes against about 6 hours (X9's ProtoHedge reruns).
  - **Scope.**
    - One world: ProtoHedge's stochastic-volatility world, with ProtoHedge's settings and K = 500.
    - ProtoHedge and Deep Hedging run with the authors' code, settings, budget and selection.
    - Black–Scholes was not tested, and ProtoHedge with the validation selection was not tested on these seeds (in development it did not help).

## 2026-11-15 — X10 pre-registration, the final hedging experiment: X9's frozen case hedger against ProtoHedge and Deep Hedging, fairly compared, in ProtoHedge's two simulated worlds and on real SPY options (before any X10 run on test data)

- **Researcher's request** (2026-11-15).
  - A final experiment that confirms, with fair comparisons, that our model works on deep hedging.
  - Equal training where it makes sense, enough seeds and enough worlds (stochastic volatility, Black–Scholes, S&P 500).
  - Model seeds 3–12 reused in SV; 4 workers once R12 finishes.
  - The corrected SPY panel, with the data pipeline checked and the data inspected.
- **What X10 adds to X9.** X9 confirmed the frozen hedger against ProtoHedge as its authors train it, in one world. It left three questions open:
  1. Training was not equal: ours fine-tunes for 20 epochs from Deep Hedging's positions; ProtoHedge trains for 800 from random values.
  2. ProtoHedge was never given the Deep Hedging start at 800 epochs, nor validation selection on the confirmation seeds.
  3. Only one world was tested.
- **The frozen method** is X9's `target_teacher+val@20`, unchanged:
  - ProtoHedge's layer, learned metric, trainer and settings, on the seed's case library from the authors' extraction;
  - each case stores the holding to reach, starting at Deep Hedging's holding after its trade at the case state;
  - 20 epochs, keeping the epoch with the lowest loss on ProtoHedge's validation world.

  Nothing in it is tuned for Black–Scholes or SPY, and no X10 choice uses X10 test data. The number of cases is ProtoHedge's for each world: 500 in SV and 100 in BS (the paper's choices), and 100 in SPY, which hedges with the spot only, as BS does.
- **Worlds** (ProtoHedge's code throughout: gym, trainer, case extraction, Deep Hedging, ProtoAgent; nothing in `protohedge-main` modified):
  - **SV.** ProtoHedge's stochastic-volatility world in the published configuration (X7–X9), K = 500. Test worlds 81–90, 5,000 paths each, never used.
  - **BS.** ProtoHedge's Black–Scholes world in the published configuration (X7: the BS notebook's Keras-default optimiser), K = 100. Test worlds 81–90, never used.
  - **SPY.** The corrected panel (R3's), loaded through `src/protorl/finance/tf_spy_world.py`.
    - Each episode is 20 trading days with a short listed at-the-money call, about 30 days to expiry, hedged with SPY only.
    - R3's accounting in ProtoHedge's gym form: prices normalised by the first spot; payoff = premium − terminal value of the call; CRSP total-return hedge gains; 2 bp per share traded. The gym has no terminal liquidation cost, which averages 1.1 bp for the delta hedge.
    - ProtoHedge's settings, with the SV notebook's optimiser (lr 1e-3, clipvalue 1, global_clipnorm 1); K = 100.
    - Splits: train on episodes in 2005–2015 (1,379), validate on 2016–2018 (387; ProtoHedge's validation world for every run), test on 2019-02-05 to 2025-08-28 (867: 361 in 2019–2021, 402 in 2022–2024, 104 in 2025). The 8 episodes that straddle a boundary are dropped.
    - R3 used 2019–2025 for its own hedgers. None of X10's hedgers or code has seen SPY data before this entry, apart from the checks below, which use 2005–2018 only.
- **Data checks** (`scripts/x10_spy_data.py`, `results/x10/SPY_DATA.md`; all 14 passed, before any learning run):
  - integrity: shapes, finite values, increasing dates, no gaps over 4 days;
  - the contract: strike/S0 between 0.996 and 1.004 (1st to 99th percentile); expiry after the episode end;
  - the premium is the first quoted price exactly, and every terminal value is at or above intrinsic value;
  - hedge gains = price change + dividends (3.9 ex-days a year, median 47 bp);
  - deltas in [0, 1], with correlation 0.997 to Black–Scholes deltas from the panel's implied volatility;
  - implied volatility median 14.7% against 13.6% realised;
  - R3's committed delta-hedge aggregates reproduced to 1e-9;
  - ProtoHedge's gym accounting equal to R3's minus its terminal cost, path by path, to 6e-17.
- **Model seeds 3–12** in every world, seeded as X9 (Python `random`, numpy, TensorFlow).
  - SV reuses X8's Deep Hedging and ProtoHedge (restored read-only with the epoch guard; cache files unchanged), X8's case libraries and X9's teacher libraries.
  - BS and SPY train every model anew. Each seed's Deep Hedging writes its case library (the authors' extraction) and teacher values, and the dependent jobs wait for them.
  - SPY's caches, case libraries and per-episode gains stay outside the repository (`~/deephedging/.deephedging_real_runs/protorl_x10`).
- **Arms** (`scripts/x10_hedge.py`). Every learned arm uses ProtoHedge's trainer and settings, and every training run records both selections: the trainer's (lowest training loss) and validation (`+val`).

  | Arm | What it is | Epochs |
  |---|---|---|
  | `dh` | Deep Hedging (depth 3, softplus), the teacher and the source of the cases | 800 |
  | `ph` | ProtoHedge as published: random case values. SV: X8's runs, trainer's selection only | 800 |
  | `ph_rerun` | SV only: the same, a new seeded run, for ProtoHedge with validation selection | 800 |
  | `ph_dh` | ProtoHedge's own `ProtoAgent`, its case values started at Deep Hedging's trade at each case state | 20 and 800 |
  | `ours` | the frozen hedger (`target_teacher`) | 20 and 800 |

- **Equal training, defined.** Besides the published comparison (each method as its authors train it), there are three controls:
  - **Equal start, budget and selection:** `ours+val@20` against `ph_dh+val@20`.
  - **Equal start, ProtoHedge's 800 epochs, equal selection:** `ours+val@800` against `ph_dh+val@800`.
  - **ProtoHedge's own recipe given validation selection:** `ours+val@20` against `ph+val@800` (SV: `ph_rerun+val@800`).
- **Statistics** (`grade()`; 2,000 replicates, seed 20261115).
  - SV and BS: the relative change in the seed-mean CVaR of the per-path test gains (+ = less risk), with X8's interval (model seeds, then test paths within each drawn seed).
  - SPY: the difference in basis points of the initial spot, with an interval that resamples model seeds and moving blocks of 20 consecutive test episodes, the same blocks for every seed. The episodes overlap, and every seed sees the same history. Relative changes are unstable on SPY, whose CVaR50 is near zero (R3).
  - A hypothesis is met if the interval's lower bound clears its threshold: at the Bonferroni level 1 − 0.05/3 (98.33%) for the primary family, at 95% for the rest.
- **Hypotheses** (frozen as `PRIMARY`, `SECONDARY` and `INTERP`):
  - **Primary** (the published comparison: `ours+val@20` vs `ph@800`, CVaR5):
    - **P-SV:** > 0;
    - **P-BS:** > −1% (ProtoHedge ties Deep Hedging under Black–Scholes, so non-inferiority);
    - **P-SPY:** > −5 bp (non-inferiority).
  - **Secondary**, each world:
    - **F20:** `ours+val@20` vs `ph_dh+val@20`, CVaR5 > 0;
    - **F800:** `ours+val@800` vs `ph_dh+val@800`, CVaR5 > 0;
    - **V:** `ours+val@20` vs ProtoHedge with validation selection, CVaR5 > 0 (SV), > −1% (BS), > −5 bp (SPY);
    - **D50:** `ours+val@20` vs `dh@800`, CVaR50 > −0.5% (SV, BS), > −2 bp (SPY);
    - **D5:** the same pair, CVaR5 > −1% (SV, BS), > −5 bp (SPY).
  - **Interpretability**, each world (I-SV, I-BS, I-SPY): the median case-fidelity gap (spot) of `ours+val@20` is below `ph@800`'s on all 10 seeds.
- **Reported without prediction.**
  - Every agent against ProtoHedge and against Deep Hedging, on CVaR50, CVaR5 and CVaR1.
  - The trainer's selections; `ph_dh` against `ph`.
  - SPY: the panel's delta hedge and the unhedged position (no learning) as references, every agent against the delta hedge, and the sub-windows 2019–2021, 2022–2024 and 2025.
  - Failure rates: test utility more than 3% behind the seed's Deep Hedging (SV, BS), or more than 2 bp behind it (SPY).
  - Per-seed tables.
  - Interpretability, on the decisions of the first 2,000 paths of the first test world (SPY: all test episodes):
    - case fidelity, median and 90th percentile over cases;
    - effective number of cases per decision, 1/Σw²;
    - weight of the 5 heaviest cases;
    - the change in the weighted case value when only those 5 are kept.
    The weights are recomputed from the layer and checked against its own output (`recompute_max_abs`).
  - SV: the largest weight difference to X9's run of the same seed, for `ours@20` and `ph_dh@20`.
  - SPY: each agent's holding minus the listed call's delta (mean, mean absolute), and the P&L of that difference, in basis points per episode.
- **Expectations, written now.**
  - **SV.** P-SV, F20, D50 and D5 met (X9: +11.8%, +6.5%, +0.18%, +0.69% on worlds 71–80, with the same models). F800 and V likely met: in development, validation selection did not help ProtoHedge, and the trade form drifted away from its teacher as it trained.
  - **BS.** ProtoHedge matches Deep Hedging there (published; X7: tails 2.4–3.0% worse on the seeds where it trained, one seed of three stalled). P-BS and D likely met. F20 and F800 uncertain: in SV the form's effect was in the spot, which is BS's only instrument, but its size there is unknown.
  - **SPY.** Uncertain throughout. With about 1,400 training episodes every learned agent may overfit. On an earlier version of this data, learned CVaR50 hedgers had fatter tails than delta hedging (D3). Ours and `ph_dh` start from the teacher.
  - **Interpretability.** I-SV met (X9: 0.026 against 0.319); I-BS and I-SPY likely met.
- **What will be claimed** (decision rule, written now). "Our hedger beats or matches ProtoHedge on deep hedging under fair comparisons" if:
  - all three primary hypotheses are met;
  - F20 and F800 are met in SV and BS.

  SPY is reported as it comes out: it extends the claim to real data if P-SPY is met, and superiority there is claimed only if its 95% interval lies above 0 (reported). Any hypothesis not met is reported as not met.
- **Checks before this entry** (no test data used):
  1. **Smoke runs.** 2-epoch runs of every arm in every world: SV and BS on development worlds 41–45 (200 paths), SPY on its validation years. Every run completes and writes both records. Interpretability weights are recomputed to within 4e-7 of each layer's output. The grade ran end to end on the smoke records, and both bootstrap schemes were exercised (the SPY blocks cover all 867 test positions). The files were then deleted.
  2. **Reproduction of X9 through training** (SV, development seed 0, 20 epochs). X10's code retrains X9's development runs from scratch. Both match bit for bit: identical weights at both selections, and identical training and validation losses at all 20 epochs.
     - `ph_dh`, which is ProtoHedge's own `ProtoAgent`, against X9's `trade_teacher`, which uses our class: epochs 19 and 16. So X9's trade-form ablation was ProtoHedge's own model, verified through training.
     - `ours` against X9's `target_teacher`: epochs 18 and 18.
  3. **Deep Hedging learns on SPY** (development seed 0, 800 epochs, ProtoHedge's settings, scored on 2016–2018 only; 35 minutes).
   - On the validation years:

     | Policy | CVaR50 | CVaR5 | Mean P&L |
     |---|---|---|---|
     | Deep Hedging, trainer's selection (epoch 730) | +1.6 bp | −147 bp | +47 bp |
     | Deep Hedging, validation selection (epoch 469) | +2.2 bp | −129 bp | |
     | the listed call's delta hedge | −33.7 bp | −133 bp | +3 bp |
     | unhedged | −36.7 bp | −183 bp | |

   - It does not bet on the drift: its holding is within +0.03 and −0.01 of the call's delta on average.
   - It departs from that delta by 0.17 shares per decision on average, and those departures earn about +40 bp per episode, on the training years and on the validation years alike.
   - No look-ahead: the features are known at each decision, and hedge gains are the next day's move (data check 4).
   - On the training years, which include 2008, its CVaR5 is worse than the delta hedge's (−245 bp against −161 bp): the CVaR50 objective trades the extreme tail for the middle of the distribution.
   - Because of this, every SPY run also reports its holding minus the call's delta and the P&L of that difference (`spy_excess`), and the delta hedge is reported beside every agent.
   - The teacher stays Deep Hedging with the trainer's selection, as in SV and BS (validation loss: minimum 0.00349 at epoch 469, 0.00387 at 800).
- **Compute.** `configs/lanes/x10.txt`: 190 jobs, one runner with 4 workers at nice 10, started once R12 has finished.
  - Order: Deep Hedging (SPY, then BS); SV's restored references and 20-epoch arms; the SPY and BS arms; SV's 800-epoch fairness arms; ProtoHedge's seeded SV rerun last.
  - About 220 worker-hours, about 2.3 days under the current load.

## 2026-11-15 — R12 outcome: all five predictions met. At high service levels the case-based newsvendor beats the best published censored-demand method on 4 of 5 panels, its lead grows with the service level on all 5, and the regimes and the stakes rule matter

- **Run.** All 165 pre-registered jobs finished at 13:42: ours at 5 level speeds × 5 panels × 3 critical ratios, the ablations at 0.95, and the baseline jobs. Nothing was changed after the pre-registration.
  - Graded with `scripts/r12_high_service.py --grade`: `results/r12/SUMMARY.md`, `results/r12/comparisons.csv`.
  - The verdicts below are computed from `comparisons.csv` with the pre-registered rules.
- **Setting** (as pre-registered): R5d's equal-information protocol. Every method sees the same uncensored 60-day burn-in, then only sales and the stockout flag. Ours is R9's v2, frozen: R5c with online weekday offsets, four demand regimes, and the stakes rule. The baselines are 52 variants of every published censored-demand family.
- **Statistic.** The primary protocol is temporal: each method's variant is chosen on the first half of every series' scored days and scored on the second half. Intervals are bootstrapped over series (2,000 replicates).
- **Predictions** (temporal protocol; + = ours cheaper):

  | | Prediction | Result | Verdict |
  |---|---|---|---|
  | R12-1 (primary) | Rossmann, critical ratio 0.95: ours beats the best baseline (lower bound > 0) | +17.5% [+16.9%, +18.0%], 1,076/1,115 stores | **met** |
  | R12-2 | At 0.95, ours beats the best baseline (lower bound > 0) on ≥ 3 of 5 panels | 4 of 5 (see below) | **met** |
  | R12-3 | Ours' lead is larger at 0.95 than at 0.7 on ≥ 4 of 5 panels | 5 of 5 (see below) | **met** |
  | R12-4 (regimes) | Rossmann, 0.95: four regimes beat one (lower bound > 0) | +5.7% [+5.3%, +6.1%], 896/1,115 | **met** |
  | R12-5 (rule) | At 0.95, stakes non-inferior to averaging (lower bound > −1%) on ≥ 4 of 5 panels, and stakes beats MAP on Rossmann (lower bound > 0) | non-inferior on 4 of 5 (see below); MAP +14.3% [+13.3%, +15.2%] | **met** |

  - **R12-2 per panel** at 0.95:
    - interval above 0: M5 items +11.5% [+5.5%, +16.5%] (519/600), M5 store × department +9.1% [+5.1%, +12.4%] (56/70), M5 item × state +3.6% [+1.6%, +5.2%] (458/600);
    - interval touching 0: the COVID-19 countries, +17.1% [−0.4%, +31.6%] (37/55).
  - **R12-3 per panel** (0.7 → 0.95): Rossmann +7.1% → +17.5%; countries −28.6% → +17.1%; M5 items −0.2% → +11.5%; item × state +0.3% → +3.6%; store × department +2.5% → +9.1%.
  - **R12-5, stakes against averaging** at 0.95 (lower bounds in brackets):
    - Rossmann +8.9% [+8.3%];
    - M5 items +17.6% [+11.8%];
    - item × state +5.0% [+3.8%];
    - store × department +3.3% [+2.0%];
    - countries −4.6% [−10.8%], the one panel where non-inferiority is not shown.
- **Reported without prediction.**
  - **The tuning protocols agree on Rossmann, item × state and store × department, but not on M5 items.** Ours against the best baseline at 0.95, under the primary protocol, tuned on 30% of the series (R8b; range over 20 splits), and in hindsight:

    | Panel | Primary | R8b, split 0 | R8b, 20 splits | Hindsight |
    |---|---|---|---|---|
    | Rossmann | +17.5% | +14.8% | +14.8% to +15.7% | +15.1% |
    | item × state | +3.6% | +3.2% | | +3.3% |
    | store × department | +9.1% | +7.8% | | +6.7% |
    | countries | +17.1% | +15.1% | +5.8% to +40.5% | +17.0% |
    | M5 items | +11.5% | +5.7% | −4.5% to +6.9% | −2.0% |

    The M5 item win therefore depends on the tuning protocol.
  - **Critical ratio 0.9:** Rossmann +15.5%, countries +15.5%, M5 items +13.3%, item × state +2.4%, store × department +6.0%. All five intervals are above 0.
  - **Critical ratio 0.7:**
    - Rossmann +7.1% [+6.6%, +7.6%];
    - a short Kaplan–Meier window wins on the countries, −28.6% [−38.1%, −21.3%];
    - the three Walmart panels are level (M5 items −0.2%, item × state +0.3%, store × department +2.5%; intervals contain 0).
  - **The regimes** (four against one, 0.95):
    - countries +7.8% [+4.9%, +11.2%];
    - store × department +2.5% [+1.4%, +3.8%];
    - M5 items +0.8% [−0.7%, +2.2%] and item × state +0.9% [−0.3%, +2.0%], not significant.
  - **The rule** (0.95):
    - stakes beats MAP by 7.0–16.9% on the four retail panels (M5 items +16.9%, item × state +10.3%, store × department +7.0%, Rossmann +14.3%);
    - on the countries, stakes, averaging and MAP are level (stakes vs MAP −0.8% [−8.5%, +5.9%]).
  - **Averaging the same libraries against the best baseline** (0.95):
    - Rossmann +9.4%, countries +20.8%, store × department +6.1%;
    - M5 items −7.3% [−24.2%, +4.1%] and item × state −1.5% [−3.4%, +0.3%].
    So on the M5 panels, the stakes rule is what puts the regime libraries ahead of the baselines.
- **Reading.**
  - At a high service level the censored newsvendor's mistakes are lopsided: a stockout costs 19 times an unsold unit at 0.95. The case-based policy that tracks demand through its censored likelihood is then cheaper than every published censored-demand method on four of five panels, and its lead grows with the service level on all five.
  - The regimes and the stakes rule, which add little or nothing at 0.7 on intermittent Walmart items (R5e, R9-4), matter at 0.95:
    - stakes beats averaging the same regime libraries on all four retail panels;
    - stakes beats MAP on all four retail panels;
    - four regimes beat one on Rossmann, the countries and store × department.
  - This matches the paper's criterion: regime knowledge and the stakes term pay where mistakes are lopsided.
  - Limits:
    - the M5 item win is not robust to the tuning protocol;
    - on the countries the rule does not matter, and the primary interval touches 0;
    - the setting remains the perishable daily newsvendor without lead times (R6, where a Kaplan–Meier window won with lead times).

## 2026-11-16 — X10 engineering note: the job list had 100 malformed lines and the run stopped silently after 60 of 190 jobs; repaired and relaunched with no change to the design. An interim look at the finished SV cells is recorded (it is not the graded outcome)

- **What went wrong (my error).** The job list committed with the pre-registration (`configs/lanes/x10.txt`, c4c6af6) had 100 malformed lines, 65–164: the SPY and BS arm jobs, with the epoch count merged into the arm (`--arm ours 20 ... --epochs`) and a space in the output file name.
  - The runner started on 2026-11-15 at 13:42. Its four worker threads died one after the other on the first malformed lines (`FileNotFoundError`, 20:19–20:29), and it then printed "all jobs finished" at 20:29:14 with 60 of 190 records: SPY and BS Deep Hedging, the SV references, and SV `ours` and `ph_dh` at 20 epochs.
  - I found it on 2026-11-16 at about 19:40, while preparing a status report. About 23 hours of run time were lost. No record is wrong: the malformed jobs never started.
- **Repair.**
  - The 100 lines are rewritten to the pre-registered commands. The list has the same 190 world/arm/epoch/seed cells as the pre-registration; `python scripts/lanes.py configs/lanes/x10.txt --check` reports 190 jobs and no problem.
  - `scripts/lanes.py` now checks every line before anything starts (known output suffix, program found, no output listed twice) and refuses to launch on a malformed line. A job that cannot be started is reported as FAILED and the worker moves on. The runner prints the number of failed jobs and exits with code 1 if there is any. `--check` validates a list without running it.
- **No change to the design.** `scripts/x10_hedge.py`, the modules it imports and the hypotheses are unchanged since c4c6af6 (`git diff c4c6af6` is empty for them). Seeds, test worlds, arms, epochs, thresholds and the claim rule are as frozen. Before the relaunch I had read no X10 result, only which record files existed and the runner's log.
- **Relaunch.** 2026-11-16 at 19:49:00, 4 workers at low priority. Finished records are skipped; the 130 remaining jobs run in the listed order (SPY arms, BS arms, the SV 800-epoch controls).
  - Measured times: SPY 20-epoch jobs about 25 s; SPY 800-epoch jobs 0.16 h; SPY Deep Hedging 0.70 h; BS Deep Hedging 1.79 h; SV 20-epoch jobs 0.06–0.07 h. In X9's development runs an 800-epoch case-hedger job took 3.4–3.9 h with 100 cases and 5.8–7.3 h with 500.
  - Expected: SPY on the evening of Nov 16, BS by about Nov 18, the SV 800-epoch controls by about Nov 19–20. My earlier estimate (Nov 18–19 for everything) was too optimistic.
- **An interim look, recorded because the pre-registration has no clause on interim looks.** On 2026-11-16 at about 20:00, after the relaunch, I computed the SV comparisons whose cells were complete (10 of 10 seeds on both sides; test worlds 81–90), for a status report and an overtraining audit the user asked for. I used the frozen grader's own functions and bootstrap seed, read-only; nothing was written to the repository.
  - It is not the graded outcome. X10 has no stopping rule; every job runs whatever the look shows; no setting, hypothesis or threshold was changed after it, and none will be. The outcome is what `scripts/x10_hedge.py --grade` reports once all 190 records exist.

  | | Comparison (SV) | Interim value | Seeds better |
  |---|---|---|---|
  | P-SV (threshold > 0) | `ours+val@20` vs `ph@800`, CVaR5 | +11.35% [+9.48%, +13.47%] (98.33% interval) | 10/10 |
  | F20-SV (> 0) | `ours+val@20` vs `ph_dh+val@20`, CVaR5 | +5.91% [+5.01%, +6.70%] | 10/10 |
  | D50-SV (> −0.5%) | `ours+val@20` vs `dh@800`, CVaR50 | +0.19% [+0.13%, +0.24%] | 10/10 |
  | D5-SV (> −1%) | `ours+val@20` vs `dh@800`, CVaR5 | +0.53% [+0.12%, +1.04%] | 7/10 |
  | reported | `ours+val@20` vs `ph@800`, CVaR1 | +22.12% [+18.61%, +26.62%] | 10/10 |
  | reported | `ours+val@20` vs `ph@800`, CVaR50 | +1.42% [+0.50%, +2.98%] | 10/10 |

  - F800-SV and V-SV were not computed (their runs had not started). No BS or SPY hypothesis was computed.
  - **What these SV numbers are.** X10's SV `ours` at 20 epochs retrains X9's confirmation models bit for bit (largest absolute weight difference 0.0 on all ten seeds, as designed: seeds 3–12 are reused). The SV rows at 20 epochs are therefore X9's ten trained models on ten new test worlds (81–90 instead of 71–80): a replication on fresh paths, not on fresh training seeds. The method had been selected on development seeds 0–2.
  - **Overtraining, same look.** In-sample against test CVaR5, seed means: Deep Hedging −0.16364 / −0.16408; `ours+val@20` −0.16237 / −0.16321; `ours@20` −0.16185 / −0.16418; `ph_dh+val@20` −0.16864 / −0.17345; `ph@800` −0.17576 / −0.18411. The test value is worse than the in-sample value by 0.3% for Deep Hedging, 0.5% for ours with validation selection, 1.4% for ours with the trainer's selection, 2.9% for `ph_dh` and 4.8% for ProtoHedge. Validation picks epochs 4–16 for ours.
  - For the same audit I read the in-sample and test values of the SPY records that existed then (800 epochs: seed 3, and seed 4 for `ph`). On seed 3, with the trainer's selection at 800 epochs both case hedgers fit the training years far better than the test years: `ours` CVaR5 −0.01058 in-sample against −0.02295 on test (epoch 795), `ph_dh` −0.00618 against −0.02386 (epoch 627). Validation selection stops at epoch 20 (`ours`, test −0.01605) and epoch 2 (`ph_dh`, test −0.02012). This is one seed and no result. It shows why the method was frozen with 20 epochs and validation selection, and that the trainer's selection at 800 epochs overtrains on 11 years of real data.
  - I will not compute BS or SPY comparisons before the grading.

## 2026-11-16 — Audit of the results behind the paper's claims (leakage, tuning on scored data, overtraining), at the user's request; one correction: R12 ran 66 baseline variants, not 52

- **Scope.** For each family of claims I checked: (1) the data used to choose settings is separate from the data scored; (2) the agent gets no information at test time that it should not have; (3) the baselines get equal budget and information; (4) the result rests on fresh seeds or held-out data, with intervals; (5) in-sample against held-out performance. Each item says how it was checked: **re-run** (computed again today), **code read**, or **protocol read** (from this log, not re-run).
  - `scripts/audit_checks.py` (new, read-only) reproduces the recomputed numbers from the stored files without the graders.
- **Correction: R12 ran 66 baseline variants, not 52.** The R12 pre-registration (2026-11-10), its outcome entry, commit 47f6909 and the paper say 52. The baseline files have 66 on every panel and ratio:
  - Kaplan–Meier with 7 windows × 3 weekday treatments (21);
  - AIM with 2 step rules × 7 step sizes × 3 weekday treatments (42);
  - Chen et al. with and without weekday factors (2);
  - exponential smoothing with the stockout fix (1).

  R10 ran the same 66. The error does not favour us: ours was compared with the best of 66.
- **Newsvendor, R12 (re-run).**
  - The primary comparisons, recomputed from the per-series costs, match the grader: Rossmann +17.45%, countries +17.12%, M5 items +11.52%, item × state +3.56%, store × department +9.13%.
  - `r12_high_service.py --check` re-run on real series (Rossmann and M5 item × state), all pass: changing demand after a day leaves every earlier order unchanged, for ours under the three rules and for all 66 baselines; raising demand on stockout days leaves every order unchanged (only sales are seen); the cost function is right.
  - Stress test 1, hindsight for the baselines only: ours (level speed chosen on the first halves) against the baseline variant that is best on the scored halves. Rossmann +16.64%, countries +7.31%, M5 items +1.68%, item × state +3.49%, store × department +8.82%. Ours stays ahead on all five; the M5 item lead nearly vanishes, in line with what the outcome entry says of that panel.
  - Stress test 2, ours at its worst level speed against the baseline chosen on the first halves: Rossmann +13.36%, countries −0.50%, store × department −9.15%, item × state −12.38%, M5 items −38.99%. The level speed therefore matters on four panels (it is chosen on the first halves, like the baselines' variants); the Rossmann result does not depend on it.
  - Limits that stay:
    - Rossmann was used in R8, R10 and R12 (the same stores; R12-1 extends R10's trend to a higher ratio);
    - the method was designed on two epidemic series and its v2 was motivated by Rossmann and the countries, so the three M5 panels are the cleanest evidence;
    - the baselines are our implementations from the papers' specifications, and they were not checked against published numbers;
    - at ratio 0.7 a 7-day window tuned in hindsight beats ours on the countries by 25–35%.
- **Robots (code read; one re-computation).**
  - No leakage. In `run_x3_cheetah.py` and `cheetah_switch.py` the hidden direction is passed only to the oracle; every other agent gets the observation and the belief. κ is chosen on a development tape with its own seeds; the test tape has another seed. The confirmations (A5, A1, M3) use fresh seeds 110–119 with every setting frozen.
  - Budget. The learners get the libraries' total environment steps (2 × 300k against 600k on HalfCheetah, 4 × 1M against 4M on Ant). Not counted for SIW: 30 development episodes × 5 values of κ, and 30 episodes for the velocity model, about 180k steps on HalfCheetah.
  - The uncounted steps do not explain the result. In the hard HalfCheetah world the stakes blend, which needs no κ and no velocity model, scores 1,678 against SIW's 1,662 (SIW minus stakes blend −17 [−62, +35] over seeds; `results/a5/x3b`), and both are far above the best learner (629).
  - The same numbers say that **in the hard HalfCheetah world the information term adds nothing: the stakes term carries the result** (stakes blend minus averaging +630, minus MAP +688, minus cost-sensitive MAP +319; 10 of 10 seeds each). The information term does add on Ant (horizon SIW 1,778 against the stakes blend's 1,200) and, modestly, in the noisy symmetric HalfCheetah world (+86 [+44, +127]). The paper's robots table has no stakes-blend row for HalfCheetah; `results/a5/x3b/SUMMARY.md` has the column.
  - A noise floor, seen in the same file: with equal stakes, the stakes blend and averaging are the same rule written in two ways, and their returns differ by 76 (clean signal) and 15 (noisy signal) on the 10-seed mean, and by up to 335 on one seed. The simulator amplifies rounding differences. Differences of that size between rules are noise.
  - What the rules are given and the learners are not: libraries trained with the regime known (controls: M3's label-free libraries, A6(ii), E3); the signal model in the filter (control: E3, fitted); and the stakes, computed from the reward's known wrong-way penalty (`regret_stakes`). The last is not stated in the paper.
  - Baselines: recurrent TD3 got three times the budget only in the literature's world, not in the hard world; the VariBAD-style and label-trained agents are our implementations; no meta-RL baseline was run on Ant. The hard world is ours, built from the theory and pre-registered.
- **Exact-Bayes worlds (protocol read; code read).** E2 confirms on fresh seeds and a fresh tape with every setting frozen, and reports the predictions that flipped. The three-regime multipliers were chosen on development worlds and tested on fresh ones, with the misses reported (TC3b 1 of 3, TC3c 2 of 3; within 5.4% of Bayes). `eval/rollout.py` passes the true regime only to the oracle. The filter knows the true model in these worlds (controls: C1c with fitted models, E3).
- **M5 held-out inventory, R4c (protocol read).** The test period was untouched until the single run; κ came from R4b's validation. Ours is level with the censoring-aware boosted trees (+1.6% [0.0, 3.3] and +1.4% [−0.1, 2.8]) and about 3% worse at ratio 0.8. The 31–39% gains are over methods that fall into the censoring trap. Averaging is level with SIW there.
- **HDPO benchmark, R7 (protocol read).** A reimplementation with a passing reproduction check (81.1% against the paper's 81.3%); every trainable method had the same shortened patience and 3 seeds. The pre-registered margin was narrowly missed (97.7% of HDPO's profit: −2.33% against a −2% margin). The abstract says 98%.
- **Hedging (X9 re-computed; X10 running).**
  - In `x10_hedge.py` the training, validation and test worlds are separate objects; the test worlds are only evaluated; selection uses the training loss or the validation world.
  - In-sample against test CVaR5 on X9's confirmation (seed means): ours with validation selection −0.16237 / −0.16271 (test worse by 0.2%), ours with the trainer's selection 1.2%, ProtoHedge's trade form 3.2–3.4%. X10's interim values are in the entry above.
  - What X9 shows: storing holdings and starting from Deep Hedging's make the case hedger as good as Deep Hedging and better than ProtoHedge. The gain does not come from regimes or from the stakes rule (X8-4 and X8-5 were not met).
- **Verdict.** I found no test-time leakage, no tuning on scored data, and no overtraining in the frozen methods. The failed predictions are in the paper. The weak points are of framing and disclosure; for the manuscript:
  1. HalfCheetah, hard world: the stakes term carries the result, not the information term. Add the stakes-blend row.
  2. State what the rules are given (regime-labelled libraries, the signal model, the stakes from the reward), with the controls.
  3. Meta-RL baselines: our implementations; three times the budget only in the literature's world; none on Ant.
  4. Hedging: the gain over ProtoHedge comes from the holdings form and the Deep Hedging start, not from regimes or SIW.
  5. Newsvendor: baselines not checked against published numbers; Rossmann reused; the M5 item win depends on the protocol; the abstract's COVID-19 claim holds against methods as published, not against a tuned window.
  6. R4c: level with the censoring-aware trees.
  7. Small inconsistencies: 52 → 66 variants; the abstract's "750–1,900" against the regime table's "+780 to +1,920"; the abstract's 98% for R7's 97.7%.
- **Coverage.**
  - Re-run or re-computed for this audit: R12 (checks, primary comparisons, two stress tests); the hard HalfCheetah world (A5's X3b) and the Ant confirmation's table (A2) from their per-seed files; X9's confirmation; X10's finished SV cells.
  - Code read: the robots' rollout and selection code; the exact-Bayes rollout; X10's worlds and selection.
  - Protocol read only (from this log): E2, which confirms the exact-Bayes results and the simulated correlation-flip hedging on fresh seeds and paths with every setting frozen; A1 and M3; R4c; R7; the earlier newsvendor rounds R5–R10.
  - Not re-examined: the results reported as nulls (R1, R2, R3, R6, R11), where there is no win to overstate.
- **Paper, additions only (2026-11-16).**
  - The stakes-blend row in the robots table (hard HalfCheetah 1,678; hard Ant 1,200, from `results/a2_confirm`), with a note in its caption.
  - A red note in the robots' Results paragraph (weak points 1–3).
  - Red notes correcting 52 to 66 in the main text and the appendix.
  - A new appendix subsection, "Audit of the results (2026-11-16)": the R12 stress tests, the robots findings, the hedging in-sample and test values.
  - No word of the previous text is removed. Weak points 4–6 and the two abstract inconsistencies of point 7 are left for the rewrite. PDF rebuilt (30 pages, no undefined reference).

## 2026-11-17 — X10 status at 01:05: 134 of 190 records, no failed job; SPY complete, BS under way; finish estimate revised

- **Records.**
  - SPY 60 of 60, complete since 21:04 on Nov 16.
  - BS 34 of 60: Deep Hedging on all seeds, every arm on seeds 3–6, the 20-epoch arms on seeds 7–8.
  - SV 40 of 70: the references and the 20-epoch arms. The 30 SV 800-epoch controls (`ours`, `ph_dh`, `ph_rerun`) start when BS ends.
- **Times since the relaunch.** SPY 800-epoch jobs 0.14–0.18 h; BS 800-epoch jobs 0.95–1.48 h; BS 20-epoch jobs 0.03 h. The machine is shared (load average 38 on 10 cores; X10 runs at the lowest priority).
- **Estimate.** BS complete at about 06:00 on Nov 17. An SV 800-epoch job should take between 2.2 h (40 times a 20-epoch job, less the fixed costs) and 7 h (X9's development runs), so the 30 SV jobs end between the night of Nov 17 and the morning of Nov 19. The Nov 16 entry's estimate (Nov 19–20) stays as the late bound.
- No BS or SPY comparison has been computed. The grading runs once, when all 190 records exist.

## 2026-11-18 — X10 outcome: P-SV and P-BS met, P-SPY not met, so the claim fixed in advance is not made. At equal start, budget and selection the case hedger beats ProtoHedge's own model in all three worlds (F20, F800: 6 of 6, 10/10 seeds each), and it is not worse than Deep Hedging anywhere (D50, D5: 6 of 6)

- **Run.** All 190 jobs finished at 23:15 on Nov 17, none failed (one runner, 4 workers, relaunched on Nov 16 at 19:49 after the job-list repair). Graded at 23:17 by `scripts/x10_hedge.py --grade`, unchanged since the pre-registration (c4c6af6): `results/x10/SUMMARY.md`.
  - No design choice changed after the pre-registration.
  - The interim SV look of Nov 16 (recorded above) changed nothing, and no BS or SPY comparison was computed before the grading.
  - The summary's header says "test episodes 2019-01 to 2025-08": that is the split; the first test episode starts on 2019-02-05.
- **Primary** (Bonferroni, 98.33%; CVaR5, `ours+val@20` against `ph@800`):

  | | Result | Interval | Seeds better | Verdict |
  |---|---|---|---|---|
  | P-SV (> 0) | +11.35% | [+9.48%, +13.47%] | 10/10 | **met** |
  | P-BS (> −1%) | +22.06% | [+2.96%, +39.21%] | 10/10 | **met** |
  | P-SPY (> −5 bp) | +18.0 bp | [−61.6, +104.4] bp | 9/10 | **not met** |

- **Secondary** (95%): 14 of 15 met.

  | | SV | BS | SPY |
  |---|---|---|---|
  | F20 (> 0): `ours+val@20` vs `ph_dh+val@20` | +5.91% [+5.01, +6.70], met | +2.63% [+2.32, +3.02], met | +22.2 bp [+9.0, +37.2], met |
  | F800 (> 0): `ours+val@800` vs `ph_dh+val@800` | +11.66% [+8.38, +14.49], met | +3.54% [+2.31, +4.71], met | +79.6 bp [+24.6, +143.6], met |
  | V: vs ProtoHedge with validation selection | +8.38% [+6.30, +11.29], met (> 0) | +21.93% [+7.73, +36.14], met (> −1%) | +32.4 bp [−38.5, +111.9], **not met** (> −5 bp) |
  | D50: vs `dh@800`, CVaR50 | +0.19% [+0.13, +0.24], met | +0.14% [+0.08, +0.22], met | +6.3 bp [+2.7, +11.1], met |
  | D5: vs `dh@800`, CVaR5 | +0.53% [+0.12, +1.04], met (7/10) | +0.30% [−0.03, +0.65], met (8/10) | +32.5 bp [+18.4, +45.2], met |

  Every F, V and D50 comparison favours ours on 10 of 10 seeds.
- **Interpretability.** I-SV, I-BS and I-SPY met (10/10 seeds each). Median case-fidelity gap (spot): ours 0.0265 / 0.020 / 0.034 against ProtoHedge's 0.329 / 0.113 / 0.338 (SV / BS / SPY).
- **Decision rule** (written in the pre-registration). The claim "our hedger beats or matches ProtoHedge on deep hedging under fair comparisons" needed all three primary hypotheses, and F20 and F800 in SV and BS.
  - P-SPY is not met, so **the claim is not made**.
  - SPY clause: the claim is not extended to real data, and superiority over ProtoHedge as published is not shown on SPY (95% interval [−51.8, +92.9] bp).
  - What stands is what each hypothesis says, reported as met or not met:
    - in SV and BS, ours beats ProtoHedge as published (P), ProtoHedge's own model at equal start, budget and selection (F20, F800) and ProtoHedge with validation selection (V);
    - on SPY, ours beats ProtoHedge's own model at equal start, budget and selection (F20, F800), but not ProtoHedge as published (P) or with validation selection (V);
    - ours is not worse than Deep Hedging in any world (D50, D5);
    - its cases are closer to Deep Hedging's positions than ProtoHedge's on every seed in every world (I).
- **Reported without prediction.**
  - **Failures** (test utility more than 3% behind the seed's Deep Hedging, 2 bp on SPY):

    | | SV | BS | SPY |
    |---|---|---|---|
    | ProtoHedge as published | 1/10 (seed 12) | 3/10 (seeds 4, 8, 11) | 10/10 |
    | ProtoHedge with validation selection | 3/10 (seeded rerun) | 3/10 | 10/10 |
    | ProtoHedge's model from Deep Hedging, 20 epochs | 0/10 | 0/10 | 3/10 |
    | ProtoHedge's model from Deep Hedging, 800 epochs (validation selection) | 1/10 | 0/10 | 7/10 |
    | ours (`+val@20`) | 0/10 | 0/10 | 0/10 |

    - On SPY, ProtoHedge collapses onto about one case per decision: effective number of cases 1.2, weight of the five heaviest 0.99.
    - It also holds 0.23 shares less than the listed call's delta on average.
  - **Where P-BS comes from.** Against ProtoHedge as published, ours is +46.5% in CVaR5 on ProtoHedge's three failed seeds and +3.0% on the other seven; it is better on all ten.
  - **SPY seed by seed** (ours minus ProtoHedge, CVaR5, seeds 3–12): +34, +10, +12, +15, +13, −4, +30, +42, +5, +23 bp.
    - The uncertainty lies in the one test history, not in the seeds: the interval over blocks alone is [−61.7, +106.2] bp.
  - **SPY against no learning** (95%).
    - Ours against the listed call's delta hedge: CVaR50 +31.4 bp [+12.8, +51.0], CVaR5 +9.1 bp [−83.4, +75.8], CVaR1 +10.1 bp [−126.1, +60.3].
    - Deep Hedging with validation selection against the delta hedge: CVaR5 −1.2 bp [−87.2, +63.4].
    - No learned hedger beats the delta hedge in the tail with confidence.
    - By sub-window (CVaR5, mean over seeds):

      | Sub-window | Ours | Deep Hedging | ProtoHedge | Delta hedge |
      |---|---|---|---|---|
      | 2019–2021 | −126 bp | −148 | −146 | −169 |
      | 2022–2024 | −142 | −169 | −187 | **−93** |
      | 2025 | −261 | −299 | −296 | −270 |

      In 2022–2024 the delta hedge has the lightest tail of all.
  - **Holding minus the call's delta on SPY** (medians over seeds):
    - ours: mean +0.02, mean absolute 0.17; the departures earn +47 bp per episode;
    - Deep Hedging: +0.02, 0.19, +50 bp (about +40 bp on its training and validation years in the pre-registration's check);
    - ProtoHedge: −0.23, 0.29, +45 bp.
  - **The trainer's selection at 800 epochs overtrains.**
    - In SV, `ours@800` is −15.6% in CVaR5 against Deep Hedging (0/10 seeds better; 10/10 failures), and `ph_dh@800` −25.2% (9/10 failures).
    - In BS, `ours@800` is −2.7%; on SPY, −47 bp in CVaR1.
    - With validation selection, ours at 800 epochs keeps an early epoch (median 9.5 in SV, 20 on SPY, 304 in BS) and stays close to ours at 20 epochs.
  - **Deep Hedging with validation selection.** In BS, −0.58% CVaR5 against its trainer's selection (0/10). On SPY, +22.2 bp [+8.0, +33.7] (10/10).
  - **SV reproduction of X9.** `ours@20`, `ours+val@20`, `ph_dh@20` and `ph_dh+val@20` are X9's models bit for bit (largest weight difference 0).
  - **Training time** (median, shared machine). Equal at equal epochs:
    - SV: 3.7 vs 3.6 min at 20 epochs; 123 vs 122 min at 800;
    - BS: 1.6 vs 1.4; 58 vs 57;
    - SPY: 0.3 vs 0.3; 9.0 vs 8.8.

    ProtoHedge as published trains 800 epochs (BS 58 min, SPY 9 min; SV X8's runs). Deep Hedging, which both recipes need, takes 103 min (BS) and 46 min (SPY).
- **Checks after the grading** (not pre-registered; `scripts/x10_checks.py`, read-only):
  1. **Leakage, simulated worlds.** The worlds were rebuilt exactly as X10 builds them, in SV and BS. No test path of worlds 81–90 (5,000 each) equals any of the 10,000 training or 1,000 validation paths, or a path of another test world. Worlds 81–90 appear in no earlier script (X7: 21–30; X8: 41–45 and 61–70; X9: 41–45 and 71–80).
  2. **Leakage, SPY.**
     - Splits:
       - training 2005-01-10 to 2015-12-31 (1,379 episodes);
       - validation 2016-01-04 to 2018-12-24 (387);
       - test 2019-02-05 to 2025-08-28 (867).
     - No episode is in two splits, and the 8 straddling episodes are dropped.
     - Code read (`tf_spy_world.py`, `x10_hedge.py`, `x7_ph_orig.py`): the agents see the normalised spot, their holding and the time left; hedge gains are the next day's move; case libraries and feature scalers come from training-world states only; selection uses training loss or validation loss, never test data.
  3. **Overtraining** (in-sample against test CVaR5):

     | | SV (test worse by) | BS (test worse by) | SPY (test − in-sample) |
     |---|---|---|---|
     | ours `+val@20` | 0.5% | −0.4% (test slightly better) | +36 bp |
     | Deep Hedging | 0.3% | −0.5% | +37 bp |
     | ProtoHedge as published | 4.8% | | |
     | `ours@800` | 16.1% | 2.5% | −85 bp |
     | `ph_dh@800` | 21.1% | | −153 bp |
     | `ph_dh+val@800` | | | −114 bp |

     On SPY, positive means the test years (2019–2025) score better than the training years (2005–2015, which include 2008); ours behaves like Deep Hedging.
  4. **Multiplicity.** At a Bonferroni level over all 18 primary and secondary tests (99.72%, 4,000 replicates), every secondary verdict is unchanged:
     - F20: SV [+4.53, +7.07]%, BS [+2.21, +3.18]%, SPY [+4.9, +45.4] bp;
     - F800: SV [+6.89, +15.84]%, BS [+1.76, +5.27]%, SPY [+10.8, +176.7] bp;
     - V: SV [+5.84, +13.03]% and BS [+2.50, +42.51]%, met; SPY [−73.7, +145.6] bp, not met;
     - D50: SV [+0.10, +0.26]%, BS [+0.06, +0.25]%, SPY [+0.9, +14.0] bp;
     - D5: SV [−0.03, +1.34]% and BS [−0.20, +0.79]% (met: the margin is −1%; at this level both intervals contain 0), SPY [+13.4, +51.7] bp.
  5. **Against Deep Hedging with validation selection**, which the D tests do not use (95%):
     - BS: CVaR50 +0.21% [+0.14, +0.28], CVaR5 +0.88% [+0.55, +1.28] (10/10 each);
     - SPY: CVaR50 +5.7 bp [+1.6, +10.0] (10/10); CVaR5 +10.3 bp [−5.5, +23.3] (7/10), which narrowly misses the −5 bp margin. Against Deep Hedging given the same selection, ours is level in the SPY tail.
  6. **P-BS on the seven seeds where ProtoHedge does not fail** (seeds 3, 5, 6, 7, 9, 10, 12; 98.33%): +3.03% [+2.24, +3.70], 7/7 seeds. Without ProtoHedge's failures, ours still has a lighter tail, by about 3%.
  7. **SPY against the listed call's delta hedge** (98.33%): CVaR50 +31.4 bp [+9.2, +56.9] (10/10); CVaR5 +9.1 bp [−91.1, +89.9] (7/10).
- **What X10 shows.**
  - In ProtoHedge's two simulated worlds the frozen case hedger beats ProtoHedge as published and ProtoHedge's own model at equal start, budget and selection. It is not worse than Deep Hedging. Its cases are 4–12 times closer to Deep Hedging's positions than ProtoHedge's.
  - On real SPY options it beats ProtoHedge's own model at equal start, budget and selection, and it is not worse than Deep Hedging as trained (level with Deep Hedging given validation selection). But its edge over ProtoHedge as published is not shown, and no learned hedger beats the delta hedge in the tail with confidence.
  - Under Black–Scholes most of the gain over ProtoHedge as published comes from ProtoHedge failing on three seeds; on the other seven it is about 3%.
  - ProtoHedge as published fails on 14 of its 30 runs (1 SV, 3 BS, 10 SPY); ours on none.
  - What X10 does not show:
    - anything about regimes or SIW: the hedger has neither;
    - fresh training seeds in SV: the 20-epoch models are X9's;
    - superiority over Deep Hedging: it was not pre-registered, and ours is Deep Hedging plus 20 epochs in case form with validation selection; no Deep Hedging fine-tuned the same way was run.
- **Files.**
  - Committed:
    - `results/x10/runs/*.json` (360 records, aggregates only; the SPY records hold no per-episode values);
    - `results/x10/SUMMARY.md`;
    - `results/x10/prototypes/` (the BS case libraries, simulated);
    - `scripts/x10_checks.py`.
  - Not committed:
    - the per-path gains (`results/x10/episodes/*.npy`, ignored, as for X9);
    - the training caches (ignored);
    - everything derived from SPY beyond the records, which stays in `~/deephedging/.deephedging_real_runs/protorl_x10`.
- **Paper (additions only; no word removed, checked with a word diff; PDF 33 pages).**
  - Main text:
    - a paragraph and a table (Table 3) on X10 at the end of the simulated-hedging section;
    - a sentence each in the abstract, the contributions and the conclusion;
    - in the limitations, a red note saying what X10 updates, plus the SPY, seed and regime caveats.
  - Appendix: a new section C.8 (design, execution including the stalled job list, outcome, a table of every agent, results reported without prediction, the checks after the grading); a ledger row.
  - Red notes for the audit's remaining points:
    - the abstract's robot range (777–1,924 in the results);
    - HDPO's 98%, which is 97.7% and narrowly missed its margin;
    - the newsvendor baselines (our implementations; Rossmann reused; the Walmart panels are the cleanest evidence);
    - "public decision log", which is private and needs an anonymised copy for review.
  - Not added: a row in the regime table, which lists gains from regime knowledge; X10 uses none.

## 2026-11-18 — Information-access audit at the user's request: only on the robots do our rules get information their baselines lack, and the controls remove it one piece at a time; the newsvendor and hedging comparisons use equal information

- **Why.** The user asked whether any of the strongest results come from our method knowing more than the methods it beats. The audit of 2026-11-16 checked leakage, tuning on scored data, budgets and overtraining. This one reads, in the code, what each method observes or is given, in training and at test time. Read-only; nothing was rerun.
- **Robots (X3, X3b–X3e, A1, A2, A5, M3, E3).** SIW is given three things:
  1. The exact regime filter, built from the simulator's true signal noise, switching probability and number of goals (`benchmarks/cheetah_switch.py`, `benchmarks/ant_dir.py`). The network and the case library on (state, belief) get the same belief. The RL²- and VariBAD-style agents learn their own (`run_baselines_cheetah.py`: none sees the exact belief).
  2. Regime labels in training. Each library is trained with its goal known and fixed: 300k steps per direction, 600k in total, the learners' budget.
  3. The stakes, k_i = 1 + w_i from the reward's wrong-way penalty (`run_x3b_stakes_sweep.regret_stakes`; A2 the same). Stakes read from a critic were unstable in B1 and were not used again. The learners see the penalty only through the reward.
  - Controls, one privilege at a time, on HalfCheetah only:
    - M3 (fresh seeds 110–119) removes the labels and keeps the exact filter. SIW stays +660 to +793 ahead of the label-free learners, but labels are still worth 373 (1,289 against 1,662).
    - E3 replaces the filter by one fitted with EM (no labels in the fit) and keeps the labelled libraries. It keeps 99% of SIW's gain over averaging in the hard world (+798 against +809), on development seeds 0–4; it was not repeated on fresh seeds.
    - No run removes the labels and the exact filter together, no run learns the stakes, and Ant has none of these controls.
  - On hard HalfCheetah the stakes blend alone is level with SIW (audit of 2026-11-16), so that result rests on the given stakes.
  - Not a problem: the confirmation used fresh seeds 110–119 and a new test tape (seed 50101); κ is chosen on development episodes; the budgets are equal.
  - The paper's sentence "The gain does not rely on privileged information" is too strong. A red note is added there and at the abstract's robot sentence.
- **Exact-Bayes worlds (I1, TC1, TC2).** SIW, averaging and MAP use the same belief and the same libraries; the Bayes agent is the reference. Equal information. The worlds are ours, built to show the failure modes.
- **Newsvendor (R5–R12).** Equal information:
  - every method sees only its own series' past sales after the same 60-day burn-in, which is uncensored for all;
  - the scale is the burn-in mean (`r5d_censored_equal.scaled`);
  - no method reads promotions, holidays or prices;
  - weekday factors (fixed or online) are offered to the baselines too;
  - our regime model is a Gaussian HMM fitted per series by EM on past deviations, with stockout days left out of the fit and treated as censored in the filter; the batched fit does not pool series (`r5_newsvendor_benchmark.fit_ghmm_batch`);
  - R12's black-box checks (changing future demand, raising demand on stockout days: no order changes) pass for ours and all 66 baselines (rerun on 2026-11-16).
  - The open point is reuse, not information: Rossmann informed R9's design (online weekday offsets), so it is not a fresh panel; the M5 panels are.
- **Hedging (X8–X10).** Equal information:
  - Deep Hedging, ProtoHedge's ProtoAgent and our case hedger all use the price, the current holding and the time left (the gym's defaults; `x10_hedge.build_and_train`);
  - the listed call's delta is in the SPY panel, but no learned agent reads it; it serves the delta-hedge reference and the reports;
  - Deep Hedging's holdings are queried only at the training case states;
  - X8's belief comes from an HMM fitted on the training world's returns and uses only the returns seen so far on the path (`x8_regime_ph_orig.hmm_for`, `tf_regime_proto.path_beliefs`).
  - On SPY every main learned hedger, ProtoHedge included, earns about +45 to +50 bp per episode from departing from the delta (medians over seeds; about +40 bp in Deep Hedging's training and validation years). Deep Hedging's mean CVaR50 is also 25 bp above the delta hedge's. Our CVaR50 edge over the delta hedge (+31 bp [+13, +51]) is therefore shared by the learned hedgers rather than specific to ours, and none of them lightens the tail with confidence.
- **The user's two questions.**
  - We do not beat ProtoHedge everywhere: P-SPY was not met (+18 bp [−62, +104]).
  - We do not beat the delta hedge in the tail on real data: +9 bp [−83, +76]; in 2022–2024 the delta hedge has the lightest tail of all.
- **Paper (additions only).** Red notes at the abstract's robot sentence and at "The gain does not rely on privileged information"; a paragraph "Information access" in the audit appendix. No word removed.

## 2026-11-23 — S experiments: the move to the CBS GPUs, S1 and S2 development plans, S5 pre-registration, S9 plan (before any S run)

- **Why.** The plan of 2026-11-22 (S1–S10) fixes the paper's remaining limitations.
  - The user asked to run all of S1–S10 and decide how to split the papers afterwards.
  - The runs use Columbia Business School's ResearchGrid (A40 and A100 GPUs), directly on GPU nodes, each job pinned
    to one GPU by UUID.
  - Designs for every step: `docs/s_experiments.md`. Runbook: `cluster/README.md`.
- **Engineering (no change to any earlier experiment's design or code path).**
  - **Device support** (`utils/device.py`):
    - Networks train where `PROTORL_DEVICE` says; the default is the CPU. Environments, filters, replay buffers and
      the rules stay on the CPU. Trained modules come back on the CPU.
    - With the default, `td3_vec`, `rtd3` and `varibad_td3` give bit-identical parameters to the code before the
      change: tiny trainings of each, including a case refresh, on the laptop
      (`tests/test_device.py::test_reference_digests`).
    - GPU runs are not bit-reproducible, so within an experiment every arm runs on the same kind of device. Every
      record names its device.
  - **Measured on the laptop, one thread:** a TD3 update takes 3.8 ms; an Ant-v5 step 0.28 ms; a HalfCheetah-v5 step
    0.06 ms. A recurrent TD3 update takes about 120 ms and a VariBAD-style update about 145 ms (laptop under heavy
    load). Network updates dominate training. The per-job speed-up and the number of jobs per GPU are measured on
    the cluster (`scripts/gpu_bench.py`) before the first launch.
  - **Job runner** (`scripts/lanes.py`):
    - GPU pinning by UUID; per-job environment tokens.
    - Dependencies (`AFTER=`): a scoring job waits for its training record; a job whose dependency fails, fails.
    - Clean stops (SIGTERM is passed to jobs; a drain file); a header line in each job's log (time, host, GPU,
      command).
    - Default behaviour unchanged; self-tested.
  - **Cluster tooling** (`cluster/`):
    - Immutable code snapshots per commit, one shared private results tree (chmod 700).
    - Upload refuses licensed and finance data.
    - The GPU check runs again just before every launch, and the PID is verified before any stop.
    - Package versions pinned to the laptop's (gymnasium 1.3.0, mujoco 3.17.0, torch 2.10.0, numpy 1.26.4, scipy
      1.13.1).
  - **New code:**
    - `filters/switching_linear.py`: an EM-fitted switching linear regression. Tests recover the HalfCheetah and Ant
      signal models from unlabelled sequences, and its filter equals the exact filter at the true parameters.
    - `agents/sac_vec.py`: SAC around any deterministic actor. Tests: it learns a bandit with a network and with a
      case library, and is deterministic on the CPU.
    - Ant takes a fitted filter (`benchmarks/ant_dir.py`; default unchanged).
    - `varibad_td3` takes a 2-D velocity (`n_vel`; the default is bit-identical).
    - The full test suite passes: 56 tests, the 43 earlier ones and 13 new.
- **S1 development plan** (seeds 0–2; `configs/s1/s1_protocol.yaml`, `scripts/s1_no_privilege.py`). The robots with
  none of the audit's three privileges.
  - **Libraries:** routed label-free training (M3), with the routing filter learned during training: EM on the
    signals seen so far, refitted every 50k (HalfCheetah) or 100k (Ant) transitions, each refit aligned to the last.
    Budgets as M3 and A2: 600k and 4M TD3 steps. Two warm-ups of the training filter: v1 fits after 10k random
    transitions, v2 after 100k.
  - **Scoring filter:** EM in each scored world on exploration with random blends of the libraries (E3).
  - **Stakes from rewards:** each library acts alone; its reward rate in each fitted regime is weighted by smoothed
    posteriors. Libraries are matched to regimes by these rates. k_i = (r_ii − max_j r_ji) / mean_i r_ii.
  - **κ (and H on Ant)** maximise SIW's own development return in the scored world.
  - **Reported in each world:**
    - SIW (HalfCheetah over whole library actions, as M3; Ant horizon SIW, as A2), one-step SIW on Ant, MAP,
      cost-sensitive MAP, the stakes blend and averaging, all without privileges;
    - the same libraries with the exact filter, formula stakes and true matching (what the privileges are worth);
    - the oracle;
    - the fitted filters, estimated against formula stakes, held-out regime accuracy, and held-out likelihood for
      R = 1–6 (the number of regimes is the one modelling choice left).
  - **Earlier learners:** A5/A1/A2's learners, seeds 110–119, are scored on S1's tape. The belief learners keep the
    exact belief.
  - **What decides the confirmation's design:**
    - whether filter-free label-free training makes running gaits, read from the libraries' oracle return (Ant
      especially);
    - which warm-up;
    - how far the estimated stakes fall from the formula's;
    - SIW's development return without privileges against with them.
    - If filter-free training fails on a robot, the fallback is training with the exact filter and scoring without
      privileges, disclosed as such.
  - **Confirmation:** seeds 110–119 and a fresh tape, pre-registered after this round.
  - **Compute:** 12 GPU training jobs and 12 CPU scoring jobs (`configs/lanes/s1_dev_*.txt`).
- **S2 development plan** (seeds 0–2; `configs/s2/s2_protocol.yaml`, `scripts/s2_baselines.py`). Stronger robot
  baselines, tuned as much as SIW is.
  - **Six families:** the exact-belief network and case library with TD3 (as before) and with SAC; recurrent TD3;
    VariBAD-style.
  - **Robots:** HalfCheetah and Ant. These are the first meta-RL learners on Ant.
  - **Five configurations each** (c0 = the setting used so far), hard world, budget 1: 180 GPU jobs. Recurrent agents
    on HalfCheetah also at 3× at confirmation.
  - **Selection:** the highest mean development return over the three seeds; ties go to the lower index.
  - **Confirmation:** seeds 110–119 on S1's frozen test tape, paired with SIW. Pre-registered after this round.
  - **Third-party methods wait for the user's permission.** Official VariBAD and one method built for within-episode
    switches would break the standing rule that outside code is not executed. Otherwise they are reimplemented, as
    HDPO was in R7.
- **S5 pre-registration** (confirmatory; `scripts/s5_fresh_panel.py`). R12's frozen censored newsvendor on series no
  experiment has scored (L10: R12's panels had all been used at 0.7, and its hypothesis came from R10's Rossmann trend).
  - **Panels** (`results/s5/panels.json`, built before any cost was computed):
    - m5_fresh_items: 300 'mid' + 300 'low' item × store series, R5's eligibility. Seed 3, sampled outside R4's
      calibration items, R5's 600 and every item × state that R9 sampled. 1,594–1,941 days.
    - m5_fresh_item_state: 600 item × state aggregates, R9's eligibility. Seed 4, sampled outside R9's 600 and
      containing none of R4's or R5's series. 265–1,941 days.
    - No overlap with any earlier panel (checked). The M5 store × department aggregates of R9 contain every item; no
      M5 series is independent of everything seen, and the fresh panels avoid every scored series and every scored
      aggregate of the same item and state.
  - **Unchanged from R12** (r12_high_service.py's own functions, with only the loader and output folder pointed at
    S5):
    - ours (R9's v2, K = 4, the stakes rule, α ∈ {0.1, …, 0.9});
    - the ablations at 0.95 (K = 1, averaging, MAP);
    - the 66 baseline variants;
    - critical ratios 0.7, 0.9, 0.95;
    - the temporal protocol (primary), R8b (secondary) and hindsight (reported);
    - bootstrap over series.
  - **Predictions** (temporal protocol, ours = K = 4 with the stakes rule; "beats" means the 95% interval's lower bound
    > 0):
    - **S5-1 (primary).** m5_fresh_items, cr 0.95: ours beats the best baseline.
    - **S5-2.** m5_fresh_item_state, cr 0.95: ours beats the best baseline.
    - **S5-3.** On both fresh panels, ours' lead over the best baseline is larger at 0.95 than at 0.7.
    - **S5-4 (regimes).** m5_fresh_items, cr 0.95: K = 4 beats K = 1.
    - **S5-5 (rule).** On both fresh panels at 0.95, stakes is non-inferior to averaging (lower bound > −1%) and beats
      MAP.
  - **Expectation, written now from R12's M5 results** (not from the fresh panels):
    - S5-1 likely: +11.5% [+5.5, +16.5] on R12's items.
    - S5-2 likely but narrower: +3.6% [+1.6, +5.2].
    - S5-3 likely: −0.2% and +0.3% at 0.7.
    - S5-4 uncertain, more likely not met: +0.8% [−0.7, +2.2] and +0.9% [−0.3, +2.0] on R12's M5 panels (limitation
      L3).
    - S5-5 likely.
  - **Reported without prediction:** every comparison at 0.7 and 0.9; R8b and hindsight; series-better counts;
    averaging against the best baseline.
  - **Checks before any run:** R12's checks (no look-ahead; only sales seen) for ours (each rule) and the baselines, on
    12 random series of each fresh panel at 0.95 (`--check`). All passed on both panels, before any cost was computed.
  - **Compute:** 60 runs of ours and 6 baseline jobs, about 30–60 CPU-hours (`configs/lanes/s5_cpu.txt`).
- **S9 plan (descriptive, no prediction).** Time per decision of SIW and the fixed rules with the real libraries (both
  robots, batches of 1 and 100), the newsvendor method's time and memory per series (100 and 1,000 series,
  extrapolated to 50,000), and the GPU speed-up per job on each GPU type (`scripts/s9_runtime.py`,
  `scripts/gpu_bench.py`).
- **Not yet.** S3, S4, S6, S7, S8 and S10 are designed (`docs/s_experiments.md`). Each gets its own entry before any
  of its runs.

## 2026-11-23 — Engineering note: the user runs every job on the grid; the tooling is reorganized accordingly (no design change)

- **Who runs what.** The user runs every job on the CBS grid. Claude does not connect to it: it prepares the code, the
  job lists and the commands, and analyses the results the user exports.
- **Earlier contact.** The one connection attempt made earlier (a key-based login test, refused before any
  command ran) was the only contact.
- **Tooling** (`cluster/README.md`):
  - The Mac-side dispatcher and its shared-connection settings are removed.
  - `cluster/upload.sh` (one rsync; the password is typed once) and `cluster/download.sh` (checksums verified,
    nothing overwritten) run on the Mac.
  - The helper scripts run on CBS from inside a code snapshot. `launch.sh` and `verify_env.sh` run on the GPU node
    itself.
- **Job lists.** S2's development list is split by robot (`s2_dev_ant_gpu.txt`, `s2_dev_cheetah_gpu.txt`, 90 runs
  each), because one list must be run by one runner only. The runs themselves are unchanged.
- **Access.** The user, a CBS student, may use the grid for this project.

## 2026-11-24 — S1–S10 as one unattended cluster run: every confirmation, selection rule and prediction fixed before any S run; VariBAD added

- **Why.**
  - The user will upload once, start everything on the CBS grid with one command, and retrieve the results when it
    ends, with no check in between.
  - So every choice a development round used to inform by hand is now a rule fixed here, and every confirmation is
    pre-registered now, before any S run (development or confirmation).
  - Runbook: `cluster/README.md`. Job lists: `configs/lanes/S_gpu.txt` (793 jobs) and `S_cpu.txt` (277), from
    `scripts/make_s_jobs.py`.
  - Grading runs at the end with whatever finished (`scripts/s_final_report.py`). A failed job is retried once, then
    reported; it never blocks a grade.
- **VariBAD, at the user's request (2026-11-24).**
  - What: a faithful reimplementation of the authors' code (`agents/varibad_ppo.py`; github.com/lmzintgraf/varibad,
    MIT), read for this and never run, as R7 did for HDPO.
  - Settings: theirs for each robot (HalfCheetah and Ant configs), their budget of 1e8 frames, no tuning.
  - Differences that our tasks force, stated in the module:
    - the encoder's reward input and the decoder's target are the observed signal;
    - the buffer holds 4M transitions;
    - the task switches within the episode.
  - Tests: on a toy task whose direction only the reward reveals, it comes within 25% of the expert that is told the
    direction (`tests/test_varibad_ppo.py`).
  - **Reproduction check (S2-R):** on its own benchmark (HalfCheetah-Dir, two 200-step rollouts per task, the reward
    observed), seeds 0–2, VariBAD's second-rollout return must reach 80% of an expert's that is told the direction,
    trained alike. If the check fails, VariBAD's results on our worlds are reported as a failed reproduction, not as
    VariBAD.
  - A method built for within-episode switches is not added: no published one could be confirmed with code that runs
    on our stack. Our VariBAD-style agent already decodes within a window and takes its KL to the previous posterior,
    which is that idea in spirit, and is described as ours.
- **S1 confirmation** (`configs/s1/s1_confirm.yaml`; seeds 110–119; fresh tapes 80301 and 90301, never used).
  - **Selection rule** (`--part select`, run when every development scoring job has finished):
    - per robot, the training-filter warm-up (v1, v2) whose libraries reach the higher mean easy-world oracle return
      over development seeds 0–2; ties go to v1;
    - if that mean is below 60% of the labelled libraries' easy-world oracle (A5: 3,319; A2: 2,395), filter-free
      training has failed on that robot. The confirmation then trains with the exact filter ("exact"; training only)
      and still scores without privileges; this is disclosed.
  - **Reference rules on the same tape:**
    - the same libraries with the exact filter, formula stakes and true matching;
    - A1/A2's method: labelled libraries, exact filter, formula stakes (`--part labelled`).
  - **Learners on the same tape:** A5/A1/A2's learners (rescored), S2's tuned learners, and VariBAD.
  - **Predictions** (paired over seeds, 95% t-intervals; hard worlds):
    - **S1-1:** privilege-free SIW beats the best end-to-end learner (highest mean); the lower bound > 0. One test
      per robot.
    - **S1-2:** privilege-free SIW beats MAP and averaging over the same libraries and the same fitted filter (both
      lower bounds > 0). One test per robot.
  - **Reported:** what the privileges are worth; the easy worlds; the fitted filters; the estimated stakes; held-out
    likelihood over R.
- **S2 confirmation** (seeds 110–119, S1's frozen test tape).
  - **Configurations:** each family uses the configuration chosen by the development rule of 2026-11-23
    (`selected.json`).
  - **Worlds:** HalfCheetah hard and A1's literature protocol; Ant hard and easy. Recurrent agents on HalfCheetah also
    at 3× budget. VariBAD on every confirmation world.
  - **Predictions** (SIW = A1/A2's method on the same tape):
    - **S2-1** (each robot, hard): SIW beats the best tuned learner, VariBAD included (lower bound > 0).
    - **S2-2** (HalfCheetah lit, Ant easy): no tuned learner beats SIW (every interval of SIW minus a learner reaches
      0 or above).
  - **Reported:** tuned against the previous setting (c0 in development); SAC against TD3; the 3× budget; the
    reproduction check.
- **S3** (`configs/s3/s3_protocol.yaml`, frozen now; no development round; seeds 110–119).
  - **Worlds:** actuator reversal, friction × 0.2, hidden target speed (1.5 or 4.0 m/s, signal noise 1).
  - **Design:** X3's labelled libraries and A5's learner budget.
  - **Filters:** a learned dynamics filter (rev, fric) or the exact one (vel).
  - **Rules:** κ chosen by development return; equal stakes.
  - **Predictions** (the theory's):
    - **S3-rev-1:** averaging stays trapped below 25% of the oracle, and SIW beats averaging (lower bound > 0).
    - **S3-rev-2:** SIW reaches 80% of the oracle.
    - **S3-fric:** SIW is not worse than averaging by more than 3% of the oracle (lower bound > −3% of the oracle).
    - **S3-vel:** the best learner does not beat SIW (the upper bound of SIW minus it ≥ 0).
- **S6** (`scripts/s6_ml_baselines.py`; the 2026-11-23 design, now frozen).
  - **Methods and variants:**
    - LightGBM with a censored pinball loss (3 variants);
    - an LSTM with a censored Gaussian likelihood (2 variants);
    - Chronos zero-shot (amazon/chronos-t5-small, 100 samples; recorded as unavailable if it cannot be installed).
  - **Protocol:** R12's closed loop and temporal protocol, on S5's two fresh panels (the test) and R12's five
    (reported). They pool series; ours does not. This is stated.
  - **Checks:** no look-ahead, and only sales seen (both pass for the LightGBM loop).
  - **Predictions** (cr 0.95, temporal, bootstrap over series):
    - **S6-1:** on m5_fresh_items, ours beats the best ML baseline.
    - **S6-2:** on m5_fresh_item_state, ours beats the best ML baseline.
    - **S6-3:** on both fresh panels, ours beats the best of all baselines, classical and ML.
- **S7** (`scripts/s7_regimes_on_forecaster.py`).
  - **Choice rule:** the S6 method and variant with the lowest total first-half cost on m5_fresh_items at 0.95 (first
    halves only).
  - **Method:** its median is the level, with K-regime residual libraries and the stakes rule, K = 1 and 4.
  - **Predictions** (m5_fresh_items, 0.95):
    - **S7-1:** K = 4 beats K = 1.
    - **S7-2:** K = 4 beats the forecaster's own quantile.
- **S8** (`scripts/s8_explanations.py`; descriptive apart from S8-1).
  - **Measures:**
    - deletion ratios (named over random) and the stability of the named cases on consecutive days, for our orders
      on both fresh panels;
    - the same for LightGBM explained by TreeSHAP;
    - case deletion in SIW against gradient × input in the belief network (HalfCheetah, A5's models).
  - **S8-1:** the median deletion ratio of our orders is at least 5 on both fresh panels.
  - A practitioner study is not included (ethics approval).
- **S9:** as planned (runtime; the GPU benchmark on the cluster's GPUs).
- **S10** (`scripts/s10_rerun.py`): the cluster's clean copy reruns:
  - R12's Rossmann 0.95 cell (ours at α 0.3 and KM-SAA): each panel total must be within 0.1% of the stored one.
    The largest per-series difference and the share of identical series are reported. Our EM is fitted in one batch
    over the series, so floating-point differences between CPUs can move single series; a five-series check on the
    laptop showed the batch matters (up to 3.3% on a series), while KM-SAA matched exactly;
  - A2's hard-world rules for seeds 110–111: the drift is reported (another CPU; no tolerance claimed).
- **S4** (the separation theorem) is analysis, not a cluster run.
- **Tests** before this entry:
  - every new module has unit tests; the full suite passes (61 tests);
  - every experiment's chain ran end to end at smoke scale;
  - the robot pipeline ran as one local job graph, development to confirmation to grading: 167 jobs, none failed
    (results/*_smoke, not committed);
  - the one-command launch was rehearsed against a local copy of the CBS layout with stand-in GPUs: upload, node
    probe, runners pinned by UUID, the finishing step, the export with checksums, and the download.
- **Engineering found by those rehearsals and fixed before this entry:**
  - HalfCheetah's S2-2 lacked a SIW reference in A1's literature world (the labelled reference now also runs there);
  - the launch script used bash-4 features and a fragile heredoc;
  - S10's per-series tolerance was too strict for a batched EM on another CPU (now panel totals within 0.1%, see
    above).
