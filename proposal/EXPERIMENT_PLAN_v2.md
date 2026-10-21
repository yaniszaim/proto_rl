# Experiment plan v2: regime-aware prototype policies (single KDD 2027 paper)

> **20 October 2026:** the current plan is `experiment_plan.pdf`, which uses the same experiments renamed A0–E3 and a compressed schedule (draft by 22 December). This file remains the detailed technical reference: hypotheses H1–H16, settings and protocol.

Prepared 14 October 2026. This plan follows the updated proposal (`regime_prototype_proposal_v2.pdf`) and replaces `EXPERIMENT_PLAN.md`, which was written for the original framing. Apart from the exploratory checks in `brainstorm_checks/`, nothing here has been run yet. All thresholds are stated before the experiments, so that results can confirm or refute them.

## 0. The goal, broken into sub-problems

**Paper goal:** an interpretable agent that (1) infers the regime from data, (2) acts through an exact combination of real reference cases, and (3) performs close to the Bayes-optimal agent.

| # | Sub-problem | Question it answers | Experiments |
|---|---|---|---|
| S1 | A measuring stick | Can we compute the Bayes-optimal agent, so that "close to Bayes" is measurable? | I1 |
| S2 | Why the obvious design fails | When and why does averaging regime libraries by the belief fail? | I2, I3 |
| S3 | A rule that works | Does SIW fix both failures when the libraries are ideal? | I2 |
| S4 | Learning the libraries | Can RL learn reference actions (and stakes) that work with SIW? | I4, M1, M2 |
| S5 | Staying interpretable | Are explanations exact *and* faithful? | M3 |
| S6 | Regimes from data | Does performance survive learned regimes, and can regimes be chosen for decisions? | M4, M5 |
| S7 | Beyond one toy system | Does the pattern hold in another environment family? | M6 |
| S8 | The application | Does it help in hedging, simulated and real? | I5, L1, L2, L3 |
| S9 | Credibility | Is it robust, confirmed on fresh seeds, and reproducible? | L4, L5 |
| S10 | The paper | Is everything assembled for KDD? | L6 |

### At a glance

| Phase | Dates | Experiments | Ends with |
|---|---|---|---|
| Immediate | 14 Oct – 3 Nov | I0 infrastructure, I1 benchmarks + exact references, I2 mechanism study, I3 theory, I4 learning check, I5 empirical reanalysis | Gate G1 (3 Nov) |
| Mid-term | 4 Nov – 15 Dec | M1 SIW with learned libraries, M2 baselines, M3 faithfulness, M4 learned regimes, M5 regimes chosen for decisions, M6 inventory | Checkpoint C1 (17 Nov), Gate G2 (15 Dec) |
| Long-term | 16 Dec – ~1 Feb | L1 volatility-regime hedging, L2 liquidity-regime hedging, L3 real option panel, L4 ablations, L5 confirmation, L6 writing | Gate G3 (15 Jan), submission |

Week calendar (holidays fall in week 11):

| Week | Dates | Week | Dates | Week | Dates | Week | Dates |
|---|---|---|---|---|---|---|---|
| 1 | 14–20 Oct | 5 | 11–17 Nov | 9 | 9–15 Dec | 13 | 6–12 Jan |
| 2 | 21–27 Oct | 6 | 18–24 Nov | 10 | 16–22 Dec | 14 | 13–19 Jan |
| 3 | 28 Oct – 3 Nov | 7 | 25 Nov – 1 Dec | 11 | 23–29 Dec (holiday) | 15 | 20–26 Jan |
| 4 | 4–10 Nov | 8 | 2–8 Dec | 12 | 30 Dec – 5 Jan | 16 | 27 Jan – 2 Feb |

Priority labels used below:
- **Must:** the paper fails without it.
- **Should:** expected for KDD; can be reduced if late.
- **Could:** cut first.

## 1. What we need before starting

**Software.** Python 3.12, PyTorch, NumPy/SciPy, pytest, matplotlib, and a YAML config per run. A minimal TD3 written from the reference implementation (Fujimoto et al.), so that every actor shares the same critic, replay buffer, target networks and logging. A recurrent baseline (GRU actor-critic with sequence replay), following the recurrent model-free baselines of Ni et al. (ICML 2022). The existing PyTorch Deep Hedging/ProtoHedge code (`~/deephedging`) for the hedging experiments.

**Code layout** (inside this repo):
```text
src/protorl/
  envs/        switching LQ cells, inventory, nuisance-regime env, hedging simulators
  references/  regime-known oracle (coupled Riccati), constrained DP, belief-grid DP
  filters/     exact HMM filter, fitted switching models (supervised, EM)
  actors/      prototype banks; rules: averaging, stakes, QMDP, MAP, Thompson, SIW, belief-space prototypes;
               MLP, RNN, ProtoSAC-style global prototype actor, neural gate
  algos/       td3, recurrent td3, policy evaluation
  eval/        scenario tapes, metrics, paired bootstrap, figure scripts
configs/  scripts/  tests/  results/   (results/ holds manifests, per-episode outputs, figures)
```
Port `brainstorm_checks/` into `references/` and `actors/` first; the tests must reproduce its saved numbers.

**Compute.** The linear-system experiments are small: one 200k-step TD3 run with small networks should take about 10–20 CPU-minutes. Measure this in week 2 and update the estimates below. Total for the plan is roughly 400–500 CPU-hours, about 50–65 wall-clock hours on 8 laptop cores spread over the weeks. Use modest cloud for the hedging runs (L1–L3) and the confirmation runs (L5).

**Data.** WRDS OptionMetrics + CRSP for the ten tickers, plus the corrected episode builder. The panel used in the empirical paper covers 2005–2024.

**ProtoSAC-style baseline.** No public ProtoSAC code was found. Re-implement it from the paper description: a global prototype library with per-prototype Gaussian (or deterministic) action heads, given (s, b) as input. The PW-Net and Shared-PW-Net code is public and can serve as a reference.

**Reuse before writing.** Check public code before implementing:
- the recurrent model-free RL code released with Ni et al. (ICML 2022), for the recurrent baseline;
- PW-Net and Shared-PW-Net, for prototype-actor details;
- the existing ProtoHedge/Deep Hedging pipeline, for everything in L1–L3.

Writing a recurrent TD3 from scratch is the largest avoidable time sink.

**Experiment tracking.** For every run, save the resolved config, the git commit, the seeds, per-episode costs and a manifest, in plain CSV/JSON. Each figure should be regenerated by one script.

**People and cadence.** A weekly results log; a supervisor update every two weeks, plus one at each gate; a decision log recording every frozen choice (parameters, λ, seeds) before the runs that test it.

## 2. Shared definitions (fixed in week 1)

**Information conditions** (what the actor may use at decision time; never future information):
- **Z** — the true regime (oracle, used only for references and pipeline checks).
- **B** — the exact belief from the true model.
- **B̂-S** — the belief from an HMM fitted with regime labels.
- **B̂-U** — the belief from an HMM fitted without labels.
- **H** — the history of states and executed actions: the same observations the filter uses (recurrent baseline). Rewards are excluded; in unequal-stakes cells they would reveal the regime, giving the recurrent baseline more information than the filter.

The filter always uses the action actually executed, after clipping and exploration noise.

**Combination rules** (all keep a = Σᵢ cᵢ μᵢ(s), except the neural and belief-space actors):
- AVG: cᵢ = bᵢ.
- STK: cᵢ ∝ bᵢ hᵢ(s).
- QMDP: argmax of Σᵢ bᵢ Qᵢ.
- MAP: the most likely regime.
- TS: a regime sampled from b.
- SIW: argmax over c ∈ Δ of −Σᵢ bᵢ hᵢ ‖a(c) − μᵢ‖² + λ I(z; s′ | s, b, a(c)).
- G-BEL: a single library in (s, b) space.

**Metrics** (computed on pre-generated evaluation tapes shared by all methods: initial states, regime paths and noise):
- J: expected discounted cost (lower is better).
- REC: relative excess cost over Bayes, (J − J_Bayes)/J_Bayes. The primary metric.
- Gap closed: (J_AVG − J)/(J_AVG − J_Bayes).
- Bank fidelity: the REC of the policy that uses library μ_z when the regime z is known, relative to the regime-known oracle from I1. Per-library values use the cost accumulated while z = i.
- Attribution: reconstruction error and the effective number of prototypes, exp(entropy of the weights).
- Detector quality: Brier score, calibration, detection delay (first time the new regime's probability exceeds 0.8 for two consecutive steps).

**Implementation conventions:**
- **Prototype states:** k-means medoids of standardized warm-up states, shared by all regimes; each regime has its own actions uᵢₖ. If the state distribution clearly differs by regime, extract per regime with belief-weighted k-means. True labels may be used only in condition Z.
- **Stakes:** hᵢₖ = −∂²Q(pᵢₖ, eᵢ, a)/∂a² at a = uᵢₖ, where eᵢ is the one-hot belief on regime i and Q is the belief-conditioned critic. In the linear cells the exact value kᵢ = hᵢgᵢ² + ρ is available for checks.
- **Information weight:** λ has units of cost per nat, so it does not transfer across environments as a constant. I2 tests two forms:
  1. the constant λ used in the proposal;
  2. a dimensionless form λ(s, b) = κ · Σᵢ bᵢhᵢ(s) · maxᵢⱼ‖μᵢ(s) − μⱼ(s)‖², which scales the bonus by the stakes of choosing between libraries and vanishes when they agree.

  Keep whichever transfers better to held-out cells, then freeze it.

**Threshold.** "Near-Bayes" means REC ≤ 10%, the threshold stated in the proposal.

**Statistics.** Development seeds 0–9; confirmation seeds 1000–1019, never touched before L5. Paired comparisons on shared tapes; 95% bootstrap intervals over training seeds; every run reported, including failures. A training replicate includes its own prototype extraction and its own fitted detector.

## 3. Immediate goals (14 Oct – 3 Nov): build the measuring stick and confirm the mechanism

### I0. Infrastructure and protocol — Must, week 1

- **Goal:** a small, tested code base and fixed definitions, so that every later comparison is matched and reproducible.
- **Why it matters:** every claim in the paper is a comparison. The moving-prototype project showed that unmatched training, budgets or checkpoints create false effects.
- **Steps:**
  1. Create the package and port `brainstorm_checks/`.
  2. Implement scenario tapes, configs and seed management.
  3. Enforce the information contract in code: the actor receives only (s, b); the regime label exists only in condition Z.
- **Tests:**
  - the filter matches brute-force enumeration of regime paths;
  - Σ cᵢ wᵢₖ uᵢₖ reproduces the actor output to 1e-6, and actions stay inside the bounds;
  - SIW with λ = 0, or with an action-independent likelihood, equals STK;
  - AVG with one regime equals a single library;
  - the MAP tie rule is deterministic;
  - one command reproduces Table 1 of the proposal.
- **Done when:** all tests pass and Table 1 regenerates.

### I1. Benchmark suite with exact references — Must, weeks 1–2

- **Goal:** environments in which both the regime-known optimum and the Bayes-optimal hidden-regime policy can be computed, covering every combination of the mechanisms.
- **Why it matters:** "performs close to the Bayes-optimal agent" is measurable only if the Bayes agent is known. This is also what separates our evaluation from ProtoSAC's, which reports returns against SAC.
- **What we want to show:**
  - the references are accurate: Bayes values change by less than 0.5% when every grid dimension is doubled, and the oracle matches the constrained DP within Monte Carlo error;
  - in every cell, regime uncertainty matters but the task is not hopeless.
- **Design.** A scalar two-regime jump-linear system:
  - dynamics xₜ₊₁ = A xₜ + g_{zₜ} aₜ + d_{zₜ} + σ εₜ, with cost h_{zₜ} x²ₜ₊₁ + ρ a²ₜ;
  - parameters a ∈ [−1, 1], A = 0.92, ρ = 0.05, T = [[0.98, 0.02], [0.02, 0.98]], H = 200, γ = 0.99.

  Two conventions keep the cells meaningful:
  - **Observation:** the regime is observed only through the state transitions, both in the agent's filter and in the Bayes reference. Per-step costs are a training signal, not an observation; otherwise an unequal cost weight would reveal the regime exactly through the reward.
  - **Stakes:** a regime's stakes are its action curvature kᵢ = hᵢgᵢ² + ρ. Set hᵢ to reach the target stakes ratio.

  The 2 × 2 × 2 factorial (starting values, before calibration):

  | Factor | Level 1 | Level 2 |
  |---|---|---|
  | Identification | action-dependent: regimes differ in gain, d = 0 | exogenous: regimes differ in drift d, common gain g = 0.35; the likelihood ratio does not depend on a |
  | Direction | same sign: g = (0.35, 0.20), or d = (0.1, 0.3) | opposite sign: g = (0.35, −0.35), or d = (0.2, −0.2) |
  | Stakes | equal: k₁ = k₀ | unequal: k₁ = 4k₀ |

  The regimes must differ in every cell; two regimes with identical dynamics and stakes are only a negative control.

  Keep the proposal's E1-A (g = (0.35, −0.20), σ = 0.3) and E1-M (g = (0.35, 0.15)) as extra cells, for continuity with Table 1. Add E0, the analytic one-step benchmark.
- **Calibration rule** (fix it before comparing any methods). For each cell, choose σ (and δ) so that:
  - the Bayes-versus-oracle gap is 10–40% of the oracle cost;
  - the Bayes filter's mean detection delay after a switch is 3–15 steps.

  If a cell cannot meet these targets, record it and keep it as a boundary case rather than forcing it.
- **References:**
  - **Regime-known oracle:** an affine coupled-Riccati recursion, clipped to the action bounds, validated against the constrained 2-D DP.
  - **Bayes reference:** a belief-grid DP over (x, b, t) with Gauss–Hermite quadrature, plus a convergence study; its greedy policy is evaluated on the tapes.
- **Output:** benchmark table (parameters and the oracle, Bayes and no-control costs per cell); convergence plots for the appendix.

### I2. Mechanism study with frozen ideal libraries — Must, weeks 2–3

- **Goal:** test the paper's central explanation, which combination rule works under which information structure, with no learning noise.
- **Why it matters:** this is Section 3 of the paper and the justification for SIW. The libraries are frozen at the regime-optimal controllers, so any difference between rules comes from the combination rule alone.
- **Predictions** (stated now; REC is measured against Bayes):

  | Cell type | Prediction |
  |---|---|
  | Exogenous, equal stakes | AVG ≈ STK ≈ QMDP ≈ SIW, all within 5%; MAP worse |
  | Exogenous, unequal stakes | STK = SIW beat AVG; MAP worst |
  | Action-dependent, opposite direction | AVG stalls (REC > 50%). STK and QMDP stall with equal stakes, where they equal AVG; with unequal stakes they may partly escape, because leaning toward the high-stakes regime produces an informative action. MAP and SIW within 10%. TS escapes, but less efficiently (about 20% in the checks) |
  | Action-dependent, same direction | every rule within about 5% |
  | All cells | SIW within 10% of Bayes with one λ chosen on development cells only |

- **λ protocol (avoids tuning on the test cells):**
  1. The development cells are the proposal's E1-S, E1-A and E1-M.
  2. Grid λ ∈ {0, 0.05, 0.1, 0.2, 0.5, 1, 2}.
  3. Choose the λ with the smallest worst-case REC on the development cells, freeze it, and evaluate on the eight factorial cells.
  4. Repeat steps 2–3 for the dimensionless κ (Section 2), and keep the form with the better held-out results.
  5. Report the full λ and κ curves.
- **Extra sweeps:** persistence Tᵢᵢ ∈ {0.9, 0.95, 0.98, 0.995}; noise ×{0.5, 1, 2}; perturbed starting beliefs.
- **Success:** the predictions hold in at least 7 of 8 cells, and SIW has REC ≤ 10% everywhere.
- **If it fails:** stop and revise the explanation before any learning; a failed prediction means the mechanism story is incomplete.
- **Output:** Figure 2 (heatmap of REC, rule × cell); a table of predictions against outcomes.

### I3. Theory: propositions and proofs — Must, weeks 1–3 (in parallel)

- **Goal:** short, correct statements that explain the I2 pattern.
- **Why it matters:** reviewers and supervisors expect a clear "why", not only numbers.
- **What we want to prove:**
  - **P1 (stakes).** For one-step costs hᵢ‖a − μᵢ‖², the Bayes action is Σ bᵢhᵢμᵢ / Σ bᵢhᵢ, and SIW with λ = 0 returns it. State the scope: with matrix-valued stakes the Bayes action can leave the hull of the library outputs (keep the counterexample from the review).
  - **P2 (exact turn-off).** With mirror-image gains and libraries, a symmetric T and b₀ = (½, ½), averaging outputs a ≡ 0 and the belief stays at (½, ½), so the cost equals the uncontrolled cost. More generally, in this mirror-symmetric problem any rule that treats the regimes symmetrically (unchanged when the regimes are relabeled) gives equal weights at b = ½, and therefore a = 0. This covers AVG, STK and QMDP. Escaping requires breaking the symmetry, as MAP's tie rule and SIW's argmax do.
  - **P3 (lower bound).** Any rule linear in the belief errs by at least ½|a*(½) − ½(a*(0) + a*(1))| at some belief in {0, ½, 1}. Instantiate it with the DP solutions from I1.
  - **P4 (exogenous reduction).** If the likelihood ratio does not depend on a, then I is constant in a and SIW equals STK for every λ.
  - **P5 (optional).** Near b = ½, a belief-linear rule gains information at rate O((b − ½)²) per step, while MAP gains Θ(1). This would explain the slow identification from perturbed starts. Prove it only if time allows.
- **Output:** Section 3 text and appendix proofs.

### I4. Learning check: TD3 with regime-known prototype libraries — Must, weeks 2–3

- **Goal:** confirm that TD3 learns good reference actions when the regime is given (condition Z), before uncertainty is added.
- **Why it matters:** if training fails, later failures would be wrongly blamed on the combination rule. Isolating the learning machinery prevents that.
- **What we want to show:**
  - per-regime libraries with Kᵢ ∈ {4, 8, 16} reach REC ≤ 5% relative to the regime-known oracle;
  - an MLP actor reaches ≤ 3%;
  - learned reference actions resemble the oracle controller at the prototype states.
- **Setup:**
  - **TD3:** twin 2×128 critics, actor update every 2 steps, target smoothing 0.2/0.5, exploration noise 0.1, batch 256, learning rate 3e-4, 200k steps including a 10k warm-up.
  - **Prototypes:** k-means medoids of standardized warm-up states for each regime (labels are allowed here because this is condition Z).
  - **Actor:** temperature τ ∈ {0.1, 0.25, 0.5}; bounded actions.
  - **Runs:** the four action-dependent cells, 5 seeds.
- **Success:** REC ≤ 5% for Kᵢ = 8 in all four cells.
- **If it fails:** tune τ, K and the learning rate, and check prototype coverage. Do not start Phase 2 until this passes.
- **Output:** appendix table and a frozen training recipe for M1–M2.

### I5. Regime-conditional reanalysis of the empirical hedging panel — Should, week 3 (2–3 days)

- **Goal:** early real-data evidence on whether ProtoHedge's advantage depends on the market regime.
- **Why it matters:** it motivates the finance experiments and tells us early whether the real-data story is promising.
- **Hypothesis:** paired ProtoHedge-minus-Deep-Hedging differences vary across causal volatility regimes.
- **Setup:**
  - fit a 2–3 state Gaussian HMM on training-period returns and realized volatility (up to 2018);
  - give each test episode (2022–2024) its filtered regime at inception;
  - estimate regime-conditional paired differences with the existing circular-block bootstrap (block length 20), plus a heterogeneity test;
  - write down the regime definition before looking at the results.
- **Decision:**
  - clear heterogeneity strengthens the finance motivation;
  - a null result means the finance section should lean on L1–L2.
- **Output:** motivation figure.

### Gate G1 — 3 November

| Condition | Source |
|---|---|
| References converged and calibrated | I1 |
| Predictions hold in ≥ 7/8 cells; SIW REC ≤ 10% everywhere | I2 |
| TD3 prototype libraries within 5% of the oracle with known regimes | I4 |

- **If I2 fails:** revise the mechanism story with the supervisors. The paper may become an analysis paper.
- **If I4 fails:** fix training first.
- **Bring to supervisors:** Figure 2, the benchmark table, and drafts of P1–P4.

## 4. Mid-term goals (4 Nov – 15 Dec): learn the agent and learn the regimes

### M1. SIW in the loop: learned libraries under exact beliefs — Must, weeks 4–6

- **Goal:** show that RL-trained libraries combined with SIW reach near-Bayes performance when the regime is hidden and the belief is exact (condition B).
- **Why it matters:** this is the main claim, an agent that learns its own reference actions and still performs close to Bayes. It moves from the ideal libraries of I2 to learned ones.
- **What we want to show:**
  - **H1:** an SIW-trained agent has REC ≤ 10% in every key cell: the four action-dependent cells, the two exogenous unequal-stakes cells, and E1-A. The upper end of the 95% interval should be at most 15%.
  - **H2:** an averaging-trained agent still fails (REC > 30%) in the action-dependent, opposite-direction cells. It can escape only partly, by distorting its libraries.
  - **H3:** a MAP-trained agent loses clearly to SIW in the exogenous unequal-stakes cells.
- **Setup:**
  - Same prototype states (shared across regimes, Section 2) and Kᵢ = 8 for all three rules.
  - The actor gradient flows through a = Σᵢ cᵢ* μᵢ(s), holding c* fixed during each update.
  - TD3 target actions use the same rule, computed in batch, so the critic evaluates the policy actually deployed.
  - c* is found by grid search over the simplex (65 points for two regimes), with the information term by Gauss–Hermite quadrature.
  - Stakes hᵢₖ:
    - first choice: read them from the critic's curvature (Section 2), refreshing every 5k steps;
    - only if that is unstable: learn them through a soft-argmax relaxation.
  - λ is frozen from I2; report its sensitivity.
  - 10 development seeds, 200k steps.
- **Checkpoint C1 (17 November)** (the proposal's mid-November gate): the first runs reproduce the Table 1 pattern with learned libraries.
- **If H1 fails:** diagnose in this order:
  1. replace the estimated stakes with exact stakes (ablation);
  2. replace the hard argmax with soft-argmax;
  3. rescale λ.

  If it still fails by 1 December, report the gap honestly and consider a MAP-plus-stakes hybrid.
- **Output:** Table 2 (main result, SIW rows).

### M2. Baselines under matched budgets — Must, weeks 5–7

- **Goal:** compare against neural and interpretable alternatives with the same information and the same budgets.
- **Why it matters:** reviewers will ask "why not an MLP or an RNN?" and "why not ProtoSAC given the belief?". The claim is near-Bayes performance with exact attribution, not beating every black box.
- **What we want to show:**
  - **H4:** the SIW prototype agent's REC is within 5 points of the best neural baseline in every cell. The neural baselines are an MLP on (s, b) and a GRU on the raw history.
  - **H5:** at equal total K, the SIW prototype agent beats the ProtoSAC-style global prototype actor on (s, b) in the action-dependent cells, or matches it while giving regime-structured explanations. Report the result either way.
  - **H6:** a neural gate over the library outputs may match SIW's performance, but its weights have no decision-theoretic meaning. Report that interpretability difference.
- **Matched across methods:** interactions (200k), at most 6 hyperparameter configurations each, 10 development seeds, the same critic architecture. Report parameter counts and inference time.
- **ProtoSAC-style actor:** K = 16 prototypes (the same total as SIW's 2 × 8), extracted by k-means on standardized (s, b) warm-up pairs, each with its own action head, trained with the same TD3 setup.
- **Recurrent baseline:** use the public code from Ni et al. if it runs with our environments; it receives the same state/action history as the filter, without rewards.
- **Output:**
  - baseline rows of Table 2;
  - Figure 3 (learning curves with seed bands).

### M3. Faithful interpretability — Must, weeks 6–7

- **Goal:** show that explanations are exact and also faithful.
- **Why it matters:** "acts through an exact combination of real reference cases" is the interpretability claim, and reviewers will ask whether the cases mean anything.
- **What we want to show:**
  - **H7:** attribution is exact; the reconstruction error is below 1e-6 for every prototype agent.
  - **H8:** SIW-trained libraries stay faithful to their regime (fidelity REC ≤ 10% with regime i known), while averaging-trained libraries distort, because averaging needs distorted libraries to gather information. This links performance and interpretability.
  - **H9:** explanations are compact; the effective number of prototypes per decision is at most 3.
- **Output:**
  - Figure 4: fidelity against performance for each rule.
  - Figure 5: an explanation trace around a regime switch, showing the true regime, belief b, decision weights c, the contributions of the top prototypes, and when the information term was active.

### M4. Inferring regimes from data — Must, weeks 6–8

- **Goal:** replace the exact belief with a filter learned from data.
- **Why it matters:** the vision says "infers the regime from data", and the advisor asked explicitly for regime detection, with or without labels.
- **What we want to show:**
  - **H10:** with an HMM fitted with labels (B̂-S), SIW agents keep at least 90% of the gap closed under exact beliefs.
  - **H11:** with an HMM fitted without labels (B̂-U, EM, with R known), they keep at least 80%, and EM recovers the parameters in at least 4 of 5 initializations.
  - **Scope:** the gap-closed ratio is evaluated only in cells where averaging has REC > 20%. Elsewhere the gap is near zero and the ratio is unstable, so report REC instead.
- **Setup:**
  - **Model:** a switching-regression HMM (per-regime dynamics coefficients and noise variance, plus the transition matrix), fitted on trajectories from an exploratory policy. In the action-dependent cells the data must contain informative actions, so the exploration policy matters.
  - **Unsupervised fitting:** 5 EM initializations, chosen by held-out likelihood. Libraries are built from inferred regimes, never from labels. Regimes are aligned to libraries only on a calibration set, for reporting.
  - **Use:** the detector is frozen before agent training, and the information term uses the fitted model's likelihoods.
- **Measurements:**
  - Brier score, log loss and calibration;
  - detection delay and missed switches;
  - the agents' REC against the exact-model Bayes reference.
- **If EM fails:** report every failure, keep the supervised fit as the main result, and examine identifiability.
- **Output:** Table 3.

### M5. Choosing regimes for decisions — Must for KDD, weeks 7–9

- **Goal:** show that the number and definition of regimes should be chosen by the return of the resulting policy, not by likelihood alone.
- **Why it matters:** it answers the advisor's question "what constitutes a regime?" with a data-mining contribution: regimes are defined by what matters for decisions. This is the main KDD hook.
- **What we want to show:**
  - **H12:** with nuisance regimes (they differ only in noise level and need the same action), likelihood-based selection (held-out likelihood or BIC) keeps them as separate regimes. Return-based selection merges them, with equal or better return and smaller libraries, hence simpler explanations.
  - **H13:** when two control-relevant regimes are statistically close, likelihood-based selection may merge them, while return-based selection keeps them and earns more.
- **Environments:**
  - **E3:** four latent regimes, {gain +g, gain −g} × {low noise, high noise}.
  - **E3′:** opposite gains with high noise, with training data collected by a cautious exploratory policy. The likelihood gain from a second regime is then small, so likelihood-based selection may prefer one regime, while control needs two. Whether regimes can be discovered at all depends on the policy that collected the data.
- **Procedure:**
  1. Fit HMMs with R ∈ {1, 2, 3, 4}, including merged variants.
  2. For each R, build the libraries from the fitted model (the regime-optimal controllers of the fitted dynamics), and evaluate the SIW agent; this is fast. Then confirm only the selected R with a TD3 run.
  3. Select R by held-out likelihood and, separately, by validation return.
  4. Compare test return, library size and explanation complexity.
- **Output:**
  - Figure 6: likelihood and return as functions of R;
  - a table.

### M6. A second environment family with an exact reference: inventory — Should, weeks 8–9

- **Goal:** show that the mechanism and SIW are not artifacts of linear-quadratic control.
- **Why it matters:** one environment family is not enough for a general claim. Inventory is a classic operations-research problem with natural stakes asymmetry: stockouts cost more than holding.
- **What we want to show:**
  - **H14:** the regime is identified exogenously, because demand is observed whatever the order. SIW therefore reduces to STK, beats both AVG and MAP, and has REC ≤ 10%.
- **Setup:**
  - inventory I ∈ {0, …, 20};
  - Binomial demand regimes with p ∈ {0.2, 0.5};
  - shortage cost 4× the holding cost;
  - a Bayes reference by DP over (inventory, belief grid, time);
  - TD3 with a continuous, normalized order;
  - stakes from the critic's curvature. The expected cost is convex in the order, but it is not quadratic, so this also tests whether stakes estimated by curvature work outside the linear-quadratic case.
- **Output:** an extra column in Table 2, or the appendix.

### Gate G2 — 15 December

| Condition | Source |
|---|---|
| SIW REC ≤ 10% in every key cell with learned libraries; beats MAP where stakes differ | M1 (H1, H3) |
| Learned regimes keep most of the gain | M4 (H10, H11) |
| Return-based regime selection shows a benefit | M5 (H12 or H13) |

- **If H1 fails:** fall back to an analysis paper (I1–I3 plus M3) for UAI (late February) or RLC (early March).
- **If H1 holds but M4/M5 are weak:** a KDD paper is still possible with supervised regimes and a lighter regime-learning section. Decide together with the supervisors.
- **Bring to supervisors:** Tables 2–3 and Figures 3–6.

## 5. Long-term goals (16 Dec – ~1 Feb): finance, confirmation, and the paper

Plan slack for the holidays (24 December – 1 January).

### L1. Hedging simulator A: volatility regimes (exogenous identification) — Must, weeks 10 and 12

- **Goal:** bring the method into ProtoHedge's home domain, with a known regime process.
- **Why it matters:** it connects the paper to ProtoHedge and to KDD's application focus, and tests the stakes half of SIW in finance.
- **What we want to show:**
  - **H15:** regime-banked ProtoHedge with stakes weighting (which is what SIW reduces to here) improves OCE CVaR@50% and CVaR5 over global ProtoHedge and over averaged banks, and approaches Deep Hedging given the belief. MAP is worse during ambiguous periods.
- **Setup:**
  - **Market:** Markov-modulated GBM with two volatility regimes (for example σ ∈ {0.15, 0.35}), with persistence set so that about 30% of 20-step episodes contain a switch.
  - **Contract:** a European call, with ProtoHedge's proportional costs.
  - **Filter:** a Wonham/HMM filter on returns.
  - **Training:** pathwise Deep Hedging gradients, not TD3. SIW does not depend on the optimizer. With no critic, stakes are learned end to end through a soft-argmax relaxation of the weights. The objective is CVaR, not quadratic, so stakes are a learned local curvature, not the quadratic formula.
  - **References:**
    - Deep Hedging with the true regime (oracle);
    - Deep Hedging given the belief;
    - global ProtoHedge;
    - optional, if time: a partial-information delta hedge as a no-cost reference (it needs regime-switching option prices).
  - **Scale:** 100k test paths, 5–10 seeds, paired comparisons.
- **Output:**
  - Table 4;
  - Figure 7 (regime-specific hedge ratios and an explanation example).

### L2. Hedging simulator B: a liquidity regime revealed by trading (endogenous identification) — Could (exploratory), week 13 if time

- **Goal:** check whether, and how, the information mechanism appears in finance.
- **Why it matters:** in price-taking hedging, identification is exogenous, so L1 and L3 test only the stakes half of SIW. A hidden transaction-cost regime that shows only in the costs of executed trades is the natural finance case where actions affect what is learned.
- **What the theory predicts (stated before running):**
  - both cost regimes recommend trading in the same direction, differing only in size;
  - by the taxonomy, averaging should therefore *not* stall here;
  - inside no-trade bands, both regimes recommend not trading, so no information arrives until a trade is needed anyway; that is the hull-limited mechanism, which only a probe prototype can address.
- **Measure:**
  - the value of information (Bayes-type DP, if tractable, or Deep Hedging given the belief, against Deep Hedging without it);
  - AVG, MAP, STK and SIW;
  - one probe prototype as an exploratory variant.
- **Setup:** the L1 market with costs κ_z ∈ {low, high} switching; the realized cost per unit observed only when trading; the filter runs on the observed costs.
- **Use of the result:**
  - either outcome is a test of the taxonomy in finance;
  - if the information effects are small, the paper says the information half is a control-domain finding and the stakes half is the finance finding.
- **Output:** an appendix table, or rows in Table 4 if the effect is clear.

### L3. Real option panel — Must for KDD, weeks 10–14 (start the data pipeline in week 10)

- **Goal:** test regime-aware ProtoHedge on historical data.
- **Why it matters:** KDD values real data, and this shows practicality and regime-specific playbooks on ten U.S. underlyings.
- **What we want to show:**
  - **H16:** regime-conditioned ProtoHedge is at least competitive with global ProtoHedge and Deep Hedging, with tail improvements in some regimes. Its explanations show distinct regime playbooks. Report a null result honestly.
- **Setup:**
  - **Data:** the corrected panel (2005–2024: train up to 2018, validation 2019–2021, test 2022–2024), with European and Asian calls and OCE CVaR@50%. If you prefer the v3 split, decide before G3.
  - **Regimes:** a 2–3 state HMM on returns and realized volatility, fitted on the training period only, filtered causally, with the number of regimes chosen by validation return (the M5 procedure).
  - **Fairness:** the same number of hyperparameter configurations for Deep Hedging and for ProtoHedge. This answers the "16 configurations against 1" criticism of the empirical paper.
  - **Inference:** paired circular-block bootstrap (block length 20), equal-ticker aggregation.
- **Caveat to state in the paper:** trading does not move prices, so real data test only the stakes half of SIW.
- **Output:**
  - Table 5;
  - Figure 8 (a regime playbook example).

### Gate G3 — 15 January

- **Pass if:** L1 is done and a real-data result exists, even a null one.
- **If L3 is not ready:** decide with the supervisors whether to submit with L1–L2 only, stating real data as future work. That makes for a weaker KDD fit.

### L4. Ablations and stress tests — Should, weeks 13–14

- **Ablations:**
  - λ from 0 upward;
  - the stakes source (exact, critic curvature, equal);
  - K per regime (2, 4, 8, 16) and τ.
- **Test-time shifts, with frozen agents:**
  - persistence and noise;
  - a misspecified transition matrix in the filter;
  - unseen gain values;
  - perturbed starting beliefs.
- **Runtime:** the cost of the SIW argmax.
- **Limitation demonstration (Could):** a task with a pure "probe" action that reveals the regime but that no library ever uses. SIW fails there by construction, and one probe prototype in belief space fixes it. This states the method's scope honestly.
- **Output:** appendix.

### L5. Confirmation runs — Must, weeks 14–15

1. Freeze every configuration in writing first.
2. Run fresh seeds on fresh evaluation tapes: 1000–1019 (20 seeds) for Tables 2–3, and 1000–1009 (10 seeds) for the hedging Table 4.
3. Use paired bootstrap intervals.
4. Report every run and every failure.

Development results are never presented as confirmation.

### L6. Writing and submission — Must, weeks 13–16 (outline and figures from week 10)

- **Outline and format:** check the KDD 2027 call when it appears (page limit, anonymity, supplementary-material rules).
- **Related work:**
  - ProtoHedge, ProtoSAC, PW-Net/Shared-PW-Net, Akrour et al.;
  - hidden-mode MDPs;
  - QMDP/hindsight optimization and dual control (turn-off);
  - Bayesian policy reuse;
  - regime-switching hedging;
  - decision-focused learning.
- **Remaining sections:** limitations (the hull limit, the stakes-only scope of real data); a reproducibility appendix and code release.
- **Timeline:**

  | Date | Milestone |
  |---|---|
  | 22 January | Full draft |
  | 22–28 January | Supervisor review |
  | 29–31 January | Final checks |
  | Early February | Submission (confirm the date once it is announced) |

## 6. Paper map

| Paper section | Content | Experiments |
|---|---|---|
| 1 Introduction | Problem, the averaging failure in one figure, contributions | I2, M1 |
| 2 Setting | Hidden-mode MDP, prototype libraries | I0 |
| 3 Why averaging fails | P1–P4; Figure 2 heatmap; Table 1 | I1, I2, I3 |
| 4 Method | SIW; stakes; information term; learning regimes and choosing them by return | M1, M4, M5 |
| 5.1 Benchmarks | Table 2, Figure 3: learned agents against Bayes and baselines | M1, M2, M6 |
| 5.2 Regimes from data | Table 3, Figure 6 | M4, M5 |
| 5.3 Interpretability | Figures 4–5: fidelity, explanation trace | M3 |
| 5.4 Hedging | Tables 4–5, Figures 7–8 | I5, L1, L2, L3 |
| 6 Related work, 7 Limitations | Scope, hull limit, stakes-only real data | L4, L6 |
| Appendix | Proofs, convergence, ablations, protocol | I1, I3, L4, L5 |

## 7. Minimum viable KDD submission

If time runs short, cut from the bottom of the priority list (Could first, then Should). The submission still stands if it contains:
- **Measuring stick and mechanism:** I1–I3 (exact references, the factorial mechanism study, the propositions).
- **Main result:** M1–M2 (learned SIW agents near Bayes against matched baselines).
- **Interpretability:** M3 (exact and faithful attribution).
- **Regimes from data:** M4 with the supervised fit, and a light M5 (one nuisance-regime environment).
- **Finance:** L1, plus L3 even if its result is null.
- **Credibility:** L5 confirmation runs for the main tables, and L6.

Without M1's H1 (SIW near Bayes with learned libraries), the paper is the fallback analysis paper for UAI or RLC (Gate G2).

## 8. Risk register

| Risk | Early warning | Mitigation |
|---|---|---|
| TD3 struggles with SIW's argmax | M1 learning curves flat or unstable | Soft-argmax relaxation; exact stakes as an ablation; MAP-plus-stakes hybrid |
| An MLP or the ProtoSAC-style actor matches SIW | M2 | Lead with near-Bayes performance *with* faithful attribution (M3) and the mechanism analysis; report honestly |
| λ does not transfer across cells | I2 held-out cells | Report the λ curve; make λ dimensionless (scaled by the stakes); choose it on held-out tasks |
| EM fails or switches labels | M4 initializations disagree | Supervised fit as the main result; better exploration data; report failures |
| Real data show no regime benefit | I5, L3 | Lean on L1–L2; present real data as a competitive, interpretable result |
| The information mechanism does not appear in finance | L2 | State the scope: information is a control-domain finding, stakes is the finance finding (price-taking identification is exogenous) |
| Hedging runs are slow | L1 timing in week 10 | Fewer epochs, cloud GPU, fewer tickers for development |
| Schedule overrun | Gate G2 slips | Cut M6, L2 and the limitation demo first; then the fallback venue |

## 9. Weekly rhythm

- **Monday:** plan the week against this document.
- **Friday:** a results log (what ran, what it showed, what was frozen).
- **Supervisor update:** every two weeks, plus one at each gate (G1 on 3 November, C1 on 17 November, G2 on 15 December, G3 on 15 January).
- **Hygiene:** keep a decision log, and never change a frozen choice after seeing the result it was meant to test.
