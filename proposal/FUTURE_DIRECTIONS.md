# ProtoRL: project understanding and future directions

Brainstorm, 13 October 2026.

> **Current plan:** the single KDD 2027 paper is defined in `regime_prototype_proposal_v3.pdf` (overview) and `EXPERIMENT_PLAN_v2.md` (experiments). This document is the wider brainstorm; ideas outside that proposal are later papers. The proposal names the combination rule SIW (stakes-and-information weighting); it corresponds to idea A2 below.

- The numerical results are exploratory checks (scripts and outputs in `brainstorm_checks/`), not protocol results.
- The novelty notes come from targeted literature searches, not a systematic review.

## Headline recommendations

1. **Reframe the current paper around a failure mechanism that quick checks have now confirmed.** Posterior-averaged regime banks behave like cautious controllers and can switch themselves off. Starting from the plan's symmetric initial belief, in E1-S they are exactly equivalent to applying no control; from any other start they still cost about twice the Bayes cost. Even the best achievable posterior-averaged prototype actor pays 80–90% more than the Bayes-optimal policy in the two cells where it matters. Hard routing over the same banks gets within 4–6%.
2. **Build the method contribution around a combination rule that handles both "stakes" and "information" while keeping exact attribution.** There are three failure mechanisms, no existing rule fixes all of them, and the robust rule recommended in the handoff makes one of them worse (Section 2).
3. **Use the exact references that E1 makes cheap.** A closed-form (clipped coupled-Riccati) oracle and a belief-grid DP let every method be reported as regret to the Bayes policy.
4. **Venue: KDD 2027 (February cycle; exact date unconfirmed) remains viable** if the paper includes learned regime detection and a real-data study (Section 4, "KDD 2027 version"). A narrower mechanism-only paper fits UAI or RLC better. Do not submit the same paper to two venues at once.
5. **Spin-offs that fit your supervisors' interests:**
   - decision-focused regime discovery;
   - interpretable dual control in execution and market making;
   - certified edits to prototype policies;
   - prediction-powered evaluation where its assumptions actually hold.

## 1. Where the project stands

**Trajectory**

- **ProtoHedge** (Faloughi, Guo, Luk, ICAIF 2025): the action is a similarity-weighted average of trainable actions attached to fixed medoid states. It reached near-parity with Deep Hedging in simulation.
- **ProtoHedge Beyond Simulation** (your empirical paper):
  - parity with Deep Hedging for European calls across 10 tickers;
  - a positive tail result for Asian calls (+0.0040 OCE, 95% CI [0.0019, 0.0060]);
  - heterogeneous effects across tickers;
  - much lower inventory-bound occupancy than Deep Hedging (2–5% vs 39%).
- **Moving prototypes, V1–V12**: no reliable gain over an equally trained static continuation. In your PyTorch simulations, static ProtoHedge still trails vanilla Deep Hedging on CVaR5 (−0.092 vs −0.075 in Black–Scholes; −0.175 vs −0.166 in stochastic volatility).
- **ProtoRL** (this repo): regime-specific prototype banks mixed by an HMM belief, μ(s,b) = Σᵢ bᵢ μᵢ(s), trained with TD3. The open problem already identified is that this rule is linear in b.

**Not yet in the project documents**

1. **ProtoSAC was accepted at [ICML 2026](https://icml.cc/virtual/2026/poster/62377).** A plain prototype actor for continuous control is therefore no longer a contribution; the regime/uncertainty layer has to be.
2. **Two prototype-RL papers are missing from the related-work list:**
   - [PW-Net](https://mlanthology.org/iclr/2023/kenny2023iclr-interpretable) (Kenny, Tucker, Shah, ICLR 2023): human-friendly prototypes, with a user study.
   - [Principal Prototype Analysis on Manifold](https://arxiv.org/abs/2603.27971) (2026).
3. **I could not find a paper titled "Scenario-Guided Temporal Prototypes".** The closest match is Dobravec & Žabkar's [scenario-based explanations with temporal prototypes](https://is.ijs.si/wp-content/uploads/2025/12/skui.9459.pdf). Verify before citing.
4. **The research handoff misnames the ProtoHedge authors** as "Matteo Faloughi, Hong Guo". The paper lists Lisa Faloughi, Ce Guo and Wayne Luk.
5. **E1 is a Markov jump linear system**, so exact references are cheap to compute (Section 2).

## 2. A finding that should shape the current paper

### Exact references are cheap

For E1, the clipped coupled-Riccati controller is

  aₜ = −Sᵢ gᵢ A xₜ / (Sᵢ gᵢ² + ρ),  Sᵢ = 1 + γ Σⱼ Tᵢⱼ Pⱼ(t+1),  Pᵢ(t) = Sᵢ A² ρ / (Sᵢ gᵢ² + ρ).

- It matches the exact constrained optimum (a 2-D DP) within Monte Carlo noise in all three cells. In E1-A the costs are 12.016 vs 12.009, even though the actions saturate on about 20% of steps.
- A belief-grid DP over (x, b, t) gives the hidden-mode Bayes policy in under a minute.

Every method can therefore be reported as regret to the Bayes policy and to the oracle, instead of as a gap to a trained oracle.

### Posterior averaging switches itself off

The tables report discounted cost (lower is better) under the exact filter. The first uses the fixed regime-optimal banks.

| Rule | E1-S, g = (0.35, −0.35) | E1-A, g = (0.35, −0.20) | E1-M, g = (0.35, 0.15) |
|---|---|---|---|
| Oracle (mode observed) | 2.57 | 12.0 | 3.30 |
| **Bayes (belief DP)** | **3.85** | **18.3** | **3.30** |
| MAP routing | 4.02 | 18.9 | 3.35 |
| Thompson sampling | 4.56 | 22.2 | 3.35 |
| QMDP (exact quadratic argmin) | 13.83 | 32.4 | 3.33 |
| Stakes-weighted banks | 13.83 | 43.6 | 3.34 |
| **B-soft (posterior average)** | **13.83** | **46.5** | 3.34 |
| No control | 13.83 | 50.1 | 13.83 |

The second table shows the best achievable cost within each class. It uses your architecture (total K = 18, fixed prototypes), with reference actions optimized directly on the true objective and the exact filter.

| Class | E1-S | E1-A |
|---|---|---|
| B-soft prototype banks (planned architecture) | 7.00 (+82% vs Bayes) | 34.2 (+87%) |
| B-MAP over the same banks | 4.00 (+4%) | 19.3 (+6%) |
| Belief-space prototypes (6 state × 3 belief locations, untuned) | 4.16 (+8%) | 23.3 (+27%) |

**Mechanism.**
- In E1, the regime shows up only in how the state responds to the action; an action of 0 reveals nothing.
- When the two regimes disagree about the direction of the action's effect, averaging their recommendations yields small actions exactly when the belief is uncertain.
- Small actions carry little information, so the belief resolves slowly or not at all.
  - From the plan's symmetric start b₀ = (½, ½) in E1-S, the posterior-averaged actor is identical to applying no control: the belief never leaves (½, ½).
  - From perturbed or random starts it does identify the regime, but slowly. It spends about twice as long uncertain as MAP, and costs 7.5–9.4 versus 4.0 for MAP and 3.85 for Bayes (`perturbed_start.py`).

**Prior work (be precise about what is new).**
- This is the *turn-off phenomenon* of cautious adaptive controllers (Aoki 1967; Bar-Shalom 1981; [Wittenmark](https://www.lunduniversity.lu.se/lup/publication/84240366-f38f-4a2d-b458-5550e59d8b3c)).
- QMDP's failure to gather information is also documented: [Javdani et al., Shared Autonomy via Hindsight Optimization (RSS 2015)](https://arxiv.org/abs/1503.07619) and ["Hindsight is Only 50/50" (2018)](https://arxiv.org/abs/1804.02573).
- [Klenske & Hennig](https://arxiv.org/abs/1510.03591) discuss turn-off in Bayesian RL.

**What appears new:**
- The default interpretable design, posterior-gated prototype or expert banks, is a cautious controller.
- The planned remedies inherit the failure: stakes weighting, critic-based QMDP-style selection, and KL-constrained mixing with small κ. Hard routing escapes it.
- Jointly optimized banks escape only partly, by distorting the regime policies, and they remain 80–90% above Bayes. In E1-S the optimized bank gains are −2.6 and +4.1 instead of the regime-optimal −2.0 and +2.0.

### Three failure mechanisms, no single fix

| Mechanism | When it bites | Fixed by | Not fixed by |
|---|---|---|---|
| Stakes blindness | Regimes differ in how costly a wrong action is (E0) | Stakes weighting, QMDP, B-KL | MAP, B-soft |
| Turn-off (directional cancellation) | Opposite action effects plus action-dependent identification (E1-S, E1-A) | MAP, Thompson, belief-space prototypes | B-soft, stakes weighting, QMDP |
| Hull-limited information | The regime is revealed only by an action no regime policy would take (a "diagnostic" action) | Belief-space prototypes that carry probe actions | Every rule that reweights bank outputs, including MAP |

The Bayes action has two components:
- **A smooth stakes component.**
- **A discontinuous information component.** In a symmetric problem where probing pays, the Bayes action at b = ½ is nonzero. By symmetry it must therefore jump at b = ½. No continuous rule that treats the two regimes symmetrically can represent that jump.

That suggests a defensible design principle: **soft similarity within a regime (state space); structured or hard routing across regimes (belief space); explicit stakes and information terms.**

### Implications for the experiment plan

1. **E1-A is one of the two primary cells, and it will make B-soft look bad for structural reasons.** The large, explainable effects sit in Δ_mix (exact beliefs). Δ_org (oracle labels) cannot see them, because oracle beliefs are one-hot.
2. **Reorder the work: run E0 and E1 with exact references first.** These alone produce the mechanism result.
3. **Add contrasts:**
   - exogenous-identification tasks, where turn-off cannot occur and stakes should dominate (E2 inventory; price-taking hedging);
   - a hull-limited task.
4. **Robust or ambiguity-averse mixing is even more cautious than averaging.** This includes the handoff's "posterior-robust" kernel, which maximizes the worst case over plausible regimes. In E1-S, the worst-case-optimal action at b = (½, ½) is exactly 0. Without an information term it will switch off harder.
5. **Finance cases split by identification:**
   - In price-taking hedging, the agent's trades do not move prices. Volatility-regime identification is therefore exogenous, so expect only stakes blindness.
   - The information mechanism appears in execution, market making and hidden transaction-cost regimes, where trading reveals the regime.
6. **Exact attribution is not the same as faithful semantics.** If banks distort to make the mixture informative, then "bank i = what to do in regime i" is false. Measure bank fidelity (Idea A5).

**Caveats:** stationary policies; small parametric families; CEM and Nelder–Mead may stop at local optima; a coarse belief grid; no TD3 training noise. Treat these results as best-case bounds on each class, to be confirmed with TD3 under the protocol.

## 3. Ideas

Each idea lists its technical core, novelty status (from targeted searches), cheapest kill test and target venue.

### A. Strengthen the current paper (deadline Jan–Feb 2027)

**A1. Reframe the paper: belief-gated case-based policies fail like cautious controllers.**
- **Claim:**
  - posterior-gated prototype and expert policies are cautious controllers;
  - characterize exactly when they switch off;
  - measure regret against exact Bayes references;
  - show which interpretable combination rules escape.
- **Novelty:** partially occupied. The mechanism is known in adaptive control and for QMDP. The differentiators are the belief-gated interpretable policy classes, the exact references, and remedies that preserve attribution.
- **Kill test:** the prototype checks (Section 2) are done. Confirm with TD3-trained B-soft, B-MAP, B-gate and MLP on E1-S and E1-A under exact beliefs (2–3 weeks).
- **Target:** KDD 2027 as part of the integrated paper (Section 4); UAI or RLC for a mechanism-only version.

**A2. A combination rule that handles stakes and information while keeping attribution.**
Every candidate keeps a = Σᵢ cᵢ(s,b) μᵢ(s) with explicit coefficients, or uses prototypes directly.
- **Tempered stakes routing:** cᵢ ∝ (bᵢ hᵢ(s))^β(s,b). β = 1 recovers stakes weighting; β → ∞ recovers MAP. The prototypes carry β, so it varies with state and belief.
- **Information-augmented routing:** c* = argmax_c Q̂(s,b,a(c)) + λ·I(z; s′ | s,b,a(c)).
  - The mutual information is cheap for Gaussian switching models: one-dimensional quadrature, or a closed-form bound.
  - Each action then splits into an exploit term and a probe term.
  - This is a modern version of the "probing" corrections from dual control.
- **Belief-space prototypes** (pⱼ, cⱼ, uⱼ):
  - use a kernel on the simplex (e.g., Hellinger distance);
  - include probe prototypes at high-entropy beliefs;
  - this is the case-based analogue of the belief points used by point-based POMDP solvers.
- **Novelty:** the ingredients exist (probing terms, information-gain bonuses, point-based value iteration). I found no work integrating them into an exact-attribution prototype policy.
- **Kill test:** frozen banks on E0, E1-S, E1-A and E2. Does one rule get within about 10% of Bayes in every cell, given that B-soft and MAP each fail somewhere?

**A3. A mechanism benchmark with exact references.**
- A 2×2×2 factorial design, each cell with the clipped Riccati oracle and the belief-DP Bayes reference:
  - identification: action-dependent vs exogenous;
  - action-effect direction: same vs opposite;
  - stakes: equal vs unequal.
- Add a hull-limited diagnostic-action task and one nonlinear task without an exact reference (e.g., a pendulum with mass regimes).
- Could also stand alone as a benchmark paper (NeurIPS Datasets & Benchmarks, ~May–June 2027).

**A4. Theory that can be proved in time.**
- **P1, stakes.** For quadratic regime costs, a*(b) = (Σᵢ bᵢ Hᵢ)⁻¹ Σᵢ bᵢ Hᵢ mᵢ, and B-soft's regret has a closed form (E0).
- **P2, turn-off.** Take a two-mode jump-linear system with g₁ = −g₀, a symmetric T, and mirror-image banks (μ₁ = −μ₀, which the regime-optimal banks satisfy).
  - Then any belief-linear actor started at b₀ = (½, ½) keeps bₜ = (½, ½) forever and earns exactly the uncontrolled cost.
  - Bounded-action version: if the regime-optimal actions sit at opposite vertices of the action set, a belief-linear actor that is optimal when confident outputs the midpoint at b = ½.
- **P3, affine-interpolation lower bound.** At a fixed state, a belief-linear actor is affine in b. So its largest error over b ∈ {0, ½, 1} is at least ½·|a_B(½) − (a_B(0) + a_B(1))/2|. Combined with curvature, this gives a regret lower bound.
- **P4, hull impossibility.** If identification requires an action outside conv{μᵢ(s)}, every bank-reweighting rule has regret ≥ Δ > 0.
- **P5, performance decomposition.** Split total regret into coverage, belief error, combination rule and optimization, via the performance-difference lemma. The rule term can be computed exactly in E0 and E1.
- **Longer-term:** extend the policy-gradient convergence results for jump-linear systems ([Jansch-Porto, Hu, Dullerud, TAC 2023](https://arxiv.org/abs/2011.11852)) to bounded prototype policies with hidden modes.

**A5. Bank fidelity as a faithfulness metric.**
- Define fidelityᵢ = Jᵢ(μᵢ) − Jᵢ(πᵢ*): the regret of bank i when regime i is known.
- Report it next to exact reconstruction, and show the trade-off between mixture performance and bank faithfulness when banks are trained jointly.
- Cheap, and it makes "interpretable" a measurable claim.

**A6. A finance bridge that tests the mechanism taxonomy.**
Two hedging worlds, both buildable in your existing code:
- **(i) Regime-switching Black–Scholes volatility.**
  - Identification is exogenous.
  - Regimes differ in gamma and vega, so stakes matter.
  - Semi-analytic per-regime deltas and a Wonham filter provide references.
- **(ii) A hidden transaction-cost or liquidity regime revealed only through executed trades.** Identification is endogenous, so turn-off is predicted.

**Prediction:** stakes weighting wins in (i); hard or information-aware routing wins in (ii).

**Status:** I found no paper that filters a hidden Markov volatility state inside a deep hedger. The closest is [Equal Risk Pricing of Derivatives with Deep Hedging](https://arxiv.org/abs/2002.08492), which uses a hidden-regime market model.

**A7. A regime-conditional reanalysis of your empirical panel.**
- Fit a 2–3 state HMM on training-period returns and realized volatility.
- Assign each test episode its filtered regime at inception.
- Estimate regime-conditional ProtoHedge-minus-Deep-Hedging differences with your existing block bootstrap.

Days of work. It gives real-data motivation for the regime layer, or evidence against it.

### B. Next papers in 2027

**B1. Decision-focused (value-equivalent) regime discovery.**
- **Idea:** learn the regimes that matter for actions. Either maximize log-likelihood − λ·(decision loss), or merge regimes whose optimal policies agree (a bisimulation-style metric over regimes).
- **Add policy-dependent identifiability:** logged data from a cautious policy may never reveal regimes that only probing exposes. "Discovered regimes" therefore depend on the policy that collected the data.
- **Status:** I found no work that trains an HMM end to end against a decision loss. The closest are value-equivalence, bisimulation, and the [decision-focused learning survey](https://jair.org/index.php/jair/article/view/15320).
- **Target:** ICDM 2027 (~June), or KDD 2028 (cycles likely around August 2027 and February 2028; unconfirmed). NeurIPS if the theory is strong.

**B2. Interpretable dual control in execution and market making.**
- Optimal execution with hidden liquidity regimes, where the agent's own trades reveal price impact.
- Mode-observed references come from regime-switching Almgren–Chriss Riccati equations.
- A case-based policy that explains its probing trades.
- **Status:** execution under hidden liquidity regimes with filtering exists ([Chevalier, Hafsi, Ly Vath 2024](https://arxiv.org/abs/2411.04616)), but without deliberate probing.
- **Target:** ICAIF 2027 (~August).

**B3. Explaining information-seeking actions.**
- Split each action into an exploit part (stakes-weighted banks) and a probe part (information term or probe prototype), each traced to reference cases. For example: "I took this action partly to tell regime A from B."
- Evaluate with simulatability tests.
- **Status:** the explainable-RL surveys I checked ([2025 survey](https://arxiv.org/abs/2507.12599)) do not treat exploratory or epistemic actions as an explanation target.
- **Target:** AAAI-28 or IJCAI.

**B4. Certified edits to prototype policies.**
- **Locality is exact:** editing uₖ → uₖ + Δ changes the action by exactly wₖ(s)Δ.
- **Value change is boundable:** via the performance-difference lemma, by prototype k's occupancy-weighted similarity mass times a local curvature bound.
- **Tooling:** edit previews, plus re-optimization that preserves the edit.
- **Status:** editable interpretable policies exist ([INTERPRETER](https://arxiv.org/abs/2405.14956), [Neural DNF-MT](https://arxiv.org/abs/2501.03888), PW-Net). I found no formal guarantees for edits.
- **Target:** AAAI-28, ICAIF.

**B5. Conformal regime sets with an information term.**
- Calibrated regime prediction sets via adaptive conformal inference, then robust action selection over the set.
- Include an explicit information term, because pure max-min over regimes switches off.
- **Status:** the closest are [Conformal Bandits](https://arxiv.org/abs/2512.09850), which has an HMM variant, and [conformal switching state-space forecasting](https://arxiv.org/abs/2512.03298). Neither drives an RL policy.
- **Target:** UAI or AISTATS-28.

**B6. Statistics papers (fit Prof. Banerjee's suggestions).**
- **(a) Prediction-powered evaluation of hedging policies.**
  - Many simulated paths serve as proxies; fewer paired historical episodes serve as gold labels.
  - Estimate policy differences and tail quantities, with variance that accounts for overlapping episodes.
  - Closest: [SureSim (2025)](https://arxiv.org/abs/2510.04354), which covers robot policies, means and independent trials.
  - Differentiators: tail risk, policy differences, dependent episodes.
- **(b) Inference after selecting a model family.**
  - The issue in your empirical paper: 16 ProtoHedge configurations were compared against one Deep Hedging architecture.
  - Use nested or selective inference for comparisons between validation-selected families, plus anytime-valid seed allocation for RL comparisons.
- **Target:** Annals of Applied Statistics; AISTATS-28 (~October 2027).

### C. Long-term program

**C1. Case-based continual RL under recurring regimes.**
- **Why it might work:** prototype updates are local (∂a/∂uₖ = wₖ(s)·φ′), so interference between states s and s′ scales with Σₖ wₖ(s)wₖ(s′).
- **Test:** forgetting and plasticity under long dwell times. Grow libraries with a sticky-HDP-style regime prior.
- **Status:**
  - sparse and local representations are known to reduce interference in value learning ([Liu, Kumaraswamy, White](https://arxiv.org/abs/1811.06626); [Hernandez-Garcia & Sutton](https://arxiv.org/abs/1912.04002));
  - plasticity loss is an active topic;
  - I found no study of interpretable prototype actors in continual RL.

**C2. Offline interpretable control from logged decisions.**
- Prototype actions anchored to logged actions keep the policy inside the convex hull of observed behavior. Add regimes and exact attribution.
- **Close prior work:** [Accountable Offline Controller (NeurIPS 2023)](https://arxiv.org/abs/2310.07747), [DeepAveragers](https://arxiv.org/abs/2010.08891), [DOGE](https://arxiv.org/abs/2205.11027), [CHN (ICLR 2025)](https://arxiv.org/abs/2506.08417).
- **Natural domain:** medication dosing, which is itself a dual-control problem.

**C3. Prototype actors as attention.**
- A ProtoHedge actor is a single cross-attention head: fixed keys (prototype states) and learned values (actions). Regime banks are belief-gated heads.
- Directions:
  - retrieval-augmented case-based policies;
  - in-context regime inference over recent transitions;
  - distilling transformer policies into auditable heads.

**C4. A theory of interpretable POMDP control.**
- Belief-space prototypes as the case-based counterpart of point-based value iteration.
- Approximation and convergence results for prototype policies in jump-linear systems.

### D. Deprioritize

- More moving-prototype variants (V12 was null).
- Robust or ambiguity-averse mixing without an information term.
- Stakes weighting as the headline method: it fixes one mechanism and inherits turn-off.
- Healthcare or robotics applications without data access or hardware.

## 4. Suggested sequencing

| Window | Work |
|---|---|
| Oct–Nov 2026 | Freeze the mechanism framing. Run E0 and the factorial E1 with exact references (prototype code exists). TD3 runs for B-soft, B-MAP, B-gate, belief-space prototypes, MLP and RNN on E1-S, E1-A, E1-M and E2. Write P1–P4. Do the A7 reanalysis. |
| Dec 2026 | Candidate unified rule (A2); finance bridge (A6); learned detector for one cell. Go/no-go: does one rule close the gap in every cell? |
| Late Jan to Mar 2027 | KDD 2027 February cycle with the integrated version (below). If the learned-detector or real-data parts are not ready by mid-December, scale down to a mechanism paper for UAI (late February) or RLC (early March). |
| Spring 2027 | B2 → ICAIF (August); A3 as a benchmark → NeurIPS Datasets & Benchmarks (~May–June); B1 → ICDM (June) or KDD 2028. |
| Summer–fall 2027 | B3/B4 → AAAI-28 (late July); B5/B6 → AISTATS-28 (October); C1/C3 → ICLR-28 (September). |

### KDD 2027 version

One paper that keeps the original question (how expressive and stable are prototype policies?) and the advisor's regime framing:

- **Problem.** A hidden-mode MDP in which a regime is a recurring transition/reward law, as in the proposal.
- **Insight.** The regime-combination rule sets an expressiveness–stability trade-off:
  - posterior averaging is smooth in the belief but fails in two identifiable ways (A1);
  - hard routing handles information but jumps at decision boundaries and ignores stakes.
- **Method.** Attribution-preserving routing (A2) with learned regime detection: exact filter, then supervised HMM, then unsupervised HMM. Add a light decision-aware choice of regimes from B1.
- **Evidence:**
  - the factorial benchmark with exact references (A3);
  - bank fidelity (A5);
  - TD3 agents against MLP and recurrent policies;
  - the regime-switching hedging world (A6);
  - the real options panel (A7, plus a regime-conditioned ProtoHedge).
- **Go/no-go:**
  - mid-November: TD3 agents reproduce the pattern;
  - mid-December: one rule closes the gap in every cell, and a learned detector keeps most of the benefit;
  - mid-January: a real-data result, even if modest.

## 5. Questions for your supervisors

1. Is a mechanism-centered paper the contribution they want (failure characterization, exact references, an attribution-preserving rule)? Or would they rather see a broad benchmark paper?
2. The contribution is decision-theoretic. Is KDD still the right first venue, or should it go to ICML, UAI or RLC, with KDD kept for regime discovery?
3. Should the finance bridge go in the first paper or in a separate ICAIF paper?
4. How much theory do they expect: propositions P1–P5, or a convergence result?
5. Are they interested in the statistics spin-offs (B6)? These match the PPI and conformal suggestions, in settings where their assumptions actually hold.
6. What compute is available for the TD3 confirmation runs?

## 6. Other prior work found in this pass

- [Bayesian Policy Reuse](https://arxiv.org/abs/1505.00284) (Rosman, Hawasly, Ramamoorthy, MLJ 2016). Selects stored policies under a posterior using exploration-aware rules. This is the closest prior work for "which regime policy to run under a belief".
- [Regime Switching Bandits](https://proceedings.neurips.cc/paper/2021/hash/240ac9371ec2671ae99847c3ae2e6384-Abstract.html) (NeurIPS 2021).
- [Policy optimization for Markov jump linear systems](https://arxiv.org/abs/2002.04090) (Jansch-Porto, Hu, Dullerud).
- A dual-control approximation that targets worst-case cost (Parsi, Iannelli, Smith), noted in the turn-off literature as one remedy.
