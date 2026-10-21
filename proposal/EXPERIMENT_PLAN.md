# Regime-conditioned prototype policies: implementation and experiment plan

> **Superseded (14 October 2026) by `EXPERIMENT_PLAN_v2.md`**, which follows the updated proposal (`regime_prototype_proposal_v2.pdf`). This version was written for the original framing (belief-averaged banks, oracle-first gate). It is kept for its detailed protocol and testing notes.

Prepared 12 October 2026. Status: proposed protocol; no experiments have been implemented or run in this repository. Numerical settings below are starting designs, not validated benchmark results. This plan incorporates the later discussion of uncertainty-aware action selection; the existing proposal PDF has not been rewritten.

**Project summary.** Extend ProtoHedge's reference-state/action representation to environments with recurring hidden regimes. First test whether organizing a fixed number of prototypes by regime is useful under equal information. Separately test the restriction imposed by averaging regime actions using posterior probabilities. If that restriction matters, investigate a value-informed combination rule that retains explicit reference-action coefficients. Introduce learned regime detection only after these mechanisms are understood with known information models.

**1. Research questions and claim boundaries**

| Question | Primary comparison | What a positive result would support |
|---|---|---|
| Organization | Regime banks versus context-aware global prototypes, same true mode, total K, interaction budget, and tuning budget | A benefit of a particular reference allocation/routing/training procedure |
| Decisions under uncertainty | Corrected routing versus posterior averaging, same exact causal belief and reference library | A benefit from the action-combination rule rather than improved detection |
| Learned inference | The same controller with fitted versus exact filtering; supervised and unsupervised fitting reported separately | How much performance survives model estimation |
| Generality | Repeat selected comparisons in a different task family | Evidence beyond a constructed actuator example |

The architecture alone is not an established novelty claim. Prototype actors, hidden-mode control, and mixtures of experts already exist. Algebraically, b_i w_ik is a normalized flat gate over all references. A global actor with the appropriate gate can reproduce a bank actor exactly.

The two main questions have separate decision points. Oracle beliefs are one-hot, so an oracle bank experiment cannot expose failures caused by mixing under uncertainty. A null organization result does not automatically stop a scientifically justified mixing study. Conversely, a mixing result does not establish that bank organization is necessary.

Initially keep observed prototypes, feature scaling, and temperatures fixed. Defer moving prototypes, joint detector/controller training, unknown numbers of regimes, robustness guarantees, and historical hedging to optional extensions.

**2. Common mathematical and information contract**

Use finite-horizon episodes with H decisions and discounted return G = sum_{t=0}^{H-1} gamma^t r_t. Include normalized time-to-go (H-t)/H in the policy state. The primary outcome is this discounted return; undiscounted cost is a separately named secondary measure.

At time t:

1. Observe s_t and the permitted past history h_t. Compute the current belief b_t.
2. Choose a_t without access to z_t, future observations, or future switches, except in explicitly labeled oracle experiments.
3. Generate (s_{t+1}, r_t) using z_t and a_t.
4. Draw z_{t+1} from row z_t of the transition matrix T.
5. Update the filter with the completed transition and predict the next regime.

For mode likelihood L_t(i) = p_i(s_{t+1}, r_t | s_t, a_t):

\[
q_t(i)=\frac{b_t(i)L_t(i)}{\sum_j b_t(j)L_t(j)},\qquad
b_{t+1}(j)=\sum_i q_t(i)T_{ij}.
\]

Use log likelihoods and log-sum-exp normalization. Filter inputs must contain the actual executed action, including exploration noise and clipping. No likelihood contribution is added for a reward that is deterministic given the already observed transition.

Distinguish these information conditions in every run:

| Code | Available information |
|---|---|
| O | Observed state only; deliberately restricted control |
| Z | Current true regime; privileged oracle control |
| B | Exact causal posterior computed with known environment parameters; mode remains hidden |
| Bhat-S | Posterior from a separately fitted, supervised switching model |
| Bhat-U | Posterior from a separately fitted model using no regime labels |
| H | Observable state/action/reward history supplied to a recurrent policy |

An exact filter is not an optimal controller, and the label oracle has more information than the exact-filter agent. A return gap to a trained oracle policy is not automatically mathematical regret.

Actor and critic information must be recorded separately. The default critic receives exactly the same state/context as its actor. An oracle critic training a non-oracle actor is an explicitly separate privileged-training experiment.

**3. Environment suite**

**E0: exact one-step decision benchmark.** This isolates the weighting restriction without RL or regime-estimation error.

Let p = P(z=1) be an observed belief, a in [-1,1], m_0=-d/2, m_1=d/2, h_0=1, h_1=c. Define reward r_z(a)=-0.5 h_z(a-m_z)^2. Then

\[
a_B(p)=\frac{(1-p)m_0+pc\,m_1}{1-p+pc},\qquad
a_{\mathrm{avg}}(p)=(1-p)m_0+pm_1,
\]
\[
\mathcal R(p,a)=\tfrac12(1-p+pc)[a-a_B(p)]^2.
\]

Evaluate d in {0, 0.4, 0.8, 2.0}, c in {1, 2, 4, 9}, and p on 101 evenly spaced points in [0,1]. All analytic targets are feasible. The d=0 and c=1 cases are negative controls: posterior averaging is optimal. A constant observed state needs only one reference per mode; do not manufacture duplicate prototypes to suggest that increasing K changes the belief dependence.

Run four increasingly difficult variants:

- Exact reference actions and analytic values: quantify structural regret without training noise.
- Best jointly optimized affine actor a(p)=(1-p)u_0+p u_1, with u_i in [-1,1]: minimize the integral over p in [0,1] of (1-p+pc)[(1-p)u_0+p u_1-a_B(p)]^2. This convex quadratic objective minimizes expected regret under uniform p; unweighted action error would not give the strongest reward baseline. This avoids unfairly comparing only independently optimized mode actions against a flexible controller.
- Exact references with learned critics: isolate value-estimation error using a supervised grid of p and a with known targets.
- Learned actions and learned coefficient functions: compare the original actor, a small neural gate, and the proposed correction under equal fitting budgets.

Train learned functions on a declared distribution over p and evaluate on a denser held-out grid. Report average regret, maximum grid regret, action curves, and endpoint behavior. Include a separate ambiguous-belief distribution concentrated near p=0.5. These are decision diagnostics, not evidence of successful sequential RL.

**E1: switching actuator control.** Use an intentionally transparent linear system first:

\[
x_{t+1}=0.92x_t+g_{z_t}a_t+\sigma\epsilon_t,
\quad \epsilon_t\sim\mathcal N(0,1),\quad a_t\in[-1,1],
\]
\[
r_t=-x_{t+1}^2-0.05a_t^2,
\quad T=\begin{pmatrix}.98&.02\\.02&.98\end{pmatrix}.
\]

Set H=200, gamma=0.99, x_0 uniform on [-1,1], and z_0 uniform on {0,1}, independent of x_0. Observe (x_t, time-to-go). State values are not clipped: clipping would change the Gaussian likelihood. The coefficient 0.92, bounded controls, and finite-variance noise keep finite-horizon expected costs well-defined.

| Configuration | Gains (g_0,g_1) | Noise sigma | Role |
|---|---|---:|---|
| E1-N | (+0.35,+0.35) | 0.15 | Identical-dynamics negative control |
| E1-M | (+0.35,+0.15) | 0.15 | Primary: less extreme magnitude changes |
| E1-S | (+0.35,-0.35) | 0.15 | Symmetric opposite-action diagnostic |
| E1-A | (+0.35,-0.20) | 0.30 | Primary: asymmetric, ambiguous control |

Use E1-M and E1-A for the primary aggregate, fixed before testing the proposed correction. E1-N and E1-S are diagnostic controls. The symmetric case must not be treated as proof that cancellation is suboptimal: equal-curvature one-step problems can make averaging optimal.

The exact transition likelihood is N(x_{t+1}; 0.92x_t+g_i a_t, sigma^2). Reward adds no extra information. If a_t=0, both regimes have the same likelihood, so the filter receives no new mode evidence. This is both a unit test and an example of action-dependent identification.

For a short-horizon numerical control reference, optionally solve a discretized belief-state dynamic program using Gaussian quadrature, an x grid, a belief grid, and a bounded action grid. Validate grid and domain convergence before describing it as a numerical reference. Do not call an oracle MLP or certainty-equivalent LQR solution a Bayes-optimal reference.

**E2: a distinct inventory task.** Introduce only after E0/E1 establish a useful mechanism. Inventory I is in [0,20], normalized policy action a is in [-1,1], and actual order quantity is

\[
q_t=\frac{a_t+1}{2}\min(8,20-I_t),\qquad
D_t\mid z_t=i\sim\operatorname{Binomial}(12,p_i),
\]
\[
I_{t+1}=\max(0,I_t+q_t-D_t),\quad
r_t=-.1I_{t+1}-\max(0,D_t-I_t-q_t)-.05q_t.
\]

Set (p_0,p_1)=(0.20,0.50), the same T, H and gamma, I_0 uniform on [0,10], and z_0 uniform on {0,1}, independent of I_0. Initialize b_0=(0.5,0.5). Reveal realized demand after the order; include current inventory, last observed demand, and time-to-go in the ordinary observation. At reset, the last-demand placeholder is zero and time-to-go identifies initialization; this placeholder supplies no likelihood update. The filter uses the binomial demand likelihood, then T. Demand observations arrive independently of actions, contrasting with action-dependent identification in E1. The explanation reports normalized prototype actions and physical quantities computed using the current inventory limit for every reference action, not quantities at past reference inventories.

An optional 2D actuator extension tests reference geometry, but is still the same environment family and cannot substitute for E2 as generality evidence.

**4. Actors, references, and fairness controls**

Use K=8 total references as the initial main setting, K_i=4 for R=2. Pilot K in {4,8,16}; select the main K using development data. K always means total references across all banks.

Within bank i:

\[
w_{ik}(s)=\frac{\exp[-\|\bar s-\bar p_{ik}\|^2/\tau_i]}{\sum_j\exp[-\|\bar s-\bar p_{ij}\|^2/\tau_i]},
\quad \mu_i(s)=\sum_k w_{ik}(s)u_{ik}.
\]

Start with no learned feature encoder, training-only standardization, fixed observed references, common fixed temperature, and directly bounded reference-action parameters. Project reference actions into [-1,1] after actor updates; apply corresponding bounds to target reference actions. Explicitly test behavior at the boundaries. Prototype positions do not receive gradients in the initial study.

| ID | Actor | Purpose |
|---|---|---|
| G-state | Global state-distance prototype actor | Information ablation resembling the starting ProtoHedge structure |
| G-context | Global prototypes in state/context space | Main same-information organization comparator |
| B-soft | Sum_i b_i mu_i(s) | Proposed initial architecture; b=e_z under oracle information |
| B-MAP | mu_argmax(b)(s), with a fixed tie rule | Hard-selection comparator; train with this rule for full-method comparisons |
| G-gate | Small neural gate over the same K reference actions | Tests whether generic flexible weighting explains a gain |
| B-gate | Small neural gate over R bank outputs | Same bank references, nonlinear regime coefficients |
| MLP | Conventional neural actor | Expressive baseline with identical information |
| MLP-separate | One actor per oracle regime | Checks whether specialization alone explains an oracle gain |
| RNN | Recurrent neural actor using observable history | Strong non-oracle memory baseline in the later study |
| B-KL | Constrained value-informed decision weights | Candidate correction described below |

G-context uses reference pairs (p_j,c_j) and distances

\[
d_j^2(s,c)=\|\bar s-\bar p_j\|^2+\eta^2\|c-c_j\|^2.
\]

Context is a one-hot true mode for Z, or the available causal belief for B/Bhat. Tune eta on validation, including {0.5,1,2,8}; do not artificially suppress the baseline's ability to use context. Temperatures initially use {0.10,0.25,0.50}; expand only in development if all choices produce degenerate weights.

Use two reference conditions. In the matched-library diagnostic, methods share the identical union of observed reference states and initial actions. In the full-pipeline comparison, each method uses its declared extraction procedure on the same training-only exploration pool. This distinguishes changes in coverage from changes in routing.

Prototype extraction uses weighted k-means followed by selection of distinct observed training states near centers. Save original episode/time indices, raw and standardized coordinates, and context. Produce exactly K distinct allowed references; report an extraction failure instead of silently changing K. Fit scaling on the extraction pool; constant features have a recorded handling rule. Keep the clock bounded in [0,1] with a declared scale.

For hidden-mode experiments, membership weights must come from the permitted causal posterior. Using simulator labels to select bank references is privileged training and must be labeled as such. It is allowed for a controlled routing-only diagnostic, but cannot support an unsupervised pipeline claim. All hidden-mode global comparators use the same permissible context source. Smoothing may be used internally to fit a training-only latent model; a smoothed posterior is never an actor input.

Verification controls: R=1 reproduces the global actor; flattening identical bank weights b_i w_ik produces the same action; under an oracle mode, masking a flat library by mode reproduces the bank exactly. Random partitions, consistent mode-label permutations, and identical-dynamics labels check whether a gain is due to arbitrary partitioning or implementation details.

Keep critic architectures fixed across the principal feedforward comparisons. Report actor parameters, critic parameters, stored reference coordinates, inference time, and neural-gate parameters separately. Equal K is not equivalent to equal total model size.

**5. Candidate correction: distinguish belief from decision weights**

Keep each mu_i(s) unchanged. The original action is a_0=sum_i b_i mu_i(s). Consider

\[
c_\kappa(s,b)\in\arg\max_{c\in\Delta_R:\,D_{KL}(c\|b)\le\kappa}
\widehat Q^{\pi_0}\!\left(s,b,\sum_i c_i\mu_i(s)\right),
\quad a_\kappa=\sum_i c_{\kappa,i}\mu_i(s).
\]

Q estimates taking the candidate action now and following the deployable baseline pi_0 afterward. It does not assume future access to hidden mode labels. A single belief-conditioned critic is sufficient; mode-conditional critics would require separately justified supervision/inference. Use the minimum of two critics as a specified practical score, not as a certified lower bound.

The action coefficients are beta_ik=c_i w_ik. c is a decision-weight vector, not a new posterior. Log b, c, within-bank weights, reference actions, and their final contributions separately.

The correction stays inside the convex hull of the current bank outputs, which can be smaller than the hull of all reference actions. It cannot repair missing action coverage. In E0, verify that the analytic optimum lies in the available hull; in E1, log hull width and compare a flexible gate over individual references where coverage appears to explain failure. Such a comparison needs its own development and confirmation budget.

Start with kappa in {0,0.02,0.10,0.50}, and an unrestricted-simplex diagnostic. kappa=0 must return the original policy exactly. Finite KL prohibits positive c_i when b_i=0; do not silently add floors. Any belief smoothing is a distinct, explicitly named condition. The known model uses positive transition probabilities and stable log filtering.

For R=2, find the feasible interval for c_1 using deterministic bisection. Evaluate a batched grid of 65 values plus b and interval boundaries; break score ties by minimum distance to b. Compare 65 versus 257/1025 grid points on development histories to quantify numerical error. In E0, compare directly to the analytic optimum and constrained quadratic solution. The optimizer always retains the original candidate, but a higher estimated score is not a guarantee of a higher true return.

Implement this in stages:

- E0 analytic values and fixed references: validate the rule and exact original-policy limit.
- E0 learned values: measure exploitation of critic errors at selected actions.
- E1 frozen baseline actor plus frozen fixed-policy critic: change only routing during evaluation. Keep untouched averaging and MAP copies. This is a mechanistic deployment intervention.
- Full online training with the deployed routing rule, if the intervention is promising: update critics toward that deployed continuation and compare independently trained algorithms. Keep this result distinct from a frozen-base intervention.

For the frozen sequential critic, collect a common extra training set under a declared mixture of baseline exploration and random feasible prototype combinations; fit Q for the fixed baseline continuation. Each critic uses a lagged copy of itself to construct targets r+gamma Q_target(s_next,b_next,pi_0(s_next,b_next)), with zero continuation at termination. Disable target-action smoothing: a noisy target action would evaluate a different continuation from the deterministic pi_0. Use the twin minimum for candidate selection, keeping this practical score distinct from a guaranteed value bound. Count this additional collection, expose the same data to diagnostic alternatives, and report it. Fixed-policy evaluation is not an excuse to claim reliable arbitrary-action values from an unsupported fixed buffer.

Develop B-MAP/B-gate and the exact-belief baselines in X2b; develop the frozen mixer using those development checkpoints in X2c. Freeze one primary kappa, critic fitting duration, data-mixture rule, and solver resolution before opening X4/X5 confirmation results. Any additional kappa curves on confirmation runs are prespecified sensitivity analyses, not opportunities to choose the primary result. Full online B-KL would require a separate algorithm specification and development stage, including how actor gradients pass through or approximate the routing solver; it is outside the initial implementation milestone.

Audit critic error on a small held-out set of, initially, 64 histories. Initialize each counterfactual rollout with z_t drawn from the history's exact posterior, pair that draw and future randomness across candidate actions, and run only the remaining horizon. Do not clone the history's actual hidden simulator mode: that would estimate a mode-conditioned value instead of Q(s,b,a). Compare the baseline and selected actions using the same deployable baseline continuation, with its filter updated along each simulated history. Start with 64 rollouts per action/history; increase only if comparison uncertainty is too large. These simulator calls are diagnostic and separately counted. Report error at selected actions, since selection can exploit errors more than an average random-action error suggests.

B-KL retains a critic at deployment and incurs optimization cost. Exact action reconstruction remains, but the value model may be opaque. Include B-gate/G-gate and report latency. Do not describe this as preserving every aspect of ProtoHedge's actor-only explanation. A later distilled gate would be a separate method.

This is a concrete candidate, not a validated novel algorithm. A useful contribution requires evidence and/or analysis beyond standard constrained value optimization.

**6. Learning regime models**

After exact-belief experiments, freeze a detector before policy training. For E1, fit the switching regression y_t=x_{t+1}, with predictors (x_t,a_t), Gaussian residuals, and a 2x2 transition matrix. First hold R=2 known.

| Detector | Training | Purpose |
|---|---|---|
| Exact | True simulator parameters | Removes estimation error while retaining partial observability |
| State-only classifier | Training labels and current observation | Tests what is already visible without history |
| Last-transition model | Latest transition likelihood with a fixed prior, then T | Tests evidence without accumulated memory |
| Supervised switching regression | Training labels, least-squares dynamics, variance and transition estimates | Separates estimation difficulty from latent discovery |
| Unsupervised switching regression | Forward-backward EM on training trajectories; no true labels | Feasible hidden-regime discovery |
| RNN policy | Observable history and rewards through RL | Avoids requiring explicit regimes |

Use five EM initializations; choose by held-out predictive log likelihood, not final control return or hidden test labels. Use declared variance floors and transition pseudocounts selected during development. Record all failed/collapsed fits. Forward-backward smoothing is training-only. Policy replay stores the causal belief computed by the frozen model. If a later experiment changes model parameters, it must recompute beliefs from whole episodes or retain model versions; it cannot mix incompatible cached beliefs silently.

For an unsupervised model, apply a consistent internal permutation to detector components and corresponding banks. Match estimated labels to true labels only for diagnostic accuracy using a fixed training/calibration mapping, then freeze it. True labels must not enter detector selection or policy actions in the unsupervised condition.

Evaluate estimated and exact beliefs on identical held-out histories to isolate model error, and evaluate each complete controller in its own closed loop to measure control performance. Report Brier score, negative log probability of the realized mode, calibration, and predictive log likelihood. Exact beliefs still make classification mistakes under irreducible uncertainty.

Define detection delay in advance: after a true switch, first time posterior probability of the new mode exceeds 0.8 for two consecutive decisions. Censor at the next switch or episode end; report miss/censor rates alongside delays. Declare the rule before testing and avoid reporting delay only for successful detections.

**7. Implementation contract and necessary tests**

Build a small Python package with PyTorch, NumPy/SciPy, Gymnasium, and one feedforward TD3 code path. Pin an actual released dependency set and record exact versions/commit hashes. Use the original TD3 implementation or a reviewed adaptation as the reference; all feedforward actors should share critic, replay, target, and logging machinery.

Proposed files:

```text
src/protorl/
  envs/{quadratic_decision,switching_actuator,inventory}.py
  inference/{exact_filter,switching_regression,diagnostics}.py
  actors/{global_prototypes,regime_banks,coefficient_gates,mlp}.py
  routing/kl_value_mixer.py
  algorithms/{td3,policy_evaluation}.py
  data/{episode_replay,prototype_extraction,scenario_tapes}.py
  evaluation/{returns,paired_statistics,mechanism_checks}.py
configs/        # versioned environment, actor and run settings
scripts/        # diagnostic, training, evaluation and figure commands
tests/          # mathematical, timing, leakage and resume tests
artifacts/      # manifests, checkpoints, per-episode results and figures
```

The first implementation milestone comprises E0, E1, exact filtering, the two principal prototype actors, an MLP actor, and shared evaluation. Add learned detection and recurrence later.

Necessary tests:

- Filter agrees with exhaustive enumeration on short trajectories; zero action gives no extra mode evidence in E1; IID rows of T erase past-mode predictive information.
- Replacing hidden labels or future samples in diagnostic storage cannot change a non-oracle action.
- Reference weights are nonnegative, sum to one, and reconstruct actions to float64 tolerance 1e-10 / float32 tolerance 1e-5.
- Frozen centers/scalers do not move; requested K is exact; all references trace to permitted training records.
- Flat/bank equivalence, R=1 reduction, permutation invariance, and kappa=0 identity hold.
- E0 analytic optimum, regret, equal-curvature controls, and constrained optimization agree with numerical solutions.
- Actor gradients reach reference actions; actor updates do not accidentally update critic parameters; target networks are separate and update only as declared.
- Final finite-horizon transitions have terminated=True and zero bootstrap. Administrative interruptions are truncations and bootstrap from the actual final observation, never the reset observation.
- Evaluation uses no exploration noise, while training likelihoods use executed noisy actions. Exact action attribution describes the deterministic policy action; log exploration separately.
- Saving/resuming reproduces a short deterministic CPU continuation including replay, RNG states, filter state, normalizers, optimizers, target networks, counters, and environment state/tape position.

Use numerical tests for the mathematical/learning contracts, not tests that merely repeat configuration constants.

SB3's TD3 implementation does not support recurrent policies. For the RNN baseline, adapt a vetted recurrent actor-critic implementation, use episode-sequence replay and proper resets, and tune sequence length and burn-in on development data. Start with a GRU of width 64, sequence length 64 and burn-in 16, then check lengths 32/128. Actor/critic recurrent states are separated. It receives the same observable state/action/reward history, never true modes. Report differences in parameters and compute.

**8. Initial TD3 and extraction settings**

| Setting | Starting value |
|---|---:|
| Total environment interactions per full run | 200,000, including a common 10,000-step extraction/warm-up prefix |
| Pilot training duration | 50,000 interactions |
| Replay capacity | 200,000 transitions |
| Batch size | 256 |
| Critic network | Two independent MLPs, 2 layers x 128 ReLU units |
| MLP actor | 2 layers x 128 ReLU units; bounded output |
| Neural coefficient gate | 2 layers x 32 units; softmax output |
| Learning rate | 3e-4; development alternatives 1e-4 and 1e-3 |
| Critic updates / new transition | 1 after warm-up |
| Actor / target update interval | Every 2 critic updates |
| Target averaging coefficient | 0.005 |
| Target action smoothing SD / clip | 0.2 / 0.5 in normalized action units |
| Exploration SD | 0.1 after warm-up |
| Discount | 0.99 |
| Validation frequency | Every 10,000 interactions |
| Final checkpoint rule | Fixed-budget final checkpoint; validation curves are diagnostic |

Collect the prefix with an identical, predeclared exploratory controller for each paired training replicate: a mixture of uniform actions and short piecewise-constant actions to cover response dynamics. Mode-blind actors discard labels that the simulator logs for analysis. Count the prefix once in every method's interaction budget. Detector fitting and prototype extraction use only its allowed fields. Increase prefix length in development if weighted clusters have insufficient distinct support; then freeze it.

Use at most six hyperparameter configurations per actor family in the initial search, not the Cartesian product of every setting. Include the common default and five predeclared alternatives relevant to that actor. Give all methods the same number of searches and seed budget; publish the complete search results. Budget curves for K are a separate controlled comparison.

Main RL training is online off-policy: each method subsequently collects new data. Shared exogenous seeds do not make policy-dependent trajectories identical. A common-data approximation experiment can use analytic/reference action targets; do not treat vanilla TD3 on a frozen dataset as a reliable offline-RL experiment. An offline study would need explicit behavior-coverage analysis and an appropriate offline baseline.

**9. Ordered experiment registry and compute ceilings**

Run stages sequentially; expand only when the preceding implementation and mechanism checks justify it.

| ID | Experiment | Initial scope / budget | Required output |
|---|---|---|---|
| X0 | E0 exact and best-affine diagnostics | 16 (d,c) cells x 101 beliefs; no RL runs | Action/regret curves; verified null controls |
| X1 | E1 environment/filter/actor validation | Short deterministic runs and short-sequence enumeration | Passing contracts and reproducible manifest |
| X2 | Oracle-actor development (Z) | 2 primary E1 cells x 3 families (G-context, B-soft, MLP) x at most 6 configurations x 3 seeds x 50k steps | At most 108 runs / 5.4M training transitions; variance/runtime estimates |
| X2b | Exact-belief actor development (B) | 2 cells x 4 families (B-soft, B-MAP, B-gate, G-context) x at most 6 configurations x 3 seeds x 50k steps | At most 144 runs / 7.2M transitions; freeze X4 actor settings |
| X2c | Frozen-mixer development | Reuse selected X2b B-soft development checkpoints; 20k extra collection steps per cell/seed | 0.12M extra steps; freeze one primary kappa and critic/solver settings for X5 |
| X3 | Organization confirmation | 2 cells x 3 actors x initially 20 fresh seeds x 200k steps | 120 runs / 24M transitions; paired organization effect |
| X4 | Exact-belief averaging vs flexible routing | 2 cells x 4 actors (B-soft, B-MAP, B-gate, G-context) x initially 20 seeds x 200k steps | 160 runs / 32M transitions; belief-dependence comparisons |
| X5 | Frozen B-KL intervention | Reuse X4 B-soft; common critic-evaluation collection initially 20k extra steps per cell/seed | 0.8M extra collection steps; frozen primary kappa, declared sensitivity curves, critic-error audit |
| X6 | Learned detector development | 2 cells x 3 detector conditions x 2 controllers x 5 development seeds x 200k steps | 60 runs / 12M transitions; select a feasible inference setting |
| X7 | Learned detector confirmation | 2 cells x 2 principal controllers x initially 20 fresh seeds x 200k steps | 80 runs / 16M transitions; end-to-end hidden-mode result |
| X8 | Inventory generality | 1 cell x 4 selected methods x initially 20 seeds x 200k steps | 80 runs / 16M transitions; independent-family result |

X2-X8, including X2b/X2c, sum to approximately 113.52M training/collection transitions at the illustrative counts. This excludes optional G-gate/MLP-separate comparisons, recurrent-baseline development and confirmation, full online B-KL retraining, validation/test rollouts, and numerical critic audits. Give later actor families the same bounded development-search allowance and price it before launching them. X3 is conditional on retaining an organization claim; do not spend 24M transitions confirming a development null merely to fill the table. X6 is exploratory; X7 is the subsequent frozen fresh-seed comparison, not reuse of favorable exploratory seeds.

These are ceilings/defaults, not an instruction to launch the entire matrix. The first six-figure interaction budget should establish correctness and learning signal. Profile CPU versus available accelerators; tiny networks can be overhead-bound. Convert measured seconds per step/update into a compute estimate before X3/X4. If resources are insufficient, reduce task and method breadth or keep only one claim before reducing replication. No multi-million-step jobs are authorized merely by this planning document.

**10. Statistical protocol and decisions**

Reserve independent namespaces for training RNGs, prototype extraction, exploration, replay sampling, validation scenarios, and final evaluation. Initial development training seeds are 0-4. Reserve confirmation IDs 1000 onward; never recycle them for development after seeing outcomes. A replicate includes its extraction data and fitted detector where relevant, not just neural initialization.

At evaluation, pre-generate initial conditions, regime chains, and disturbances for each episode. Reuse those tapes across methods within a replicate. Use independent banks of tapes across training replicates. Different actions should lead to different states, but not consume a different environmental RNG stream. Evaluation tapes are generated without inspecting results and remain outside training/tuning.

Start with M=100 evaluation episodes per trained agent and confirm in development that rollout Monte Carlo error is small compared with training variability. Freeze M before confirmation. Increase M rather than training seeds only when episode noise is the dominant source of uncertainty; many episodes do not substitute for independent training.

For environment e and paired replicate j:

\[
D_{j,e}=\frac1M\sum_{m=1}^M(G^A_{j,e,m}-G^B_{j,e,m}),
\qquad D_j=\frac12\sum_{e\in\{E1\!\text{-}M,E1\!\text{-}A\}}D_{j,e}/S_e.
\]

S_e is the positive expected discounted cost of the zero-action reference policy, estimated once on development tapes and frozen. Report raw returns and each per-task effect in addition to this equal-weight normalized aggregate. Do not use a test-dependent normalization or call a trained neural policy an optimal score anchor.

Primary contrasts:

- Delta_org: B-soft versus G-context under Z, with total K fixed.
- Delta_mix: the prespecified candidate versus B-soft under B. The candidate and its kappa/training procedure are selected on development data, then frozen. Distinguish frozen-intervention and independently trained versions; do not interchange their estimands.

Use paired replicate bootstrap with 10,000 resamples, keeping tasks and methods together within each replicate. Plot every replicate difference. Report 95% descriptive intervals and use Bonferroni-adjusted 97.5% intervals for the two planned primary contrasts if claiming both in the same study. A paired t-interval is a sensitivity check, not a license to choose the more favorable interval.

Initial practical margin: delta=0.02 in normalized return units (2% of the frozen reference cost). This is a proposed design choice to approve/freeze before confirmation, not a universal scientific threshold. Call a contrast practically positive if its adjusted lower confidence bound exceeds delta. If the upper bound lies below delta, meaningful superiority is unsupported at that margin. An interval crossing the margin is inconclusive, not proof of equivalence.

Plan n from development paired standard deviation s_D and target interval half-width w, using n approximately (2.24 s_D/w)^2 for two adjusted contrasts, with an initial minimum of 20 independent replicates. Use conservative variance estimates from a small pilot. If the required n exceeds an initial resource cap of 40, revise budget/scope or accept an imprecise conclusion before opening confirmation data. Do not stop early after significance or add seeds only because the first result disappointed.

For a fewer-prototypes claim, preselect a comparison such as bank K=8 versus global K=16 and a noninferiority margin before confirmation. Require the lower interval bound to exceed minus that margin. Absence of a significant difference is not noninferiority. Treat this as a separately preregistered claim with its own multiplicity accounting.

Record all optimization failures. Environment rewards are unbounded below in the Gaussian linear task, so do not invent a worst-return value after a numerical failure. Report failure rates and return estimates with their explicit conditioning; repeated method failures block a reliability claim. Infrastructure failures may rerun the identical frozen seed after documenting the cause; method failures may not be silently replaced by new seeds.

**11. Mechanism metrics, stresses, and figures**

| Category | Measurements |
|---|---|
| Control | Discounted return; undiscounted cost; switch-window cost; regime-conditional cost and minority-mode outcomes |
| Inference | Brier score, mode log loss, calibration, predictive likelihood, detection delay and missed/censored switches |
| Mixing | Belief entropy, bank-action disagreement, distance between b and c, decision regret where an exact reference exists |
| References | Reconstruction error, action bounds, support distance, effective number of active cases, reference/action diversity |
| Estimation | Critic error at baseline and selected actions; effect of solver resolution |
| Resources | Interactions, updates, stored parameters/references, inference latency, simulator queries, elapsed training time |

For effective counts use both exp(-sum beta log beta) and the minimum number of cases carrying 95% of the weight; name the definition. Concentrated usage is not automatically collapse or a failure. Exact reconstruction and a small case count are mechanical properties, not proof of human interpretability.

Use fixed (state,belief) query grids and common histories to compare actions. In closed loop, modes, uncertainty and outcomes may correlate through the policy; a stratified performance plot alone does not establish a causal mechanism.

Stress tests reuse frozen trained policies and alter one factor at a time:

- Mode persistence {0.995,0.98,0.90,0.70}; IID modes as a negative control.
- E1 noise {0.05,0.15,0.30}; gain magnitudes outside training values.
- Rare modes with P(0->1)=0.005 and P(1->0)=0.045.
- Fixed/bounded-random dwell times matched in mean to the Markov baseline.
- Held-out parameter combinations and seeds; do not claim unseen-regime discovery from these tests.

For every parameter shift, distinguish a filter updated with the correct shifted model from a frozen training filter. Only the former is exact for the shifted model; a geometric-duration HMM is not exact for a non-geometric dwell process. Separate zero-shot deployment from experiments that retrain on the shifted condition.

Planned figures: E0 action/regret curves and curvature-belief heatmaps; learning curves with seed uncertainty; return versus total K; paired primary-effect plots; aligned switch traces showing true mode, b, c and action; exact/fitted-filter calibration; critic-error plots; generality and stress summaries. Tables list every run condition, allowed information, failures, and compute.

**12. Delivery sequence and research decisions**

| Week | Deliverable and decision |
|---|---|
| 1 | Freeze notation, environments, information contract; implement E0 and tests |
| 2 | E1, exact filter, prototypes, MLP, shared TD3, and reproducible evaluation |
| 3-4 | Bounded pilots; approximation checks; runtime/variance estimates; freeze primary protocol |
| 5-6 | Organization confirmation if warranted; exact-belief actor comparisons |
| 7-8 | Frozen value-mixing intervention, critic audit, and any justified full-method confirmation |
| 9-10 | Separately fitted detectors and recurrent baseline; diagnose latent-model failures |
| 11-12 | Inventory and focused stress tests; reproduce figures and draft methods/results |
| 13-16 | Necessary precision, targeted follow-ups, writing, and independent reproduction |

This is an effort estimate for focused work, not a guaranteed completion date. The minimum credible study is one well-supported mechanism with appropriate controls. If organization is null and mixing gains disappear against a generic gate or after critic-error checks, simplify or reformulate the project instead of adding further mechanisms.

Each completed run must save: resolved configuration, code/dependency versions, allowed-information specification, all RNG seeds, prototype provenance, detector and actor/critic checkpoints, optimizer and replay state needed for resumption, per-episode returns, filter/routing diagnostics, failure records, and timing. A registry identifies exploratory, confirmatory, and stress runs. One command should regenerate every reported table/figure from saved evaluation outputs.

The next implementation action is X0/X1 and a small MLP-versus-prototype learning smoke test, not the full experiment matrix.

**Implementation and evaluation references.** These support the protocol choices; they are not claims that this proposed method is novel.

- [TD3 paper](https://proceedings.mlr.press/v80/fujimoto18a.html) and [original implementation](https://github.com/sfujim/TD3).
- [SB3 TD3 capabilities](https://stable-baselines3.readthedocs.io/en/master/modules/td3.html): feedforward integration and absence of recurrent TD3 support.
- [Gymnasium termination versus truncation](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/).
- [Recurrent model-free RL baselines](https://proceedings.mlr.press/v162/ni22a.html).
- [Evaluation with limited independent RL runs](https://arxiv.org/abs/2108.13264).
- [TD3+BC and the distinction between online and offline learning](https://proceedings.neurips.cc/paper/2021/hash/a8166da05c5a094f7dc03724b41886e5-Abstract.html).
