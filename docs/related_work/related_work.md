# Related work and novelty check

Last updated 8 November 2026 (re-check in Section 14; the novelty verdict is unchanged). Citation keys refer to `references.bib` in this folder. Entries whose bibliographic details could not be verified carry a `note = {UNVERIFIED ...}` field and must be checked before submission.

## 0. Bottom line

**Our contribution in one sentence.** For decisions that depend on a hidden, recurring regime:
- keep one library of real cases per regime;
- track the regime with a belief;
- combine the libraries by a rule derived from the decision problem, SIW: belief-weighted regret (stakes) plus the information an action reveals about the regime;
- prove why the obvious alternatives fail (averaging, MAP, and a prototype policy given the belief);
- test this from exact-answer worlds to MuJoCo and finance.

**Novelty check (searches run 25–26 October 2026).** Sources covered:
- NeurIPS 2025 and 2026 listings;
- ICML 2026, AAAI 2025, AAMAS 2026, NeurIPS 2024, ICLR 2023–2025 papers;
- the ICLR 2027 OpenReview group (submissions are anonymous and under review until 5 November 2026);
- arXiv through October 2026;
- the classical control and POMDP literatures.

**I found no work that combines the three ingredients:**
1. interpretable case- or prototype-based policies;
2. a hidden Markov regime tracked by a belief;
3. a decision-theoretic rule that combines per-regime policies with stakes and information terms.

Each ingredient has strong precedents, listed below. The precedents for ingredient 3 are classical: cautious and dual control, multiple-model adaptive control, and QMDP-style heuristics.

**The closest works and how we differ:**

| Work | What it shares with us | What it lacks |
|---|---|---|
| ProtoSAC [`protosac2026`] (ICML 2026) | Prototype actor for continuous control; actions are similarity-weighted blends of prototype actions | No regimes, no belief, no combination rule; single library. Our P9 predicts it is trapped when the belief is added as an input |
| ProtoHedge [`faloughi2025protohedge`] (ICAIF 2025) | Prototype hedging policy; our libraries are ProtoHedge libraries | No regimes; one library |
| SGTP [`dobravec2026sgtp`] (MAKE 2026) | Prototypes plus "regimes" discovered by clustering trajectories; explanations by similarity | Regimes are observed trajectory clusters, not a hidden state with a belief. No stakes or information, no theory |
| SMoSE [`vincze2025smose`] (AAAI 2025) | Interpretable mixture of shallow experts with a router, on MuJoCo | Router keyed on the state; no hidden regime, belief, stakes or information |
| Weighted mixture policy for non-stationary RL [`weightedmixture2024`] | Blends per-context optimal policies for the current and anticipated contexts | A probability-weighted blend: our "averaging", which we show is stakes-blind and can turn off (P1, P2) |
| RAST-MoE-RL [`rastmoe2025`]; HMM + RL portfolio [`hmmrlportfolio2026`] | Regime-aware RL, either an MoE encoder or the regime as a state variable | Not case-based; no decision-theoretic combination; no theory |
| VariBAD, TIMRL, TIGR, DynaMITE-RL [`zintgraf2020varibad`, `qi2025timrl`, `bing2023tigr`, `liang2024dynamite`] | Belief- or task-inference-conditioned policies; within-episode switching on HalfCheetah (TIMRL's Cheetah-Nonstat-Dir is our X3 task family) | Black-box networks with no interpretability; no stakes rule. They are the natural strong baselines |
| Dual and cautious control, MMAC, IMM, cautious switching [`feldbaum1960dual`, `bar-shalom1974dual`, `mookerjee1989dual`, `wenk1980mad`, `athans1977mmac`, `blom1988imm`, `campi2004cautious`] | Stakes = cautious control; information term = explicit dual control; turn-off of cautious control is known; probability-blended and cost-selected per-model controllers | No interpretable case libraries, no learned libraries, no RL at scale; no results about prototype policies over the belief (P8, P9) or MAP's uninformative-state trap (P11) |
| QMDP and dual-mode POMDP heuristics [`littman1995qmdp`, `cassandra1996acting`] | Myopic expected value (= our stakes rule for quadratic values) plus information-gathering when uncertain | Discrete POMDP planning heuristics; no case libraries, no learning, no theory of turn-off for blends |

**What we can and cannot claim.**
- *Cannot claim* that the stakes and information terms are new ideas. State plainly that the stakes rule reduces to the classical cautious controller, equivalently the one-step Bayes action or QMDP with quadratic values, and that the information term is explicit dual control.
- *Can claim:*
  - (i) bringing decision-aware combination to interpretable case-based RL under hidden regimes, with exact case-level decomposition preserved;
  - (ii) P8, P9 and P11 (prototype or smooth-in-belief policies have turn-off beliefs; prototype policies over (state, belief) are fixed blends between averaging and MAP; MAP holds wrong guesses in uninformative states), together with regret stakes (P10) as the general form for libraries;
  - (iii) decision-value regime selection (C2) as a contrast to likelihood criteria;
  - (iv) pre-registered evidence at scale (X3b–X3e).

**Re-check before submitting:**
- the ICLR 2027 OpenReview group after reviews are released on 5 November 2026;
- the NeurIPS 2026 proceedings (December 2026);
- arXiv listings in cs.LG, cs.AI, cs.SY and q-fin.CP for "prototype" together with "regime", "latent context", "hidden mode", "non-stationary" or "belief", in the month before submission.

---

## 1. Interpretable and prototype-based RL

- **ProtoPNet** [`chen2019protopnet`]: "this looks like that" classification by similarity to learned prototypes, the origin of the prototype-network line.
- **PW-Net** [`kenny2023pwnet`]: prototype-wrapper networks that make deep RL agents interpretable by design, with human-friendly prototypes and no loss of reward.
- **ProtoX** [`ragodos2022protox`]: explains a trained agent by prototyping scenarios, learned by imitation and contrastive learning.
- **ProtoSAC** [`protosac2026`]: a prototype actor inside SAC. Prototypes are state clusters with Gaussian action distributions, and the action is a similarity-weighted mixture; it matches SAC.
  - *Relation:* the closest RL prototype architecture, and our "single library" baseline. Given the belief as an input, P8 and P9 say it has a turn-off belief and a fixed averaging–MAP blend. B2 and X3c test this.
- **Principal Prototype Analysis** [`ppa2026`] and Shared-PW-Net [`sharedpwnet2023`]: prototypes selected from data rather than hand-picked.
- **ProtoHedge** [`faloughi2025protohedge`]: interpretable hedging with market prototypes, within 0.4% of Deep Hedging. It is the base our per-regime libraries extend.
- **SGTP** [`dobravec2026sgtp`]: global regimes from trajectory clustering, then a prototype-linked local policy explained by similarity to temporal medoids (CarRacing, voltage control). Closest prototype work with "regimes", but the regimes are observed clusters, with no belief or decision rule.
- Temporal prototypes for voltage control [`tempproto2024voltage`] and prototype policies for energy storage [`energystorage2023protointerp`]: prototype policies in power and energy systems. Relevant if we build the battery benchmark.
- **SMoSE** [`vincze2025smose`]: interpretable top-1 mixture of shallow experts with a distilled router, on six MuJoCo tasks.
- Case-based off-policy evaluation with prototypes [`matsson2022casebasedope`].
- "Prototype" in the representation-learning sense, not our sense: Proto-RL [`yarats2021protorl`]. Cite it to avoid confusion.
- **Nearest-neighbour and case-based RL**: kernel-based RL [`ormoneit2002kernel`]; model-free and neural episodic control [`blundell2016mfec`, `pritzel2017nec`].
- Interpretable RL beyond prototypes: VIPER decision trees [`bastani2018viper`]; programmatic policies [`verma2018pirl`]; concept bottlenecks [`delfosse2024scobots`].
- **Surveys and position**: [`glanois2024survey`, `milani2024survey`, `rudin2019stop`].

## 2. Interpretable policies under partial observability

- Post-hoc interpretation of POMDP policies by decision trees over belief features [`laforest2025posthoc`].
- Decision-tree and Mealy-machine representations of finite-memory POMDP policies [`azeem2024finitememory`].
- Partially supervised RL in hindsight-observable POMDPs: true state used only in training [`lanier2024psrl`].
- Contrastive explanations of POMDP policies via counterfactual paths [`counterfactualpomdp2024`].
- **Relation:** these explain or distill belief-based policies after the fact. We build interpretable per-regime case libraries and an explicit combination rule, and show that interpretable policies over the belief fail structurally (P8, P9).

## 3. Hidden-mode, latent and non-stationary decision processes

- **Hidden-mode MDPs** [`choi1999environment`, `choi2001solving`]: a Markov chain of hidden modes, each with its own MDP; a special case of POMDPs. Semi-Markov extension [`hadoux2014hs3mdp`].
  - *Relation:* our worlds are HM-MDPs, and our libraries are per-mode policies.
- Contextual and hidden-parameter MDPs [`hallak2015contextual`, `doshivelez2016hipmdp`, `killian2017robust`]; latent MDPs with regret guarantees [`kwon2021latent`, `latentmdp2024tractable`].
- **Regime-switching bandits** [`zhou2021regimebandits`]: a hidden Markov chain shifts all arms' rewards; spectral HMM estimation plus belief-error control.
- **Markov jump linear systems** [`costa2005mjls`, `blair1975jump`]. Our LQ worlds are MJLS with hidden modes, and the regime-known controllers are coupled-Riccati solutions.
- Hidden-mode switched systems with belief-based control without probing [`rutledge2020beliefprefix`].
- Hidden-model POMDPs (robust policies across a finite set of models) [`hudak2026lexpop`, `galesloot2025robustfsc`].
- **Surveys:** RL in dynamically varying environments [`padakandla2021survey`]; continual RL [`khetarpal2022continual`]; in-context RL under non-stationarity [`run2026icrlsurvey`]; transformers with optimal dynamic regret [`chen2025dynamicregret`].

## 4. Belief-conditioned policies, Bayes-adaptive RL and meta-RL

- **Foundations:** belief states [`astrom1965optimal`, `kaelbling1998planning`]; Bayes-adaptive MDPs [`duff2002thesis`, `guez2012bamcp`, `ghavamzadeh2015bayesian`].
- **Meta-RL:**
  - RL² [`duan2016rl2`], learning to RL [`wang2016learning`], MAML [`finn2017maml`], PEARL [`rakelly2019pearl`], VariBAD [`zintgraf2020varibad`], HyperX [`zintgraf2021hyperx`] (exploration bonuses are needed even with the true belief: a direct analogue of our turn-off result), MELD [`zhao2020meld`], survey [`beck2023survey`].
  - Non-stationary and within-episode switching: continuous adaptation [`alshedivat2018continuous`], MOLe [`nagabandi2019mole`], CaDM [`lee2020cadm`], LILAC [`xie2021lilac`], TRIO [`poiani2021trio`], CoMPS [`berseth2022comps`], GMM task representations [`bing2022tpami`], TIGR [`bing2023tigr`], TIMRL [`qi2025timrl`], DynaMITE-RL [`liang2024dynamite`], transformer meta-RL [`melo2022transformers`].
- **Relation:**
  - These are the strongest black-box baselines. Our belief network with the exact filter is an upper bound on their belief quality.
  - Our X3 task is TIMRL's Cheetah-Nonstat-Dir with a noisy direction signal. DynaMITE-RL shows VariBAD degrading as switches become frequent.
  - A top-venue version should include at least VariBAD and one non-stationary method (TIGR, TIMRL or DynaMITE-RL) on the switching HalfCheetah.

## 5. Dual control, adaptive control and multiple models: the classical roots of SIW

- **Dual control:**
  - Feldbaum [`feldbaum1960dual`]; dual effect and certainty equivalence [`bar-shalom1974dual`]; caution and probing [`bar-shalom1981caution`].
  - Overviews and books [`wittenmark1995overview`, `filatov2004book`, `mesbah2018survey`, `astrom2008adaptive`].
  - Turn-off of cautious control [`astrom1986integrator`, `mookerjee1989dual`]; explicit dual control with an information term [`milito1982innovations`, `alpcan2015information`].
  - Model-weighted dual control over a finite parameter set [`wenk1980mad`].
- **Dual control meets learning:** approximate Bayesian RL [`klenske2016dual`]; caution and probing in RL [`ramadan2023actively`]; goal-conditioned RL as dual control [`lawrence2025goal`]; DCEE [`li2024dcee`].
- **Multiple-model control:** MMAC [`athans1977mmac`, `lainiotis1976partitioning`]; switching and tuning [`narendra1997multiple`, `hespanha2003hysteresis`]; IMM filtering and control [`blom1988imm`, `mihaylova1999imm`]; cautious switching [`campi2004cautious`].
- **Relation (state this explicitly in the paper):**
  - SIW's stakes term is the cautious, one-step Bayes action written as a blend of per-regime actions.
  - Its information term is an explicit dual-control bonus, and P6 is a turn-off threshold for it.
  - Averaging is IMM-style probability blending, and cost-sensitive MAP is cautious switching.
  - Our contributions relative to this literature:
    - the case-based, interpretable setting with exact decomposition;
    - learned libraries and regimes;
    - the results about policies over the belief (P8, P9, P11) and the regret form (P10);
    - decision-value regime selection;
    - RL-scale evidence.

## 6. POMDP heuristics and the value of information

- QMDP [`littman1995qmdp`]: argmax of expected Q under the belief; equals the stakes rule when values are quadratic, and fails to gather information. Entropy-weighted dual-mode control [`cassandra1996acting`]: act to gather information when the belief is uncertain.
- Information-directed sampling [`russo2018ids`]; information-gain exploration [`houthooft2016vime`]; Bayesian experimental design [`chaloner1995bayesian`].

## 7. Mixtures of experts and modular control

- Mixtures of experts [`jacobs1991adaptive`, `jordan1994hierarchical`]; MOSAIC multiple paired forward-inverse models with responsibility-weighted blending [`wolpert1998multiple`, `haruno2001mosaic`]; multiple model-based RL [`doya2002multiple`]; options [`sutton1999options`].
- Recent regime- and phase-aware MoE for RL [`rastmoe2025`]; weighted mixture policies under non-stationarity [`weightedmixture2024`].
- **Relation:** responsibility- or probability-weighted blending is our averaging baseline. The theory shows when it is stakes-blind (P1) and when it turns off (P2, P5).

## 8. Multi-model and robust MDPs

- Multi-model MDPs [`steimle2021multimodel`]: maximise a weighted value across candidate models. Related to belief-weighted regret, but static weights, and no hidden-state tracking or information.
- Robust MDPs [`iyengar2005robust`, `nilim2005robust`, `wiesemann2013robust`] and percentile optimisation [`delage2010percentile`].
- **Relation:** a robust or ambiguity-aware version of SIW, replacing the belief by an ambiguity set, is a natural extension for the supervisors' robust-optimisation angle.

## 9. Choosing the number of regimes: decision-aware model selection

- Likelihood criteria [`schwarz1978bic`]; HMM estimation [`rabiner1989hmm`, `dempster1977em`].
- Decision-aware learning: value-aware model learning [`farahmand2017vaml`]; value equivalence [`grimm2020value`]; smart predict-then-optimize [`elmachtoub2022spo`]; decision-focused learning survey [`mandi2024dfl`].
- **Relation:** C2 shows that likelihood (BIC, held-out likelihood) keeps nuisance regimes and can merge decision-relevant ones, while selection by return does neither. This is decision-focused model selection applied to regime models.

## 10. Finance: regimes, hedging and allocation

- **Regime models:** Hamilton [`hamilton1989new`]; regime shifts and asset allocation [`ang2002international`, `guidolin2007asset`, `ang2012regime`, `kritzman2012regime`, `nystrup2015regime`]; volatility timing and its critique [`moreira2017volatility`, `cederburg2020performance`]; factor data [`fama1993common`].
- **Hedging:** Deep Hedging [`buehler2019deep`]; CVaR [`rockafellar2000cvar`]; equal-risk pricing with regime-switching returns [`carbonneau2021equal`]; HMM hedging [`caccia2017option`]; regime fragility of deep hedging [`deephedgelearn2026`]; ProtoHedge [`faloughi2025protohedge`].
- **Recent regime + RL in finance:** HMM-regime portfolio RL [`hmmrlportfolio2026`].
- **Relation:** our D3 and X4 nulls agree with this literature's mixed out-of-sample evidence for regime timing. X2 and D2 show where regimes do have decision value (stochastic volatility; correlation-sign regimes).

## 11. Inventory with Markov-modulated demand

- Inventory under a fluctuating demand environment [`song1993inventory`]; optimality of (s, S) under Markovian demand [`sethi1997optimality`].
- **Relation:** D1's worlds; the regret form of SIW recovers the Bayes order-up-to level.

## 12. Algorithms, infrastructure and evaluation methodology

- TD3 [`fujimoto2018td3`], SAC [`haarnoja2018sac`], DDPG [`lillicrap2016ddpg`], MuJoCo [`todorov2012mujoco`], Gymnasium [`towers2024gymnasium`], k-medoids [`kaufman1987pam`].
- Evaluation and statistics in RL [`henderson2018matters`, `agarwal2021precipice`]; pre-registration [`nosek2018preregistration`].

## 13. Recent work (2025–2026) checked for overlap

| Work | Date / venue | Overlap? |
|---|---|---|
| ProtoSAC [`protosac2026`] | ICML 2026 | No regimes or belief; single prototype library |
| SGTP [`dobravec2026sgtp`] | MAKE 2026 | Regimes as trajectory clusters; no belief, stakes or information |
| SMoSE [`vincze2025smose`] | AAAI 2025 | State-routed interpretable MoE; no hidden regime |
| PPA [`ppa2026`] | arXiv 2026 | Prototype selection; no regimes |
| Lexpop [`hudak2026lexpop`] | AAMAS 2026 | Robust FSCs for hidden-model POMDPs; no case libraries or combination rule |
| TIMRL [`qi2025timrl`] | arXiv 2025 | Same benchmark family; black-box task inference |
| DynaMITE-RL [`liang2024dynamite`] | NeurIPS 2024 | Black-box, switching latents |
| Optimal dynamic regret by transformers [`chen2025dynamicregret`] | NeurIPS 2025 | Theory for non-stationary in-context RL; black-box |
| ICRL under non-stationarity survey [`run2026icrlsurvey`] | arXiv July 2026 | Survey |
| Goal-conditioned RL as dual control [`lawrence2025goal`] | arXiv Dec 2025 | Dual-control view of RL; no regimes or case libraries |
| RAST-MoE-RL [`rastmoe2025`] | arXiv Dec 2025 | Regime-aware MoE encoder; not interpretable cases |
| HMM + RL portfolio [`hmmrlportfolio2026`] | arXiv May 2026 | Regime as state input; no combination theory |
| What does deep hedging learn? [`deephedgelearn2026`] | arXiv May 2026 | Regime fragility of Deep Hedging; supports D3's reading |
| NeurIPS 2026 listings and ICLR 2027 group | — | No matching titles found. ICLR 2027 submissions are anonymous until reviews (5 Nov); re-check |

## 14. Re-check of 8 November 2026

**Sources searched:**
- ICLR 2027 submissions through the OpenReview search API (group `ICLR.cc/2027/Conference`), with queries "prototype regime reinforcement", "interpretable policy hidden regime belief", "newsvendor censored demand inventory" and "deep hedging";
- NeurIPS 2026 accepted-paper listings;
- arXiv through 2 November 2026: prototype or case-based policies with regimes, latent modes or non-stationarity; regime-aware or censored newsvendor; deep hedging with regimes or non-stationarity;
- works citing ProtoHedge (only its paper, the Imperial award notice and its code at github.com/sonnets-project/protohedge came up).

**Verdict: unchanged.** Nothing found combines interpretable case or prototype policies, a hidden Markov regime tracked by a belief, and a decision-theoretic combination rule. Among the ICLR 2027 submissions, the closest are:
- belief-conditioned black-box policies ("Double Identity", "Particle Belief Representations");
- regime-aware forecasting ("RegimeUnfold"; "Learning from Zeros", sparse demand as a latent regime);
- interpretable inventory RL under disruption ("Do Faithful Explanations Survive Disruption?").

These are anonymous submissions under review, so they are noted here and not cited.

**Added to the bibliography and the paper:**

| Work | Venue / date | Relation |
|---|---|---|
| Mixture of interpretable experts [`akrour2022mixture`] | IEEE TPAMI 2022 | Experts act by distance to prototypical states: a case-based policy, single library, no regimes. Cited with PW-Net and ProtoX |
| Inventory with partially observed nonstationary demand [`bayraktar2010inventory`] | Ann. Oper. Res. 2010 | Markov-modulated demand with filtering; the model is known. Closest operations precedent for regime-aware ordering |
| Data-driven censored newsvendor [`hssaine2024censored`] | arXiv 2024, rev. Apr 2026 | When censored data permit vanishing regret; robust algorithm |
| Value of censored data [`kumar2026censoredvalue`] | arXiv Feb 2026, rev. Oct 2026 | Exact worst-case regret of Kaplan–Meier and sales-as-demand policies |
| Randomised orders under censoring [`wang2026randomization`] | arXiv Nov 2026 | Online, risk-sensitive newsvendor; O(T^{2/3}) regret |
| In-context censored inventory control [`mukherjee2026incontext`] | arXiv May 2026 | Posterior sampling with a meta-trained generative model (ChronosFlow); SuperStore data. A possible real-data baseline |
| Feature-based newsvendor under censoring [`vanderhaar2026feature`] | arXiv Oct 2026 | One-step loss for covariate-based orders from censored sales |
| Distributional adversarial deep hedging [`he2025adversarialhedging`] | NeurIPS 2025 | Wasserstein-robust Deep Hedging; robustness to shifts rather than a tracked regime |
| WRAP, adversarial deep hedging in nonstationary markets [`schneider2026wrap`] | NeurIPS 2026 listing (track unverified) | Robust training under drift in Heston and GAD dynamics; no regimes or cases. In the bibliography, not cited until the venue is confirmed |
| SAC-MoE [`dsouza2025sacmoe`] | arXiv Nov 2025 | Mixture-of-experts actor for hybrid systems with latent modes; the router is learned, the experts are networks |

**Still to do before submission:**
- the NeurIPS 2026 proceedings (December 2026);
- a final arXiv sweep in the month before the deadline;
- the ICLR 2027 decisions (late January 2027), since an accepted submission would then be citable.
