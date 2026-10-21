# Research proposal

- `regime_prototype_proposal_v3.pdf` / `.tex`: **current** 4-page project overview for the supervisors (KDD 2027). Covers the problem formulation (hidden regime, belief, reward, Bayes-optimal yardstick), the prototype libraries, the SIW combination rule, preliminary findings, the relation to ProtoSAC, contributions and soft goals.
- `regime_prototype_proposal_v2.pdf` / `.tex`: earlier 2-page version (includes what changed since the first proposal, and the preliminary-results table).
- `experiment_plan.pdf` / `.tex`: **current** experiment plan. Every experiment (A0–E3) states what it tests, why it matters for the goal ((i) infers the regime, (ii) acts through real cases, (iii) near Bayes-optimal), its predictions, success criteria and failure plan, with a compressed, task-driven schedule.
- `PHASE1_GUIDE.md`: plain-language checklist for the immediate steps (I0–I5 = A0–A5).
- `EXPERIMENT_PLAN_v2.md`: step-by-step experiment plan for the KDD 2027 paper (immediate, mid-term and long-term experiments with goals, hypotheses, gates and a minimum viable submission). It replaces `EXPERIMENT_PLAN.md`.
- `regime_prototype_proposal.pdf`: original concise mathematical proposal, with no references or expected-contribution section.
- `regime_prototype_proposal.tex`: self-contained editable LaTeX source for the original.
- `FUTURE_DIRECTIONS.md`: brainstorm and idea portfolio; `brainstorm_checks/`: exploratory numerical checks behind both documents.
- `build.sh` / `Makefile`: repeatable local PDF build; intermediate files stay in `build/`.

From the repository root:

```sh
sh proposal/build.sh
```

Or run `make -C proposal`. These build the original proposal; build the updated one from `proposal/` with `latexmk -pdf -outdir=build regime_prototype_proposal_v2.tex` and copy `build/regime_prototype_proposal_v2.pdf` up one level. The build uses `latexmk` with pdfLaTeX when available, otherwise two pdfLaTeX passes. It needs a standard TeX Live or MacTeX installation with the packages listed at the top of the source. No bibliography tool, downloaded figures, network access, or shell escape is required. For Overleaf, upload the `.tex` file and select pdfLaTeX.

The proposal treats all new methods and results as prospective. The statement about the preceding moving-prototype studies reflects the supplied research handoff; no previous experiment artifacts were available in this repository for independent verification.
