# Research proposal

- `regime_prototype_proposal.pdf`: concise mathematical proposal for sharing, with no references or expected-contribution section.
- `regime_prototype_proposal.tex`: self-contained editable LaTeX source.
- `build.sh` / `Makefile`: repeatable local PDF build; intermediate files stay in `build/`.

From the repository root:

```sh
sh proposal/build.sh
```

Or run `make -C proposal`. The build uses `latexmk` with pdfLaTeX when available, otherwise two pdfLaTeX passes. It needs a standard TeX Live or MacTeX installation with the packages listed at the top of the source. No bibliography tool, downloaded figures, network access, or shell escape is required. For Overleaf, upload the `.tex` file and select pdfLaTeX.

The proposal treats all new methods and results as prospective. The statement about the preceding moving-prototype studies reflects the supplied research handoff; no previous experiment artifacts were available in this repository for independent verification.
