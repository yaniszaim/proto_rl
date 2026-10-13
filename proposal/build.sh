#!/bin/sh
# Compile the self-contained LaTeX proposal. No network or shell escape is used.
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
mkdir -p build
if command -v latexmk >/dev/null 2>&1; then
    latexmk -pdf -latexoption=-no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error \
        -outdir=build regime_prototype_proposal.tex
elif command -v pdflatex >/dev/null 2>&1; then
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error \
        -output-directory=build regime_prototype_proposal.tex
    pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error \
        -output-directory=build regime_prototype_proposal.tex
else
    printf '%s\n' 'A TeX distribution with latexmk or pdflatex is required.' >&2
    exit 1
fi
cp build/regime_prototype_proposal.pdf regime_prototype_proposal.pdf
printf '%s\n' 'Built proposal/regime_prototype_proposal.pdf'
