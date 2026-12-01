#!/usr/bin/env bash
# Build the single hand-in PDF: report + decision statement + resume line.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p latex_build
latexmk -pdf -interaction=nonstopmode -outdir=latex_build report.tex
latexmk -pdf -interaction=nonstopmode -outdir=latex_build decision.tex
latexmk -pdf -interaction=nonstopmode -outdir=latex_build resume_line.tex
# Combine if pdfunite is available; otherwise open the three PDFs manually.
if command -v pdfunite >/dev/null 2>&1; then
  pdfunite latex_build/report.pdf latex_build/decision.pdf latex_build/resume_line.pdf \
    latex_build/project2_submission.pdf
  echo "wrote latex_build/project2_submission.pdf"
else
  echo "built report.pdf decision.pdf resume_line.pdf in latex_build/"
  echo "combine them into one PDF for Canvas (add repo URL + video link on page 1)"
fi
