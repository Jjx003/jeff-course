#!/usr/bin/env bash
# Build one volume. Run from the volume directory (e.g. ml-series/vol01-...):
#   bash ../shared/build.sh            # full book -> main.pdf
#   bash ../shared/build.sh ch03       # one chapter preview -> preview/ch03.pdf
# Works natively (TeX Live + python3 with matplotlib/numpy) or inside Docker
# (see ../shared/Dockerfile and ../shared/build.ps1).
set -euo pipefail
shopt -s nullglob

# 1. Figure scripts: figures/src/*.py -> figures/*.pdf (only when stale).
pattern="figures/src/*.py"
[ $# -ge 1 ] && pattern="figures/src/${1}_*.py"   # chapter preview: only its own scripts
for py in $pattern; do
  base="$(basename "$py" .py)"
  # a script may emit several PDFs; re-run if the script is newer than its stamp
  stamp="figures/src/.${base}.stamp"
  if [ ! -f "$stamp" ] || [ "$py" -nt "$stamp" ] || [ ../shared/lmstyle.py -nt "$stamp" ]; then
    echo "figure: $py"
    python3 "$py" && touch "$stamp"
  fi
done
# 2. SVG -> PDF.
for svg in figures/*.svg; do
  pdf="${svg%.svg}.pdf"
  if [ ! -f "$pdf" ] || [ "$svg" -nt "$pdf" ]; then
    rsvg-convert -f pdf -o "$pdf" "$svg"
  fi
done

if [ $# -ge 1 ]; then
  # 3a. Single-chapter preview.
  ch="$1"; src=chapters/${ch}.tex
  mkdir -p preview
  accent=$(grep -oP '\\newcommand\{\\volaccent\}\{\K[0-9A-Fa-f]{6}' main.tex)
  num=$((10#${ch#ch}))
  cat > preview/${ch}.tex <<TEX
\\documentclass[12pt, oneside, open=any, numbers=noenddot]{scrbook}
\\newcommand{\\volaccent}{${accent}}
\\input{../shared/preamble}
\\graphicspath{{figures/}}
\\begin{document}
\\setcounter{chapter}{$((num-1))}
\\input{${src}}
\\end{document}
TEX
  # compile from the volume dir so relative paths resolve
  latexmk -pdf -interaction=nonstopmode -halt-on-error \
    -outdir=preview -jobname=${ch} preview/${ch}.tex >/dev/null || {
      echo "BUILD FAILED — tail of log:"; grep -n -A6 '^!' preview/${ch}.log | head -40; exit 1; }
  echo "OK: preview/${ch}.pdf ($(pdfinfo preview/${ch}.pdf 2>/dev/null | grep Pages | awk '{print $2}') pages)"
  grep -E 'Overfull \\hbox \(([1-9][0-9]+)' preview/${ch}.log | head -10 || true
  grep -E 'undefined|Undefined' preview/${ch}.log | grep -v 'ch:\|vol' | head -10 || true
else
  # 3b. Full book.
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null || {
      echo "BUILD FAILED — tail of log:"; grep -n -A6 '^!' main.log | head -40; exit 1; }
  echo "OK: main.pdf ($(pdfinfo main.pdf 2>/dev/null | grep Pages | awk '{print $2}') pages)"
  grep -E 'Overfull \\hbox \(([1-9][0-9]+)' main.log | head -20 || true
fi
