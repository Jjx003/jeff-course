#!/usr/bin/env bash
# Runs INSIDE the container (see build.ps1). Converts SVG figures, then builds.
set -euo pipefail

shopt -s nullglob
for svg in figures/*.svg; do
  pdf="${svg%.svg}.pdf"
  if [ ! -f "$pdf" ] || [ "$svg" -nt "$pdf" ]; then
    echo "svg->pdf: $svg"
    rsvg-convert -f pdf -o "$pdf" "$svg"
  fi
done

latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
