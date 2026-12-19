#!/usr/bin/env bash
# Render PDF pages to PNG for visual QA:  bash ../shared/render.sh preview/ch03.pdf [first] [last]
# Writes qc/<name>-NN.png (110 dpi). View them with the Read tool.
set -euo pipefail
pdf="$1"; first="${2:-1}"; last="${3:-999}"
name=$(basename "$pdf" .pdf); mkdir -p qc
rm -f qc/${name}-*.png
pdftoppm -png -r 80 -f "$first" -l "$last" "$pdf" "qc/${name}"
ls qc/${name}-*.png
