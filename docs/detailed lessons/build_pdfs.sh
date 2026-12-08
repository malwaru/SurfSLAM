#!/bin/sh
set -eu

cd "$(dirname "$0")"

for source in figures/*.dot; do
    dot -Tpng -Gdpi=160 "$source" -o "${source%.dot}.png"
done
convert -background white -density 160 figures/02_stereo.svg -resize 1600x figures/02_stereo.png

set --
if [ -n "${PANDOC_DATA_DIR:-}" ]; then
    set -- "--data-dir=$PANDOC_DATA_DIR"
fi

for source in README.md 00_overview.md 01_frames_and_optimization.md \
    02_stereo_and_training.md 03_sensor_fusion.md 04_registration.md \
    05_gating_and_optimization.md 06_mapping_and_evaluation.md; do
    pandoc "$source" "$@" -f markdown-implicit_figures \
        --lua-filter=pdf/links.lua --include-in-header=pdf/header.tex \
        --pdf-engine=xelatex -V geometry:margin=22mm \
        -V mainfont='DejaVu Serif' -V monofont='DejaVu Sans Mono' \
        -V fontsize=10pt -V papersize=a4 -V colorlinks=true \
        -o "${source%.md}.pdf"
done
