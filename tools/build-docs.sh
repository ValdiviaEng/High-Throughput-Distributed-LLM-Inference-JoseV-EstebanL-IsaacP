#!/bin/bash
# Build report/report.pdf and presentation/slides.pdf from their LaTeX sources.
#
# Needs: a TeX Live with latexmk, pdflatex, beamer, pgfplots and TikZ. The plot data in
# report/data/*.csv comes from the committed evidence. Pass --data to regenerate
# the benchmark, request phases and paired KV scrape data before the build.
#
#   tools/build-docs.sh                 # both PDFs
#   tools/build-docs.sh report          # only the report
#   tools/build-docs.sh slides          # only the slides
#   tools/build-docs.sh --data [what]   # export report/data/*.csv first
#
# A slides build also runs tools/build-notes.py: presentation/notes.md becomes slides.pdfpc
# (pdfpc and Podium) and, when python-pptx is installed, slides.pptx. Set PYTHON to choose
# the interpreter, for example PYTHON=.venv/bin/python.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT

if [[ ${1:-} == --data ]]; then
    python3 "$root/tools/export_plot_data.py"
    python3 "$root/tools/export_phase_data.py"
    mkdir "$build/manifests" "$build/rtx"
    tar -xJf "$root/evidence/final-benchmark/matched-cohort/matched-cohort-manifests.tar.xz" -C "$build/manifests"
    tar -xJf "$root/evidence/rtx-followup/rtx-followup-runs.tar.xz" -C "$build/rtx"
    python3 "$root/tools/verify_followup.py" "$build/rtx" "$build/manifests/manifest-1.json" \
        --plot-data --json "$build/rtx-check.json"
    cmp "$build/rtx-check.json" "$root/evidence/rtx-followup/rtx-followup-followup-rtx-check.json"
    shift
fi
what=${1:-all}

command -v latexmk >/dev/null || { echo "latexmk not found" >&2; exit 1; }

# latexmk runs in the source folder (relative \input paths); aux files go to $build.
make_pdf() {  # folder, main file stem
    (cd "$root/$1" && latexmk -pdf -interaction=nonstopmode -halt-on-error \
        -outdir="$build/$2" "$2.tex" >"$build/$2.log" 2>&1) || {
        grep -E '^!' -A5 "$build/$2/$2.log" >&2 || tail -20 "$build/$2.log" >&2
        echo "build of $1/$2.tex failed" >&2; exit 1; }
    cp "$build/$2/$2.pdf" "$root/$1/$2.pdf"
    echo "$1/$2.pdf: $(pdfinfo "$root/$1/$2.pdf" 2>/dev/null | awk '/^Pages/{print $2}') pages"
}

[[ $what == all || $what == report ]] && make_pdf report report
if [[ $what == all || $what == slides ]]; then
    make_pdf presentation slides
    "${PYTHON:-python3}" "$root/tools/build-notes.py"
fi
exit 0
