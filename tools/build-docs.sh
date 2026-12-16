#!/bin/bash
# Build report/report.pdf and presentation/slides.pdf from their LaTeX sources.
#
# Needs: a TeX Live with latexmk, pdflatex, beamer, pgfplots and TikZ. The plot data in
# report/data/*.csv is exported from the committed evidence by tools/export_plot_data.py
# (standard library only); pass --data to export it again before the build.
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
