#!/usr/bin/env bash
# Build the standalone Chinese figure appendix or a locally supplied manuscript.
set -euo pipefail
cd "$(dirname "$0")"
name="${1:-gallery}"
if [[ $# == 0 && -f report_zh.tex ]]; then name=report_zh; fi
case "$name" in gallery|report_zh) ;; *) echo "Usage: bash report/run.sh [gallery|report_zh]" >&2; exit 2;; esac
if [[ ! -f "$name.tex" ]]; then
    echo "No local $name.tex. Use 'bash report/run.sh' to reproduce all figures and tables." >&2
    exit 2
fi
py="${PYTHON:-python3}"
tex="${TECTONIC:-tectonic}"
mkdir -p build figures
"$py" assets.py
"$py" fonts.py
rev="${MLREPORT_REVISION:-}"
if [[ -z "$rev" && -e ../.git && -f ../verify.py ]] && command -v git >/dev/null; then
    rev="$(git rev-parse --verify HEAD)"
fi
if [[ -n "$rev" ]]; then
    if [[ ! "$rev" =~ ^[0-9a-f]{40}$ ]]; then echo "Invalid Git revision" >&2; exit 2; fi
    printf '\\newcommand{\\versionid}{\\href{https://github.com/Moraxusio/MLreport/commit/%s}{\\texttt{%s}}}\n' "$rev" "${rev:0:8}" > version.tex
fi
args=(--keep-logs -k -r 3)
if [[ "${OFFLINE:-0}" == 1 ]]; then args+=(-C); fi
if ! "$tex" "${args[@]}" "$name.tex" >"build/$name.outlog" 2>&1; then
    tail -30 "build/$name.outlog" >&2
    exit 1
fi
if grep -E 'Overfull|Underfull|^Missing character|Warning:|^!|undefined references' "$name.log"; then
    echo "Please check $name.log." >&2
    exit 1
fi
echo "Generated $(pwd)/$name.pdf"
