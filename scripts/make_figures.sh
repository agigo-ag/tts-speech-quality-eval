#!/usr/bin/env bash
# Rebuild the paper tables and figures from the regenerated CSVs.
#
# Usage:
#   bash scripts/make_figures.sh [tables|figures|all]
#
# Modules live in eval/analysis/figures/. They read RFEVAL_RESULTS_ROOT and write
# into the same tree. Missing modules are reported and skipped, so a partial
# checkout still builds what it can.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-${REPO_ROOT}/scripts/python}"
MODE="${1:-all}"
STRICT="${STRICT:-0}"

TABLES=(
  eval.analysis.figures.make_table1
  eval.analysis.figures.make_heatmap_table
  eval.analysis.figures.make_table3
  eval.analysis.figures.make_table4
)
FIGURES=(
  eval.analysis.figures.fig_ceiling
  eval.analysis.figures.fig1_composite
  eval.analysis.figures.fig2_data_efficiency
  eval.analysis.figures.make_paper_figures
)

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }

module_exists() {
  "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)" "$1"
}

RAN=0
SKIPPED=0
FAILED=()

run() {
  local module="$1"
  shift
  local args=("$@")
  if ! module_exists "$module"; then
    warn "skip $module: module not found"
    SKIPPED=$((SKIPPED + 1))
    return 0
  fi
  if [ "$module" = "eval.analysis.figures.make_paper_figures" ]; then
    args+=(--allow-partial)
  fi
  say "== $module"
  local status=0
  "$PYTHON" -m "$module" "${args[@]}" || status=$?
  if [ "$status" -eq 0 ]; then
    RAN=$((RAN + 1))
  elif [ "$status" -eq 3 ]; then
    warn "skip $module: inputs are not staged"
    SKIPPED=$((SKIPPED + 1))
  else
    warn "$module did not produce its output (missing input or error)"
    FAILED+=("$module")
  fi
}

case "$MODE" in
  -h|--help) sed -n '2,9p' "$0"; exit 0 ;;
  tables) for m in "${TABLES[@]}"; do run "$m"; done ;;
  figures) for m in "${FIGURES[@]}"; do run "$m"; done ;;
  all)
    for m in "${TABLES[@]}" "${FIGURES[@]}"; do run "$m"; done
    ;;
  *) echo "error: mode must be tables, figures or all" >&2; exit 2 ;;
esac

say "done: $RAN module(s) ran, $SKIPPED skipped, ${#FAILED[@]} failed"
if [ ${#FAILED[@]} -gt 0 ]; then
  printf '  %s\n' "${FAILED[@]}" >&2
  if [ "$STRICT" = "1" ]; then
    exit 1
  fi
  say "the released figures remain under results/"
fi
