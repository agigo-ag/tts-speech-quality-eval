#!/usr/bin/env bash
# Run the analysis scripts over the staged corpora and score tables.
#
# Usage:
#   bash scripts/analyze_all.sh
#
# Analyses whose inputs are absent are skipped with a message. Set
# STRICT=1 to fail when no analysis could run.
set -euo pipefail

case "${1:-}" in
  -h|--help) sed -n '2,8p' "$0"; exit 0 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-${REPO_ROOT}/scripts/python}"
DATA_ROOT="${RFEVAL_DATA_ROOT:-${REPO_ROOT}/data}"
RESULTS_ROOT="${RFEVAL_RESULTS_ROOT:-${REPO_ROOT}/results}"
STRICT="${STRICT:-0}"

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }

module_exists() {
  "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)" "$1"
}

# Single source of truth: the canonical registry, not a second list here.
read -r -a CANONICAL <<< "$("$PYTHON" -c \
  'from corpora.registry import CANONICAL_NAMES; print(" ".join(CANONICAL_NAMES))')"

RAN=0
SKIPPED=0

run() {
  local module="$1"; shift
  if ! module_exists "$module"; then
    warn "skip $module: module not found"
    SKIPPED=$((SKIPPED + 1))
    return 0
  fi
  say "== $module"
  "$PYTHON" -m "$module" "$@"
  RAN=$((RAN + 1))
}

# TTS-HP headline analysis.
if [ -f "${DATA_ROOT}/ttshp/pairs.csv" ] && [ -f "${DATA_ROOT}/ttshp/scores_all.csv" ]; then
  run eval.analysis.analyze --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT"
else
  warn "skip eval.analysis.analyze: ${DATA_ROOT}/ttshp/pairs.csv or scores_all.csv is missing"
  SKIPPED=$((SKIPPED + 1))
fi

# External corpora present on disk.
EXTERNAL=()
for corpus in "${CANONICAL[@]}"; do
  [ "$corpus" = "ttshp" ] && continue
  if [ -f "${DATA_ROOT}/${corpus}/pairs.csv" ] && [ -f "${DATA_ROOT}/${corpus}/scores_all.csv" ]; then
    EXTERNAL+=("$corpus")
  fi
done
if [ ${#EXTERNAL[@]} -gt 0 ]; then
  run eval.analysis.analyze_external "${EXTERNAL[@]}" --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT"
else
  warn "skip eval.analysis.analyze_external: no external corpus with pairs.csv and scores_all.csv"
  SKIPPED=$((SKIPPED + 1))
fi

if [ -f "${DATA_ROOT}/speechjudge/pairs.csv" ] && [ -f "${DATA_ROOT}/speechjudge/scores_all.csv" ]; then
  run eval.analysis.analyze_speechjudge --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT"
else
  warn "skip eval.analysis.analyze_speechjudge: no staged speechjudge corpus"
  SKIPPED=$((SKIPPED + 1))
fi

if [ -f "${DATA_ROOT}/degradation_control/pairs.csv" ] && [ -f "${DATA_ROOT}/degradation_control/scores_all.csv" ]; then
  run eval.analysis.degradation_analysis --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT"
else
  warn "skip eval.analysis.degradation_analysis: no degradation_control corpus"
  SKIPPED=$((SKIPPED + 1))
fi

if [ -f "${DATA_ROOT}/delivery_control/pairs.csv" ] && [ -f "${DATA_ROOT}/delivery_control/scores_all.csv" ]; then
  run eval.analysis.analyze_delivery --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT"
else
  warn "skip eval.analysis.analyze_delivery: no delivery_control corpus"
  SKIPPED=$((SKIPPED + 1))
fi

HAVE_CORPUS=0
SCORED=()
for corpus in "${CANONICAL[@]}"; do
  if [ -f "${DATA_ROOT}/${corpus}/pairs.csv" ]; then HAVE_CORPUS=1; fi
  if [ -f "${DATA_ROOT}/${corpus}/pairs.csv" ] && [ -f "${DATA_ROOT}/${corpus}/scores_all.csv" ]; then
    SCORED+=("$corpus")
  fi
done
if [ "$HAVE_CORPUS" = "1" ]; then
  run eval.analysis.ceilings --data-root "$DATA_ROOT" --out "${RESULTS_ROOT}/ceilings.csv"
else
  warn "skip ceilings: no staged corpus pairs.csv"
  SKIPPED=$((SKIPPED + 1))
fi

if [ ${#SCORED[@]} -ge 2 ]; then
  run eval.analysis.transfer_matrix --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT" --allow-missing
  run eval.analysis.loco --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT" --allow-missing
else
  warn "skip transfer_matrix/loco: fewer than two corpora have pairs.csv and scores_all.csv"
  SKIPPED=$((SKIPPED + 2))
fi

# Table IV (recipe) reads the ceiling table written above.
if [ -f "${RESULTS_ROOT}/ceilings.csv" ] && [ ${#SCORED[@]} -ge 1 ]; then
  run eval.analysis.recipe_disjoint --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT"
else
  warn "skip eval.analysis.recipe_disjoint: ${RESULTS_ROOT}/ceilings.csv is missing or no corpus is scored"
  SKIPPED=$((SKIPPED + 1))
fi

# Figure 2 (data efficiency) needs staged TTS-HP.
if [ -f "${DATA_ROOT}/ttshp/pairs.csv" ] && [ -f "${DATA_ROOT}/ttshp/scores_all.csv" ]; then
  run eval.analysis.sample_size_study --data-root "$DATA_ROOT" --results-root "$RESULTS_ROOT"
else
  warn "skip sample_size_study: ttshp is not staged"
  SKIPPED=$((SKIPPED + 1))
fi

if [ "$RAN" -eq 0 ]; then
  if [ "$STRICT" = "1" ]; then
    printf 'error: no analysis could run; stage the corpora first\n' >&2
    exit 1
  fi
  warn "no analysis could run; stage the corpora with 'make prepare'"
fi

say "done: $RAN analysis module(s) ran, $SKIPPED skipped"
