#!/usr/bin/env bash
# Run the predictor battery on staged corpora and merge each corpus's scores.
#
# Usage:
#   bash scripts/score_all.sh [--runners "utmos22 utmosv2 ..."] [corpus ...]
#
# Default corpora: the six canonical corpora; corpora without a staged
# clips.csv are skipped. Default runners: every entry in eval.runners.
# Set RUNNERS_OVERRIDE or --runners to run a subset. Failures are collected and the
# script exits non-zero at the end so a missing predictor is never silent.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-${REPO_ROOT}/scripts/python}"
DATA_ROOT="${RFEVAL_DATA_ROOT:-${REPO_ROOT}/data}"
SCORES_ROOT="${SCORES_ROOT:-${DATA_ROOT}}"

# Single source of truth: the runner registry, not a second list here.
read -r -a ALL_RUNNERS <<< "$("$PYTHON" -c \
  'from eval.runners import RUNNERS; print(" ".join(RUNNERS))')"
RUNNERS=()
CORPORA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --runners) read -r -a RUNNERS <<< "$2"; shift ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    -*) echo "error: unknown option $1" >&2; exit 2 ;;
    *) CORPORA+=("$1") ;;
  esac
  shift
done

if [ ${#RUNNERS[@]} -eq 0 ]; then
  if [ -n "${RUNNERS_OVERRIDE:-}" ]; then
    read -r -a RUNNERS <<< "$RUNNERS_OVERRIDE"
  else
    RUNNERS=("${ALL_RUNNERS[@]}")
  fi
fi

if [ ${#CORPORA[@]} -eq 0 ]; then
  # Single source of truth: the canonical registry, not a second list here.
  read -r -a CORPORA <<< "$("$PYTHON" -c \
    'from corpora.registry import CANONICAL_NAMES; print(" ".join(CANONICAL_NAMES))')"
fi

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

module_exists() {
  "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)" "$1"
}

FAILURES=()
STAGED=0

for corpus in "${CORPORA[@]}"; do
  clips="${DATA_ROOT}/${corpus}/clips.csv"
  if [ ! -f "$clips" ]; then
    say "skip $corpus: no staged clips.csv at $clips"
    continue
  fi
  STAGED=$((STAGED + 1))
  say ""
  say "== $corpus"
  for runner in "${RUNNERS[@]}"; do
    # AudioBox-Aesthetics is trained at 44.1 kHz. Only TTS-HP is staged at its
    # native rate; the five external corpora are staged at 16 kHz, where this
    # model would be scored out of distribution.
    if [ "$runner" = "audiobox" ] && [ "$corpus" != "ttshp" ]; then
      say "-- audiobox (skipped: 44.1 kHz model, $corpus is staged at 16 kHz)"
      continue
    fi
    module="eval.runners.${runner}"
    if ! module_exists "$module"; then
      FAILURES+=("$corpus:$runner (module missing)")
      continue
    fi
    say "-- $runner"
    if ! "$PYTHON" -m "$module" --corpus "$corpus"; then
      FAILURES+=("$corpus:$runner")
    fi
  done
  say "-- merge scores for $corpus"
  if ! "$PYTHON" -m eval.collect_scores \
      --corpus "$corpus" \
      --data-root "$DATA_ROOT" \
      --scores-root "$SCORES_ROOT"; then
    FAILURES+=("$corpus:collect_scores")
  fi
done

if [ "$STAGED" -eq 0 ]; then
  die "no staged corpora under $DATA_ROOT; run 'make prepare' first"
fi

if [ ${#FAILURES[@]} -gt 0 ]; then
  printf 'error: %d predictor job(s) failed:\n' "${#FAILURES[@]}" >&2
  printf '  %s\n' "${FAILURES[@]}" >&2
  exit 1
fi

say "done: raw scores under $SCORES_ROOT, merged tables under $DATA_ROOT"
