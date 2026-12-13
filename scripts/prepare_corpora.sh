#!/usr/bin/env bash
# Stage the paper's corpora into $RFEVAL_DATA_ROOT.
#
# Usage:
#   bash scripts/prepare_corpora.sh [options] [corpus ...]
#
# Corpora: ttshp singmos speechjudge ttsarena bvcc somos (default: all six).
#
# Options:
#   --loudnorm     also write a -23 LUFS copy under $RFEVAL_DATA_ROOT/norm
#   --controls     stage the delivery and degradation control pairs from TTS-HP
#   --no-verify    skip the final verify pass
#
# The paper's score tables were produced from the plain 16 kHz tree. The
# paper describes a common -23 LUFS normalization; use --loudnorm to build it
# and score it with RFEVAL_DATA_ROOT=$RFEVAL_DATA_ROOT/norm.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"
PYTHON="${PYTHON:-${REPO_ROOT}/scripts/python}"
DATA_ROOT="${RFEVAL_DATA_ROOT:-${REPO_ROOT}/data}"
RAW_ROOT="${RFEVAL_RAW_ROOT:-${DATA_ROOT}/raw}"

LOUDNORM=0
CONTROLS=0
VERIFY=1
CORPORA=()

while [ $# -gt 0 ]; do
  case "$1" in
    --loudnorm) LOUDNORM=1 ;;
    --controls) CONTROLS=1 ;;
    --no-verify) VERIFY=0 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    -*) echo "error: unknown option $1" >&2; exit 2 ;;
    *) CORPORA+=("$1") ;;
  esac
  shift
done

if [ ${#CORPORA[@]} -eq 0 ]; then
  # Single source of truth: the canonical registry, not a second list here.
  read -r -a CORPORA <<< "$("$PYTHON" -c \
    'from corpora.registry import CANONICAL_NAMES; print(" ".join(CANONICAL_NAMES))')"
fi

say() { printf '%s\n' "$*"; }
die() { printf 'error: %s\n' "$*" >&2; exit 1; }

need_module() {
  "$PYTHON" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec(sys.argv[1]) else 1)" "$1" \
    || die "module $1 is missing; this checkout is incomplete"
}

run_stage() {
  local corpus="$1"
  case "$corpus" in
    ttshp)
      need_module corpora.export_ttshp
      need_module corpora.resample_16k
      say "== ttshp: export and resample"
      "$PYTHON" -m corpora.export_ttshp
      "$PYTHON" -m corpora.resample_16k --corpus ttshp
      ;;
    singmos)
      need_module corpora.stage_singmos
      say "== singmos: stage"
      "$PYTHON" -m corpora.stage_singmos
      ;;
    speechjudge)
      need_module corpora.stage_speechjudge
      say "== speechjudge: stage"
      "$PYTHON" -m corpora.stage_speechjudge
      ;;
    ttsarena)
      need_module corpora.stage_ttsarena
      say "== ttsarena: stage"
      "$PYTHON" -m corpora.stage_ttsarena
      ;;
    bvcc)
      need_module corpora.stage_bvcc
      say "== bvcc: stage from $RAW_ROOT/bvcc"
      "$PYTHON" -m corpora.stage_bvcc
      ;;
    somos)
      need_module corpora.stage_somos
      say "== somos: stage from $RAW_ROOT/somos"
      "$PYTHON" -m corpora.stage_somos
      ;;
    *)
      die "unknown corpus '$corpus'; expected one of: ttshp singmos speechjudge ttsarena bvcc somos"
      ;;
  esac

  if [ "$LOUDNORM" = "1" ]; then
    need_module corpora.stage_loudnorm
    say "== $corpus: loudness normalization (-23 LUFS)"
    "$PYTHON" -m corpora.stage_loudnorm --corpus "$corpus" --lufs -23
  fi
}

for corpus in "${CORPORA[@]}"; do
  run_stage "$corpus"
done

if [ "$CONTROLS" = "1" ]; then
  need_module corpora.stage_delivery
  need_module corpora.stage_degradation
  say "== controls: delivery and degradation pairs from ttshp"
  "$PYTHON" -m corpora.stage_delivery
  "$PYTHON" -m corpora.stage_degradation
fi

if [ "$VERIFY" = "1" ]; then
  need_module corpora.verify
  say "== verify"
  "$PYTHON" -m corpora.verify
fi

say "done: corpora staged under $DATA_ROOT"
