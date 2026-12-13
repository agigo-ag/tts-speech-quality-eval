#!/usr/bin/env bash
# Preflight the datasets used by the paper.
#
# Usage:
#   bash scripts/fetch_data.sh
#
# Nothing is downloaded here: the staging scripts download the Hugging Face
# corpora themselves and fail with the accept-terms URL when a gate is not
# satisfied. This script checks the environment and prints the manual steps
# for BVCC and SOMOS.
set -euo pipefail

case "${1:-}" in
  -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
esac

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_ROOT="${RFEVAL_DATA_ROOT:-${REPO_ROOT}/data}"
RAW_ROOT="${RFEVAL_RAW_ROOT:-${DATA_ROOT}/raw}"
PYTHON="${PYTHON:-${REPO_ROOT}/scripts/python}"

say() { printf '%s\n' "$*"; }
warn() { printf 'warning: %s\n' "$*" >&2; }

say "data root: $DATA_ROOT"
say "raw root:  $RAW_ROOT"
mkdir -p "$DATA_ROOT" "$RAW_ROOT"

say ""
say "Hugging Face datasets"
say "  TTS-HP        datapointai/tts-human-preferences-large  CC BY 4.0      gated (auto)"
say "  SingMOS-Pro   TangRain/SingMOS-Pro                     CC BY 4.0      public"
say "  SpeechJudge   RMSnow/SpeechJudge-Data                  CC BY-NC 4.0   gated (auto)"
say "  TTS-Arena     typhoon-ai/tts_arena_resynthesized       no license     public"
say ""
say "Accept the terms for gated datasets at:"
say "  https://huggingface.co/datasets/datapointai/tts-human-preferences-large"
say "  https://huggingface.co/datasets/RMSnow/SpeechJudge-Data"
say "then authenticate with:  hf auth login   (or export HF_TOKEN=...)"

if "$PYTHON" -c "import datasets" >/dev/null 2>&1; then
  say "ok: datasets package available"
else
  warn "the datasets package is not importable; run 'make env-mos' first"
fi

if "$PYTHON" -c "from huggingface_hub import HfApi; HfApi().whoami()" >/dev/null 2>&1; then
  say "ok: Hugging Face authentication found"
else
  warn "no Hugging Face authentication found; gated corpora will fail to stage"
fi

say ""
say "Manual corpora"
say "  BVCC (VoiceMOS 2022 main track):"
say "    $RAW_ROOT/bvcc/main/secret_utt_mappings.txt"
say "    $RAW_ROOT/bvcc/main/DATA/sets/{TRAINSET,DEVSET,TESTSET}"
say "    $RAW_ROOT/bvcc/main/DATA/wav/<anon>.wav"
say "  SOMOS:"
say "    $RAW_ROOT/somos/raw_scores_with_metadata/raw_scores_removed_excess_gt.tsv"
say "    $RAW_ROOT/somos/audios/**/*.wav"
say ""
say "Next:  make backends   (pinned predictor repositories)"
say "       make prepare    (stage the corpora)"
