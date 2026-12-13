#!/usr/bin/env bash
# Fetch the three external predictor backends at pinned commits.
#
# Layout (under $RFEVAL_BACKENDS_ROOT, default <repo>/backends):
#   nisqa_repo/              gabrielmittag/NISQA       MIT (weights: CC BY-NC-SA 4.0)
#   dnsmospro_repo/          fcumlin/DNSMOSPro         MIT
#   sig_challenge/           microsoft/sig-Challenge   MIT (model: Git LFS)
#
# Nothing is vendored into git and no weight is committed.
#
# Usage:
#   bash scripts/fetch_models.sh [--check] [--root DIR]
#
# --check verifies an existing installation without touching the network.
set -euo pipefail

NISQA_URL="https://github.com/gabrielmittag/NISQA.git"
NISQA_SHA="fe84f0f252abec382b24367d5b22498a7ce34dbb"

DNSMOSPRO_URL="https://github.com/fcumlin/DNSMOSPro.git"
DNSMOSPRO_SHA="72f0fa4f71a41e70f12718be214665b1bf4fcbec"

SIGMOS_URL="https://github.com/microsoft/sig-Challenge.git"
SIGMOS_SHA="bf4525153b6ed998f19d9e79ff1fd00f55dec42b"
SIGMOS_ONNX="ICASSP2024/sigmos/model-sigmos_1697718653_41d092e8-epo-200.onnx"
SIGMOS_ONNX_SHA256="f939dcc1945055a435565b4369e27dafd0f87df3cea4e2ff6eb81225e52cc53b"
SIGMOS_ONNX_BYTES="26264942"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${RFEVAL_BACKENDS_ROOT:-${REPO_ROOT}/backends}"
CHECK_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --check) CHECK_ONLY=1 ;;
    --root) ROOT="$2"; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "error: unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

say() { printf '%s\n' "$*"; }
fail() { printf 'error: %s\n' "$*" >&2; exit 1; }

clone_at() {
  local url="$1" sha="$2" dest="$3"
  if [ -d "${dest}/.git" ]; then
    local have
    have="$(git -C "$dest" rev-parse HEAD)"
    if [ "$have" != "$sha" ]; then
      fail "$dest is at $have, expected $sha. Remove it and rerun."
    fi
    say "ok: $dest @ $sha"
    return 0
  fi
  if [ "$CHECK_ONLY" = "1" ]; then
    fail "$dest is missing (checked $url @ $sha)"
  fi
  say "cloning $url"
  git clone --quiet "$url" "$dest"
  git -C "$dest" checkout --quiet "$sha"
  local have
  have="$(git -C "$dest" rev-parse HEAD)"
  [ "$have" = "$sha" ] || fail "$dest checked out $have, expected $sha"
  say "ok: $dest @ $sha"
}

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

fetch_sigmos_weights() {
  local dest="$1" onnx="${1}/${SIGMOS_ONNX}"
  if [ -f "$onnx" ] && [ "$(stat -c%s "$onnx")" = "$SIGMOS_ONNX_BYTES" ]; then
    local got
    got="$(sha256_of "$onnx")"
    [ "$got" = "$SIGMOS_ONNX_SHA256" ] || fail "$onnx checksum mismatch: $got"
    say "ok: SIGMOS onnx checksum verified"
    return 0
  fi
  if [ "$CHECK_ONLY" = "1" ]; then
    fail "missing SIGMOS onnx at $onnx"
  fi
  say "fetching SIGMOS onnx (Git LFS)"
  mkdir -p "$(dirname "$onnx")"
  if command -v git-lfs >/dev/null 2>&1; then
    git -C "$dest" lfs pull --include "$SIGMOS_ONNX" || true
  fi
  if [ ! -f "$onnx" ] || [ "$(stat -c%s "$onnx")" = "133" ]; then
    local media
    media="https://media.githubusercontent.com/media/microsoft/sig-Challenge/${SIGMOS_SHA}/${SIGMOS_ONNX}"
    curl -L --fail --silent --show-error -o "$onnx" "$media"
  fi
  local got
  got="$(sha256_of "$onnx")"
  [ "$got" = "$SIGMOS_ONNX_SHA256" ] || fail "SIGMOS onnx checksum mismatch: $got"
  say "ok: SIGMOS onnx checksum verified"
}

say "backends root: $ROOT"
[ "$CHECK_ONLY" = "1" ] || mkdir -p "$ROOT"

clone_at "$NISQA_URL" "$NISQA_SHA" "${ROOT}/nisqa_repo"
for w in nisqa.tar nisqa_tts.tar; do
  [ -f "${ROOT}/nisqa_repo/weights/${w}" ] || fail "missing NISQA weight $w"
done
say "ok: NISQA weights (nisqa.tar, nisqa_tts.tar)"

clone_at "$DNSMOSPRO_URL" "$DNSMOSPRO_SHA" "${ROOT}/dnsmospro_repo"
for d in BVCC NISQA VCC2018; do
  [ -f "${ROOT}/dnsmospro_repo/runs/${d}/model_best.pt" ] \
    || fail "missing DNSMOS-Pro weight runs/${d}/model_best.pt"
done
say "ok: DNSMOS-Pro weights (BVCC, NISQA, VCC2018)"

clone_at "$SIGMOS_URL" "$SIGMOS_SHA" "${ROOT}/sig_challenge"
fetch_sigmos_weights "${ROOT}/sig_challenge"

say ""
say "Backend licenses:"
say "  NISQA          code MIT; model weights CC BY-NC-SA 4.0 (non-commercial)"
say "  DNSMOS-Pro     MIT"
say "  SIGMOS         MIT"
say "done"
