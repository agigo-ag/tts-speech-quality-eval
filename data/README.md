# Data

This repository does not redistribute corpus audio, model weights or
non-commercial datasets. It stages them from their upstream sources into a
local data root, and it releases the figures under `results/`.

The canonical corpus registry is [`corpora/registry.py`](../corpora/registry.py).
The corpus set is defined only there; the YAML files in `configs/` are a
readable copy that no script reads.

## Folder contents

- `sources.yaml` — download entry point for each corpus (source, revision,
  access, staging command).
- `README.md` — this guide: paths, gated access, raw layouts, staging and
  verification.

## Quick start

```bash
make data                        # preflight gated corpora and authentication
make prepare CORPORA=ttshp       # stage one corpus
make score CORPORA=ttshp         # run the predictor battery
```

## Paths

Every path is an environment variable with a repo-relative default.

| Variable | Default | Meaning |
|---|---|---|
| `RFEVAL_DATA_ROOT` | `<repo>/data` | staged corpora and merged score tables |
| `RFEVAL_RAW_ROOT` | `<data>/raw` | downloaded or manually placed raw data |
| `RFEVAL_RESULTS_ROOT` | `<repo>/results` | released and regenerated artifacts |
| `RFEVAL_BACKENDS_ROOT` | `<repo>/backends` | pinned external predictor repositories |
| `SCORES_ROOT` | `RFEVAL_DATA_ROOT` | raw per-corpus predictor score files; the merged `scores_all.csv` stays under `RFEVAL_DATA_ROOT` |
| `HF_TOKEN` | — | Hugging Face token for gated datasets |

## Corpora

Table I of the paper evaluates six corpora, ordered by audible synthesis
quality. Pairs are same-text cross-system comparisons; the target is a
clip-level MOS difference (M) or a human majority vote (V).

| Corpus | Quality | Systems | Clips | Pairs | Target | Source | Revision | Gate | License |
|---|---|---|---:|---:|---|---|---|---|---|
| BVCC | artifact-rich | 187 | 3.4k | 27.8k | M | VoiceMOS 2022 main track (manual) | — | manual | Challenge terms; audio not redistributed |
| SOMOS | artifact-rich | 200 | 20k | 89k | M | SOMOS corpus (manual) | — | manual | CC BY-NC-SA 4.0; audio not redistributed |
| SingMOS | singing | — | 8.0k | 37.7k | M | `TangRain/SingMOS-Pro` | `9e83332dc481752ce17146ced86aa68da0bd84aa` | none | CC BY 4.0 |
| SpeechJudge | defect-free | many | 15.3k | 7.6k | V | `RMSnow/SpeechJudge-Data` | `9adfa017dd88b450e437eba7c7a51538e3123a3f` | auto | CC BY-NC 4.0; audio not redistributed |
| TTS-Arena | defect-free | many | 10.5k | 5.2k | V | `typhoon-ai/tts_arena_resynthesized` | `7d335be4144d2afec77f948f1fbb0357b0b84ce5` | none | No license stated by the dataset card; audio not redistributed |
| TTS-HP | defect-free | 4 | 5.4k | 2.7k | V | `datapointai/tts-human-preferences-large` | `a26a3e138a286ea0486933eb2e1d5cbbd482da1a` | auto | CC BY 4.0 |

Notes:

- TTS-HP has 15 forced-choice votes per pair and 18 voices across four
  commercial systems.
- SpeechJudge counts are the paper's; the staged subset depends on the shard
  list (`--dev-shards 6 --other-shards 24` is the paper subset).
- The paper cites SingMOS; the released pipeline stages `TangRain/SingMOS-Pro`
  (2025).
- TTSDS2 is not part of the paper's benchmark. It is deliberately absent from
  the registry and from the release.
- The TTS-Arena card states no license. Check the upstream terms before any
  redistribution; this repository only ships code and figures.

## Access and staging

Gated datasets require accepting the terms on the Hub and authenticating:

```bash
hf auth login          # or: export HF_TOKEN=...
```

- TTS-HP: <https://huggingface.co/datasets/datapointai/tts-human-preferences-large>
- SpeechJudge-Data: <https://huggingface.co/datasets/RMSnow/SpeechJudge-Data>

The staging scripts fail with this instruction when a gated download is
rejected; they never write empty pairs silently.

```bash
# TTS-HP: pairs, clips, texts and native-rate wavs
python -m corpora.export_ttshp
python -m corpora.resample_16k --corpus ttshp

# Hugging Face corpora
python -m corpora.stage_singmos
python -m corpora.stage_speechjudge
python -m corpora.stage_ttsarena

# Manually downloaded corpora
python -m corpora.stage_bvcc
python -m corpora.stage_somos

# Loudness normalization and positive controls
python -m corpora.stage_loudnorm --corpus all --lufs -23
python -m corpora.stage_delivery
python -m corpora.stage_degradation

# Counts, audio headers and hashes; writes results/manifest.json
python -m corpora.verify --strict
```

The wrapper `bash scripts/prepare_corpora.sh` runs the sequence for the corpora
you name (default: all six); the manual corpora must be in place first.

### Manual corpora

BVCC (VoiceMOS 2022 main track; see the Zenodo record linked from the challenge
page):

```
<raw>/bvcc/main/secret_utt_mappings.txt
<raw>/bvcc/main/DATA/sets/{TRAINSET,DEVSET,TESTSET}
<raw>/bvcc/main/DATA/wav/<anon>.wav
```

SOMOS:

```
<raw>/somos/raw_scores_with_metadata/raw_scores_removed_excess_gt.tsv
<raw>/somos/audios/**/*.wav
```

### Staged layout

Each corpus lives at `<data root>/<name>/`:

```
pairs.csv        pair_id, clip_a, clip_b, human target, grouping metadata
clips.csv        clip_id, path (relative to the corpus dir), sr, dur_s
scores_all.csv   one row per clip (or per pair side for TTS-HP) + metric columns
wav16k/          16 kHz mono audio, never committed
mos.csv          clip-level MOS (MOS corpora)
transcripts.csv  clip_id -> text (where the corpus ships text)
```

TTS-HP additionally keeps native-rate `wav/` and `clips.csv`, plus
`clips16k.csv` from `resample_16k.py`. Most predictor runners read
`wav16k/<clip_id>.wav`; AudioBox-Aesthetics and SIGMOS read the `clips.csv`
paths instead, which are the native-rate `wav/` files for TTS-HP. Score
tables are merged into `scores_all.csv`.

`pairs.csv` targets are `votes_a`/`votes_b` (plus `num_annotations` for TTS-HP)
for vote corpora, `mos_a`/`mos_b` for MOS corpora, with `sys_a`/`sys_b`
(MOS corpora), `a_voice_id`/`b_voice_id` (TTS-HP) or clip ids as grouping keys.

## Preprocessing

All audio is 16 kHz mono except TTS-HP's native-rate `wav/`. The paper
describes a common loudness normalization to -23 LUFS; `stage_loudnorm.py`
implements it as an explicit stage and writes a parallel data root,
`<data root>/norm/<corpus>/`. The paper's score tables were produced from the
plain 16 kHz tree; run `make score analyze` with
`RFEVAL_DATA_ROOT=<data root>/norm RFEVAL_RESULTS_ROOT=<results>/norm` to score
the normalized variant into a separate results directory.

## Released artifacts

`results/` contains the figures released with the paper. The transfer and
coverage analyses cover only the six registered corpora; corpora that appeared
in expanded exploratory appendix runs but are not part of the benchmark are not
registered and not released.

No corpus audio is redistributed. The released figures are under `results/`;
their licenses are recorded in [`NOTICE`](../NOTICE).

## Provenance and checksums

`python -m corpora.verify --strict` writes `<results>/manifest.json` with, per
corpus: source, pinned revision, license, gate, clip/pair/confident-pair
counts, sampled audio header checks and SHA-256 of `pairs.csv`, `clips.csv` and
`scores_all.csv`. Table I reads that manifest, so corpus counts in the paper
tables are never typed by hand. This corpus manifest is separate from the
released figures in `results/`.

External predictor repositories are pinned by commit and fetched by
[`scripts/fetch_models.sh`](../scripts/fetch_models.sh); the SIGMOS ONNX model
checksum is verified there. The corpus manifest is generated locally by
`corpora.verify` and is not shipped.

## What is not redistributed

- Corpus audio (TTS-HP, SpeechJudge, SingMOS-Pro, TTS-Arena, BVCC, SOMOS) and
  any transcript or annotation file from those corpora.
- Predictor weights whose licenses are non-commercial (NISQA).
