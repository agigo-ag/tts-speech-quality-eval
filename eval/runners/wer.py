"""ASR-based intelligibility: Whisper transcription + WER/CER vs reference text.

Needs a ``clip_id,text`` CSV. ``--texts`` selects it explicitly; by default the
runner looks for ``<corpus>/texts_<corpus>.csv`` then ``<corpus>/transcripts.csv``
and skips the corpus when neither exists. Sharded: ``--shard I --nshards N``.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .. import common
from .. import runner_common as rc

COLUMNS = ["wer", "cer", "n_ref_words"]


def _default_texts(corpus: str) -> Path | None:
    d = common.corpus_dir(corpus)
    for name in (f"texts_{corpus}.csv", "transcripts.csv"):
        candidate = d / name
        if candidate.is_file():
            return candidate
    return None


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    parser.add_argument(
        "--texts",
        default=None,
        help="CSV with clip_id,text columns (default: auto-discover in the corpus)",
    )
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--language", default="en", help="language code or 'auto'")
    parser.add_argument("--beam-size", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="default")
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    texts_path = Path(args.texts) if args.texts else _default_texts(args.corpus)
    if texts_path is None:
        print(f"wer: no reference texts for {args.corpus}; skipping")
        return
    if not texts_path.is_file():
        raise SystemExit(f"texts file not found: {texts_path}")
    texts = pd.read_csv(texts_path, dtype=str).fillna("")
    if not {"clip_id", "text"}.issubset(texts.columns):
        raise SystemExit(f"{texts_path} must have clip_id,text columns")
    reference = dict(zip(texts["clip_id"].astype(str), texts["text"], strict=True))

    import jiwer
    from faster_whisper import WhisperModel

    normalize = jiwer.Compose(
        [
            jiwer.ToLowerCase(),
            jiwer.RemovePunctuation(),
            jiwer.RemoveMultipleSpaces(),
            jiwer.Strip(),
        ]
    )
    language = None if args.language == "auto" else args.language
    model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)

    clips = rc.clip_list(args.corpus, sixteen_k=True)
    skipped = 0
    with (
        rc.ScoreWriter(f"shards/wer_s{shard}", COLUMNS, corpus=args.corpus) as writer,
        rc.FailureLog(f"wer_s{shard}", corpus=args.corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards)
        for index, row in enumerate(todo.itertuples(index=False)):
            clip_id = str(row.clip_id)
            if clip_id not in reference:
                skipped += 1
                continue
            try:
                segments, _ = model.transcribe(
                    row.path,
                    language=language,
                    beam_size=args.beam_size,
                    vad_filter=False,
                )
                hypothesis = normalize(" ".join(segment.text for segment in segments))
                truth = normalize(reference[clip_id])
                if not truth:
                    skipped += 1
                    continue
                writer.write(
                    clip_id,
                    jiwer.wer(truth, hypothesis),
                    jiwer.cer(truth, hypothesis),
                    len(truth.split()),
                )
            except Exception as exc:
                failures.write(clip_id, exc)
            if index % 200 == 0:
                print(f"wer s{shard} {index}/{len(todo)}", flush=True)
    print(f"done wer shard {shard} ({failures.count} failures, {skipped} clips without reference text)")


if __name__ == "__main__":
    main()
