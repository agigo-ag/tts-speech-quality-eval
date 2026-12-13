"""Classical signal-processing descriptors, reference-free.

Spectral shape, temporal-modulation (syllabic-rate) energy, rhythm and dynamics
features the neural quality metrics were never trained to preserve. Sharded:
``--shard I --nshards N``.
"""

from __future__ import annotations

from .. import runner_common as rc
from ..dsp_features import FIELDS, dsp_features


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with (
        rc.ScoreWriter(f"shards/dsp_s{shard}", FIELDS, corpus=args.corpus) as writer,
        rc.FailureLog(f"dsp_s{shard}", corpus=args.corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards)
        for index, row in enumerate(todo.itertuples(index=False)):
            try:
                wav, sr = rc.load_wav(row.path, expected_sr=16000)
                features = dsp_features(wav, sr)
                writer.write(row.clip_id, *[features[f] for f in FIELDS])
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 200 == 0:
                print(f"dsp s{shard} {index}/{len(todo)}", flush=True)
    print(f"done dsp shard {shard} ({failures.count} failures)")


if __name__ == "__main__":
    main()
