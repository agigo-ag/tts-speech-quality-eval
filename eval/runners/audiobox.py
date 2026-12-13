"""Meta AudioBox-Aesthetics: CE/CU/PC/PQ axes on the native-rate clips.

The model expects 44.1 kHz input; this runner therefore reads the ``clips.csv``
paths (not ``wav16k/``). Run it only on corpora staged at 44.1 kHz (TTS-HP);
``scripts/score_all.sh`` skips it for the 16 kHz external corpora.
Sharded: ``--shard I --nshards N``.
"""

from __future__ import annotations

import json

from .. import runner_common as rc

COLUMNS = ["abox_ce", "abox_cu", "abox_pc", "abox_pq"]
BATCH_SIZE = 32


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    from audiobox_aesthetics.infer import initialize_predictor

    predictor = initialize_predictor()
    clips = rc.clip_list(args.corpus, sixteen_k=False)
    name = "audiobox" if nshards == 1 else f"shards/audiobox_g{shard}"
    extra = rc.existing_clip_ids(args.corpus, "audiobox.csv", "shards/audiobox*.csv")
    with (
        rc.ScoreWriter(name, COLUMNS, corpus=args.corpus, extra_done=extra) as writer,
        rc.FailureLog(f"audiobox_g{shard}", corpus=args.corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards).to_dict("records")
        for start in range(0, len(todo), args.batch_size):
            chunk = todo[start : start + args.batch_size]
            try:
                outputs = predictor.forward([{"path": r["path"]} for r in chunk])
            except Exception as exc:
                for record in chunk:
                    failures.write(record["clip_id"], exc)
                continue
            for record, output in zip(chunk, outputs, strict=True):
                try:
                    if isinstance(output, str):
                        output = json.loads(output)
                    writer.write(
                        record["clip_id"],
                        output["CE"],
                        output["CU"],
                        output["PC"],
                        output["PQ"],
                    )
                except Exception as exc:
                    failures.write(record["clip_id"], exc)
            print(f"{start}/{len(todo)}", flush=True)
    print(f"done audiobox shard {shard} ({failures.count} failures)")


if __name__ == "__main__":
    main()
