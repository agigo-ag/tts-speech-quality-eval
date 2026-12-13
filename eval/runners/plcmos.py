"""PLCMOS (Microsoft packet-loss-concealment MOS) via the speechmos package."""

from __future__ import annotations

from .. import runner_common as rc

COLUMNS = ["plcmos"]


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    from speechmos import plcmos

    clips = rc.clip_list(args.corpus, sixteen_k=True)
    name = "plcmos" if nshards == 1 else f"shards/plcmos_g{shard}"
    extra = rc.existing_clip_ids(args.corpus, "plcmos.csv", "shards/plcmos*.csv")
    with (
        rc.ScoreWriter(name, COLUMNS, corpus=args.corpus, extra_done=extra) as writer,
        rc.FailureLog(f"plcmos_g{shard}", corpus=args.corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards)
        for index, row in enumerate(todo.itertuples(index=False)):
            try:
                writer.write(row.clip_id, float(plcmos.run(row.path, sr=16000)["plcmos"]))
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 500 == 0:
                print(f"{index}/{len(todo)}", flush=True)
    print(f"done plcmos shard {shard} ({failures.count} failures)")


if __name__ == "__main__":
    main()
