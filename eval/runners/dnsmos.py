"""DNSMOS P.835 (SIG/BAK/OVRL) + P.808 via the speechmos package (ONNX, CPU).

Sharded: ``--shard I --nshards N``. Each shard inherits the merged file and
the other shards' clip ids so a rerun with a different shard count is safe.
"""

from __future__ import annotations

from .. import runner_common as rc

COLUMNS = ["dnsmos_ovrl", "dnsmos_sig", "dnsmos_bak", "dnsmos_p808"]


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    from speechmos import dnsmos

    clips = rc.clip_list(args.corpus, sixteen_k=True)
    name = "dnsmos" if nshards == 1 else f"shards/dnsmos_g{shard}"
    extra = rc.existing_clip_ids(args.corpus, "dnsmos.csv", "shards/dnsmos*.csv")
    with (
        rc.ScoreWriter(name, COLUMNS, corpus=args.corpus, extra_done=extra) as writer,
        rc.FailureLog(f"dnsmos_g{shard}", corpus=args.corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards)
        for index, row in enumerate(todo.itertuples(index=False)):
            try:
                wav, _ = rc.load_wav(row.path, expected_sr=16000)
                result = dnsmos.run(wav, sr=16000)
                writer.write(
                    row.clip_id,
                    result["ovrl_mos"],
                    result["sig_mos"],
                    result["bak_mos"],
                    result["p808_mos"],
                )
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 500 == 0:
                print(f"{index}/{len(todo)}", flush=True)
    print(f"done dnsmos shard {shard} ({failures.count} failures)")


if __name__ == "__main__":
    main()
