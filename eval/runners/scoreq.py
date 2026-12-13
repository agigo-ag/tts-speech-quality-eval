"""SCOREQ no-reference mode on 16 kHz clips.

Runs one domain (``--domain synthetic`` or ``--domain natural``) or both by
default. Sharded with ``--shard I --nshards N``. NR mode returns a MOS
(higher is better).
"""

from __future__ import annotations

from .. import runner_common as rc


def _run_domain(corpus: str, domain: str, shard: int, nshards: int) -> None:
    import scoreq

    clips = rc.clip_list(corpus, sixteen_k=True)
    column = f"scoreq_{domain}"
    extra = rc.existing_clip_ids(corpus, f"{column}.csv", f"shards/scoreq_{domain}*.csv")
    name = f"shards/scoreq_{domain}_g{shard}"
    with (
        rc.ScoreWriter(name, [column], corpus=corpus, extra_done=extra) as writer,
        rc.FailureLog(f"scoreq_{domain}_g{shard}", corpus=corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards)
        if todo.empty:
            print(f"{domain}: nothing to do")
            return
        model = scoreq.Scoreq(data_domain=domain, mode="nr")
        for index, row in enumerate(todo.itertuples(index=False)):
            try:
                score = float(model.predict(test_path=row.path, ref_path=None))
                writer.write(row.clip_id, score)
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 100 == 0:
                print(f"{domain} s{shard} {index}/{len(todo)}", flush=True)
    print(f"done scoreq_{domain} shard {shard} ({failures.count} failures)")


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    parser.add_argument("--domain", default="both", choices=["synthetic", "natural", "both"])
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    domains = ["synthetic", "natural"] if args.domain == "both" else [args.domain]
    for domain in domains:
        _run_domain(args.corpus, domain, shard, nshards)


if __name__ == "__main__":
    main()
