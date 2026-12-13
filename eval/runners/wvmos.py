"""WV-MOS (wav2vec2-based MOS, Andreev et al.) on 16 kHz clips."""

from __future__ import annotations

from .. import runner_common as rc

COLUMNS = ["wvmos"]


def main(argv=None) -> None:
    args = rc.base_parser(__doc__).parse_args(argv)
    import torch
    from wvmos import get_wvmos

    model = get_wvmos(cuda=torch.cuda.is_available())
    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with (
        rc.ScoreWriter("wvmos", COLUMNS, corpus=args.corpus) as writer,
        rc.FailureLog("wvmos", corpus=args.corpus) as failures,
    ):
        for index, row in enumerate(clips.itertuples(index=False)):
            if row.clip_id in writer.done:
                continue
            try:
                writer.write(row.clip_id, float(model.calculate_one(row.path)))
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 500 == 0:
                print(f"{index}/{len(clips)}", flush=True)
    print(f"done wvmos ({failures.count} failures)")


if __name__ == "__main__":
    main()
