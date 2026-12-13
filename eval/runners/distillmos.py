"""Distill-MOS (Microsoft distilled XLS-R quality model) on 16 kHz clips."""

from __future__ import annotations

from .. import runner_common as rc

COLUMNS = ["distillmos"]


def main(argv=None) -> None:
    args = rc.base_parser(__doc__).parse_args(argv)
    import distillmos
    import torch

    device = rc.torch_device()
    model = distillmos.ConvTransformerSQAModel().to(device).eval()
    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with (
        rc.ScoreWriter("distillmos", COLUMNS, corpus=args.corpus) as writer,
        rc.FailureLog("distillmos", corpus=args.corpus) as failures,
    ):
        for index, row in enumerate(clips.itertuples(index=False)):
            if row.clip_id in writer.done:
                continue
            try:
                wav, _ = rc.load_wav(row.path, expected_sr=16000)
                tensor = torch.from_numpy(wav)[None].to(device)
                with torch.no_grad():
                    score = model(tensor).item()
                writer.write(row.clip_id, score)
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 500 == 0:
                print(f"{index}/{len(clips)}", flush=True)
    print(f"done distillmos ({failures.count} failures)")


if __name__ == "__main__":
    main()
