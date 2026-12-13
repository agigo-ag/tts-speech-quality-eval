"""UTMOS22-strong (tarepan/SpeechMOS torch hub) on 16 kHz clips."""

from __future__ import annotations

from .. import runner_common as rc

COLUMNS = ["utmos22"]


def main(argv=None) -> None:
    args = rc.base_parser(__doc__).parse_args(argv)
    import torch

    device = rc.torch_device()
    model = (
        torch.hub.load(
            "tarepan/SpeechMOS:ed25eacbfa42b99156c36ebec67a733b5dbb9b79",
            "utmos22_strong",
            trust_repo=True,
        )
        .to(device)
        .eval()
    )
    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with (
        rc.ScoreWriter("utmos22", COLUMNS, corpus=args.corpus) as writer,
        rc.FailureLog("utmos22", corpus=args.corpus) as failures,
    ):
        for index, row in enumerate(clips.itertuples(index=False)):
            if row.clip_id in writer.done:
                continue
            try:
                wav, sr = rc.load_wav(row.path, expected_sr=16000)
                tensor = torch.from_numpy(wav)[None].to(device)
                with torch.no_grad():
                    score = model(tensor, sr).item()
                writer.write(row.clip_id, score)
            except Exception as exc:  # keep the battery running; log and retry next run
                failures.write(row.clip_id, exc)
            if index % 500 == 0:
                print(f"{index}/{len(clips)}", flush=True)
    print(f"done utmos22 ({failures.count} failures)")


if __name__ == "__main__":
    main()
