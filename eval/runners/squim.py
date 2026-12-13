"""torchaudio SQUIM objective: reference-free STOI / PESQ / SI-SDR estimates."""

from __future__ import annotations

from .. import runner_common as rc

COLUMNS = ["squim_stoi", "squim_pesq", "squim_sisdr"]


def main(argv=None) -> None:
    args = rc.base_parser(__doc__).parse_args(argv)
    import torch
    import torchaudio

    device = rc.torch_device()
    model = torchaudio.pipelines.SQUIM_OBJECTIVE.get_model().to(device).eval()
    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with (
        rc.ScoreWriter("squim", COLUMNS, corpus=args.corpus) as writer,
        rc.FailureLog("squim", corpus=args.corpus) as failures,
    ):
        for index, row in enumerate(clips.itertuples(index=False)):
            if row.clip_id in writer.done:
                continue
            try:
                wav, _ = rc.load_wav(row.path, expected_sr=16000)
                tensor = torch.from_numpy(wav)[None].to(device)
                with torch.no_grad():
                    stoi, pesq, sisdr = model(tensor)
                writer.write(row.clip_id, stoi.item(), pesq.item(), sisdr.item())
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 500 == 0:
                print(f"{index}/{len(clips)}", flush=True)
    print(f"done squim ({failures.count} failures)")


if __name__ == "__main__":
    main()
