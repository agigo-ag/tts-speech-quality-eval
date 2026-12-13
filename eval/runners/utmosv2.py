"""UTMOSv2 (sarulab-speech, VoiceMOS 2024 winner) on 16 kHz clips.

UTMOSv2 exposes a directory-level ``predict``; the runner hands it a temporary
directory of symlinks containing only the clips that are not scored yet, which
keeps the CSV resumable without rescoring the whole corpus.
"""

from __future__ import annotations

from pathlib import Path

from .. import runner_common as rc

COLUMNS = ["utmosv2"]


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__)
    parser.add_argument("--num-workers", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args(argv)

    import utmosv2

    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with rc.ScoreWriter("utmosv2", COLUMNS, corpus=args.corpus) as writer:
        todo = clips[~clips["clip_id"].astype(str).isin(writer.done)]
        if todo.empty:
            print("nothing to do")
            return
        print(f"scoring {len(todo)} clips", flush=True)
        with rc.symlink_subset(todo["path"].tolist()) as tmpdir:
            model = utmosv2.create_model(pretrained=True)
            predictions = model.predict(
                input_dir=str(tmpdir),
                verbose=True,
                num_workers=args.num_workers,
                batch_size=args.batch_size,
            )
        for prediction in predictions:
            clip_id = Path(prediction["file_path"]).stem
            writer.write(clip_id, prediction["predicted_mos"])
    print("done utmosv2")


if __name__ == "__main__":
    main()
