"""SIGMOS (Microsoft P.804 multi-dimensional MOS, ICASSP 2024).

The external package is located through ``SIGMOS_REPO`` (default
``<backends>/sig_challenge/ICASSP2024/sigmos``) and must contain ``sigmos.py`` and its model
files. Sharded: ``--shard I --nshards N``.
"""

from __future__ import annotations

import sys

from .. import paths
from .. import runner_common as rc

COLUMNS = [
    "sigmos_ovrl",
    "sigmos_sig",
    "sigmos_noise",
    "sigmos_col",
    "sigmos_disc",
    "sigmos_loud",
    "sigmos_reverb",
]


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    repo = paths.require_dir(paths.sigmos_repo(), what="SIGMOS repository", env_var="SIGMOS_REPO")
    paths.require_file(repo / "sigmos.py", what="SIGMOS module", env_var="SIGMOS_REPO")
    sys.path.insert(0, str(repo))
    import librosa
    from sigmos import SigMOS  # noqa: E402  (external package)

    model = SigMOS(model_dir=str(repo))
    clips = rc.clip_list(args.corpus, sixteen_k=False)
    with (
        rc.ScoreWriter(f"shards/sigmos_s{shard}", COLUMNS, corpus=args.corpus) as writer,
        rc.FailureLog(f"sigmos_s{shard}", corpus=args.corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards)
        for index, row in enumerate(todo.itertuples(index=False)):
            try:
                audio, _ = librosa.load(row.path, sr=48000)
                result = model.run(audio, sr=None)
                writer.write(
                    row.clip_id,
                    result["MOS_OVRL"],
                    result["MOS_SIG"],
                    result["MOS_NOISE"],
                    result["MOS_COL"],
                    result["MOS_DISC"],
                    result["MOS_LOUD"],
                    result["MOS_REVERB"],
                )
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 100 == 0:
                print(f"sigmos s{shard} {index}/{len(todo)}", flush=True)
    print(f"done sigmos shard {shard} ({failures.count} failures)")


if __name__ == "__main__":
    main()
