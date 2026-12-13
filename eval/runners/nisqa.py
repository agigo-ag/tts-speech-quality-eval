"""NISQA v2 and NISQA-TTS through the external NISQA checkout.

``NISQA_REPO`` (default ``<backends>/nisqa_repo``) must contain
``run_predict.py`` and ``weights/<model>.tar``. The repo CLI scores a
directory, so the runner hands it a temporary directory of symlinks holding
only the unscored clips, then parses its ``NISQA_results.csv``. ``NISQA_PYTHON``
selects the interpreter used for the CLI (default: the current one).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from .. import paths
from .. import runner_common as rc

MODEL_COLUMNS = {
    "nisqa": ["nisqa_mos", "nisqa_noi", "nisqa_dis", "nisqa_col", "nisqa_loud"],
    "nisqa_tts": ["nisqa_tts"],
}
RESULT_FIELDS = {
    "nisqa": {
        "mos_pred": "nisqa_mos",
        "noi_pred": "nisqa_noi",
        "dis_pred": "nisqa_dis",
        "col_pred": "nisqa_col",
        "loud_pred": "nisqa_loud",
    },
    "nisqa_tts": {"mos_pred": "nisqa_tts"},
}


def _find_results(out_dir: Path) -> Path:
    exact = out_dir / "NISQA_results.csv"
    if exact.is_file():
        return exact
    candidates = sorted(out_dir.glob("*.csv"))
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(f"no NISQA results CSV under {out_dir}")


def _run_cli(
    repo: Path, model: str, data_dir: Path, out_dir: Path, python: str, num_workers: int, batch_size: int
) -> None:
    weights = paths.require_file(
        repo / "weights" / f"{model}.tar",
        what=f"NISQA weights for {model}",
        env_var="NISQA_REPO",
    )
    command = [
        python,
        "run_predict.py",
        "--mode",
        "predict_dir",
        "--pretrained_model",
        str(weights),
        "--data_dir",
        str(data_dir),
        "--num_workers",
        str(num_workers),
        "--bs",
        str(batch_size),
        "--output_dir",
        str(out_dir),
    ]
    subprocess.run(command, cwd=str(repo), check=True)


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__)
    parser.add_argument("--models", default="nisqa,nisqa_tts")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--python",
        default=os.environ.get("NISQA_PYTHON", sys.executable),
        help="interpreter for the NISQA CLI",
    )
    args = parser.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in MODEL_COLUMNS]
    if unknown:
        raise SystemExit(f"unknown NISQA models {unknown}; choose from {list(MODEL_COLUMNS)}")

    repo = paths.require_dir(paths.nisqa_repo(), what="NISQA repository", env_var="NISQA_REPO")
    paths.require_file(repo / "run_predict.py", what="NISQA CLI", env_var="NISQA_REPO")
    clips = rc.clip_list(args.corpus, sixteen_k=True)

    for model in models:
        with (
            rc.ScoreWriter(model, MODEL_COLUMNS[model], corpus=args.corpus) as writer,
            rc.FailureLog(model, corpus=args.corpus) as failures,
        ):
            todo = clips[~clips["clip_id"].astype(str).isin(writer.done)]
            if todo.empty:
                print(f"{model}: nothing to do")
                continue
            print(f"{model}: scoring {len(todo)} clips", flush=True)
            with (
                rc.symlink_subset(todo["path"].tolist()) as data_dir,
                tempfile.TemporaryDirectory(prefix="nisqa_out_") as out_dir,
            ):
                _run_cli(
                    repo,
                    model,
                    data_dir,
                    Path(out_dir),
                    args.python,
                    args.num_workers,
                    args.batch_size,
                )
                results = pd.read_csv(_find_results(Path(out_dir)))
            mapping = RESULT_FIELDS[model]
            for row in results.itertuples(index=False):
                clip_id = Path(str(row.deg)).stem
                try:
                    values = [getattr(row, source) for source in mapping]
                    writer.write(clip_id, *values)
                except Exception as exc:
                    failures.write(clip_id, exc)
    print("done nisqa")


if __name__ == "__main__":
    main()
