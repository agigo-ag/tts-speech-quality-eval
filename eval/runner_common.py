"""Shared helpers for predictor runners: clip lists, resume, sharding, failures.

A runner is expected to be importable without its third-party model package
installed; heavy imports belong inside ``main``/``build_model``. The shared
command line is ``--corpus NAME`` plus ``--shard I --nshards N`` for runners
that can be split across CPU workers.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

from . import common, paths


def base_parser(description: str, *, shards: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--corpus",
        required=True,
        help="staged corpus name (a directory under RFEVAL_DATA_ROOT)",
    )
    if shards:
        parser.add_argument("--shard", type=int, default=0, help="shard index")
        parser.add_argument("--nshards", type=int, default=1, help="number of shards")
    return parser


def validate_shard(shard: int, nshards: int) -> tuple[int, int]:
    if nshards < 1:
        raise SystemExit("--nshards must be >= 1")
    if not 0 <= shard < nshards:
        raise SystemExit(f"--shard must be in [0, {nshards})")
    return shard, nshards


def clip_list(
    corpus: str,
    *,
    sixteen_k: bool = False,
    root: Path | str | None = None,
) -> pd.DataFrame:
    """Load the corpus clip table with resolved audio paths.

    ``sixteen_k=True`` points every row at ``wav16k/<clip_id>.wav`` and fails
    early when that directory has not been produced yet.
    """
    clips = common.load_clips(corpus, root=root).copy()
    d = common.corpus_dir(corpus, root=root)
    if sixteen_k:
        wav_dir = d / "wav16k"
        clips["path"] = [str(_under(wav_dir, f"{cid}.wav")) for cid in clips["clip_id"]]
        missing = [p for p in clips["path"] if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} clips missing from {wav_dir} "
                f"(first: {missing[0]}); run "
                f"`python -m corpora.resample_16k --corpus {corpus}` first"
            )
    else:
        clips["path"] = [str(_under(d, p)) for p in clips["path"]]
    return clips


def _under(base: Path, part: str) -> Path:
    """Resolve a clips.csv path, refusing absolute paths and escapes."""
    path = Path(part)
    if path.is_absolute():
        raise ValueError(f"clips.csv path must be relative: {part}")
    target = (Path(base) / path).resolve()
    if not target.is_relative_to(Path(base).resolve()):
        raise ValueError(f"clips.csv path escapes {base}: {part}")
    return target


def load_wav(path: str | Path, *, expected_sr: int | None = None):
    """Read a mono float32 waveform and validate its sample rate."""
    wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
    sr = common.validate_sample_rate(sr, context=f"{path} sample rate")
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if expected_sr is not None and sr != int(expected_sr):
        raise ValueError(f"{path}: expected {int(expected_sr)} Hz audio, found {sr} Hz")
    return np.ascontiguousarray(wav, dtype=np.float32), sr


def torch_device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _format(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return str(int(value))
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if math.isnan(number):
        return "nan"
    if math.isinf(number):
        return "inf" if number > 0 else "-inf"
    return f"{number:.5f}"


class ScoreWriter:
    """Incremental, resumable score CSV (``clip_id`` plus metric columns).

    ``name`` may contain subdirectories (``shards/dnsmos_g0``). Existing rows
    are read back into ``done`` so a rerun skips finished clips; ``extra_done``
    lets a sharded runner inherit the merged file and the other shards.
    """

    def __init__(
        self,
        name: str,
        columns: list[str],
        *,
        corpus: str,
        scores_root: Path | str | None = None,
        extra_done=None,
    ):
        self.columns = list(columns)
        self.path = paths.scores_dir(corpus, root=scores_root) / f"{name}.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set[str] = set()
        has_rows = False
        if self.path.is_file() and self.path.stat().st_size > 0:
            try:
                existing = pd.read_csv(self.path, usecols=["clip_id"])
                self.done = set(existing["clip_id"].astype(str))
                has_rows = True
            except pd.errors.EmptyDataError:
                has_rows = False
            except ValueError as exc:
                raise ValueError(
                    f"{self.path} exists but is not a valid score CSV ({exc}); move it aside to restart"
                ) from exc
        if extra_done:
            self.done |= {str(c) for c in extra_done}
        self._file = open(self.path, "a" if has_rows else "w", newline="", buffering=1)
        self._writer = csv.writer(self._file, lineterminator="\n")
        if not has_rows:
            self._writer.writerow(["clip_id"] + self.columns)

    def write(self, clip_id: str, *values) -> None:
        if len(values) != len(self.columns):
            raise ValueError(f"{self.path.name}: expected {len(self.columns)} values, got {len(values)}")
        self._writer.writerow([str(clip_id)] + [_format(v) for v in values])
        self.done.add(str(clip_id))

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class FailureLog:
    """Append-only log of clips a runner could not score.

    Failed clips are intentionally not marked done, so a rerun retries them;
    the log keeps the error visible instead of silently producing NaNs.
    """

    def __init__(
        self,
        name: str,
        *,
        corpus: str,
        scores_root: Path | str | None = None,
    ):
        self.path = paths.scores_dir(corpus, root=scores_root) / f"failures_{name}.csv"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = not self.path.is_file() or self.path.stat().st_size == 0
        self._file = open(self.path, "a" if not new else "w", newline="", buffering=1)
        self._writer = csv.writer(self._file, lineterminator="\n")
        if new:
            self._writer.writerow(["clip_id", "error"])
        self.count = 0

    def write(self, clip_id: str, error) -> None:
        message = " ".join(str(error).split())[:500]
        self._writer.writerow([str(clip_id), message])
        self.count += 1

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def existing_clip_ids(
    corpus: str,
    *patterns: str,
    scores_root: Path | str | None = None,
) -> set[str]:
    """Union of clip ids across score files matching glob ``patterns``."""
    base = paths.scores_dir(corpus, root=scores_root)
    ids: set[str] = set()
    for pattern in patterns:
        for path in sorted(base.glob(pattern)):
            try:
                ids |= set(pd.read_csv(path, usecols=["clip_id"])["clip_id"].astype(str))
            except (ValueError, pd.errors.EmptyDataError):
                continue
    return ids


def todo_clips(clips: pd.DataFrame, writer: ScoreWriter, shard: int = 0, nshards: int = 1):
    """Shard the clip table, then drop clips the writer has already scored."""
    shard, nshards = validate_shard(shard, nshards)
    subset = clips.iloc[shard::nshards]
    return subset[~subset["clip_id"].astype(str).isin(writer.done)]


@contextlib.contextmanager
def symlink_subset(paths_to_link, prefix: str = "metrics_clips_"):
    """Temporary directory of symlinks, for directory-based predictor APIs."""
    with tempfile.TemporaryDirectory(prefix=prefix) as tmp:
        for src in paths_to_link:
            src = Path(src)
            os.symlink(src.resolve(), Path(tmp) / src.name)
        yield Path(tmp)
