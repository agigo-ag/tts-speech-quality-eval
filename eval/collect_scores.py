"""Merge shard CSVs and build one wide ``scores_all.csv`` per corpus.

Sharded runners write ``<scores root>/<corpus>/shards/<name>_s<i>.csv`` (or
``_g<i>``); this module unions them into ``<name>.csv`` next to ``shards/``,
then left-joins every score file onto ``clips.csv`` and writes the merged
``<data root>/<corpus>/scores_all.csv`` with one row per clip. ``--require``
and ``--min-coverage`` turn a missing or mostly-empty predictor into a non-zero
exit instead of a plausible-looking incomplete table.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

import pandas as pd

from . import common, paths

SHARD_SUFFIX_RE = re.compile(r"(_s\d+|_g\d+)$")

# Corpus metadata that lives next to the score files when SCORES_ROOT points at
# the data root (the layout used by scripts/score_all.sh).
NON_SCORE_FILES = {
    "clips.csv",
    "clips16k.csv",
    "pairs.csv",
    "mos.csv",
    "texts_ttshp.csv",
    "transcripts.csv",
    "scores_all.csv",
}


class CoverageError(RuntimeError):
    """A required metric column is absent or below the coverage threshold."""


def _read_score_csv(path: Path) -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError:
        with open(path, newline="") as handle:
            header = next(csv.reader(handle), [])
        df = pd.DataFrame(columns=header)
    if "clip_id" not in df.columns:
        raise ValueError(f"{path} has no clip_id column")
    df["clip_id"] = df["clip_id"].astype(str)
    return df


def merge_shards(corpus: str, *, scores_root: Path | str | None = None) -> dict[str, int]:
    """Merge every shard family under ``<corpus>/shards/`` into its main CSV."""
    base = paths.scores_dir(corpus, root=scores_root)
    groups: dict[str, list[Path]] = {}
    for path in sorted((base / "shards").glob("*.csv")):
        name = SHARD_SUFFIX_RE.sub("", path.stem)
        groups.setdefault(name, []).append(path)

    merged: dict[str, int] = {}
    for name, shard_files in sorted(groups.items()):
        frames = [_read_score_csv(p) for p in shard_files]
        main = base / f"{name}.csv"
        if main.is_file():
            frames.append(_read_score_csv(main))
        df = pd.concat(frames, ignore_index=True)
        df = df.drop_duplicates("clip_id", keep="first").sort_values("clip_id")
        df.to_csv(main, index=False)
        merged[name] = len(df)
    return merged


def collect(
    corpus: str,
    *,
    data_root: Path | str | None = None,
    scores_root: Path | str | None = None,
    require: list[str] | None = None,
    min_coverage: float = 0.0,
) -> pd.DataFrame:
    """Build ``scores_all.csv`` for one corpus and check metric coverage."""
    clips = common.load_clips(corpus, root=data_root)
    base = paths.scores_dir(corpus, root=scores_root)
    base.mkdir(parents=True, exist_ok=True)

    meta = [c for c in ("clip_id", "pair_id", "side", "dur_s") if c in clips.columns]
    wide = clips[meta].copy()
    seen = set(wide.columns)
    clip_ids = set(wide["clip_id"])

    score_files = [
        p
        for p in sorted(base.glob("*.csv"))
        if p.name not in NON_SCORE_FILES and not p.name.startswith("failures_")
    ]
    for path in score_files:
        df = _read_score_csv(path)
        duplicate = [c for c in df.columns if c != "clip_id" and c in seen]
        if duplicate:
            raise ValueError(
                f"{path.name}: metric column(s) {duplicate} already provided by another score file"
            )
        extras = set(df["clip_id"]) - clip_ids
        if extras:
            print(f"  warning: {path.name} has {len(extras)} clip ids not in clips.csv")
        wide = wide.merge(df, on="clip_id", how="left")
        seen |= set(df.columns)
        columns = [c for c in df.columns if c != "clip_id"]
        print(f"{path.name:24s} {len(df):5d} clips, cols: {columns}")

    out = paths.corpus_dir(corpus, root=data_root) / "scores_all.csv"
    wide.to_csv(out, index=False)

    missing = wide.isna().sum()
    missing = missing[missing > 0]
    if len(missing):
        print("\nmissing values per column:")
        print(missing.to_string())

    problems: list[str] = []
    for column in require or []:
        if column not in wide.columns:
            problems.append(f"missing metric column {column!r}")
            continue
        coverage = float(wide[column].notna().mean())
        if coverage < min_coverage:
            problems.append(f"{column}: coverage {coverage:.1%} below {min_coverage:.1%}")
    if problems:
        raise CoverageError("; ".join(problems))

    print(f"\nwrote {out} {wide.shape}")
    return wide


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--scores-root", default=None)
    parser.add_argument(
        "--require",
        default="",
        help="comma-separated metric columns that must be present",
    )
    parser.add_argument("--min-coverage", type=float, default=0.0)
    parser.add_argument(
        "--no-merge-shards",
        action="store_true",
        help="skip merging <corpus>/shards/*.csv first",
    )
    args = parser.parse_args(argv)

    if not args.no_merge_shards:
        merged = merge_shards(args.corpus, scores_root=args.scores_root)
        for name, count in merged.items():
            print(f"merged shards -> {name}.csv ({count} clips)")

    require = [c.strip() for c in args.require.split(",") if c.strip()]

    try:
        collect(
            args.corpus,
            data_root=args.data_root,
            scores_root=args.scores_root,
            require=require,
            min_coverage=args.min_coverage,
        )
    except CoverageError as exc:
        print(f"coverage check failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
