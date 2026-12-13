"""Staged-data loaders for the paper corpora.

A staged corpus lives in ``<RFEVAL_DATA_ROOT>/<corpus>/`` with ``clips.csv``. The
analysis package owns pair construction and confidence rules; this module only
resolves corpus directories and validates clip metadata.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths

CLIP_COLUMNS = ("clip_id", "path", "sr", "dur_s")


def validate_sample_rate(sr, *, context: str = "sample rate") -> int:
    """Return a positive int rate; reject bools, NaN/inf and non-numbers."""
    if isinstance(sr, (bool, np.bool_)):
        raise ValueError(f"invalid {context}: {sr!r}")
    try:
        value = float(sr)
    except (TypeError, ValueError):
        raise ValueError(f"invalid {context}: {sr!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid {context}: {sr!r}")
    return int(round(value))


def _read_csv(path: Path, what: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing {what}: {path} (stage it under RFEVAL_DATA_ROOT first)")
    return pd.read_csv(path, dtype=str)


def corpus_dir(name: str, root: Path | str | None = None) -> Path:
    return paths.corpus_dir(name, root=root)


def load_clips(name: str, root: Path | str | None = None) -> pd.DataFrame:
    """Load ``clips.csv`` with validated ids and sample rates."""
    d = corpus_dir(name, root=root)
    clips = _read_csv(d / "clips.csv", f"{name}/clips.csv")
    missing = [c for c in CLIP_COLUMNS if c not in clips.columns]
    if missing:
        raise ValueError(f"{d / 'clips.csv'} is missing columns: {missing}")
    clips["clip_id"] = clips["clip_id"].astype(str)
    clips["sr"] = [
        validate_sample_rate(v, context=f"{name} clip {c} sample rate")
        for v, c in zip(clips["sr"], clips["clip_id"], strict=True)
    ]
    clips["dur_s"] = pd.to_numeric(clips["dur_s"], errors="coerce")
    return clips
