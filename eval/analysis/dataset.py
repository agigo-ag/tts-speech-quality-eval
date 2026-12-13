"""Corpus loaders built on the analysis input contract.

The schema, target, confidence and feature policies live in ``contract.py``;
this module only reads staged CSVs and assembles the canonical tables.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, contract

ContractError = contract.ContractError
PairData = contract.PairData
ControlData = contract.ControlData


def load_scores(spec, corpus_dir: Path) -> pd.DataFrame:
    """Read ``scores_all.csv`` and normalize the long/wide layouts.

    TTS-HP scores are long (one row per pair side); every other corpus is wide
    (one row per clip).  The returned frame always has clip_id/pair_id/side.
    """
    scores = contract._read_csv(corpus_dir / "scores_all.csv", dtype={"clip_id": str, "pair_id": str})
    contract._require_columns(scores, ("clip_id",), f"{spec.name}/scores_all.csv")
    if spec.name == "ttshp":
        contract._require_columns(scores, ("pair_id", "side"), f"{spec.name}/scores_all.csv")
        scores["pair_id"] = scores.pair_id.astype(str)
    else:
        scores["pair_id"] = pd.NA
        scores["side"] = pd.NA
    return scores


def _pair_differences(spec, pairs: pd.DataFrame, scores: pd.DataFrame, columns: list) -> pd.DataFrame:
    if spec.name == "ttshp":
        indexed = scores.set_index(["pair_id", "side"])
        sides = set(indexed.index.get_level_values("side"))
        if not {"a", "b"}.issubset(sides):
            raise ContractError("ttshp/scores_all.csv must contain sides 'a' and 'b'")
        side_a = indexed.xs("a", level="side").reindex(pairs.pair_id)
        side_b = indexed.xs("b", level="side").reindex(pairs.pair_id)
        return (side_a[columns].astype(float) - side_b[columns].astype(float)).reset_index(drop=True)
    by_clip = scores.set_index("clip_id")
    side_a = by_clip.reindex(pairs.clip_a)[columns].astype(float)
    side_b = by_clip.reindex(pairs.clip_b)[columns].astype(float)
    # subtract positionally: the two frames are indexed by different clip ids
    return pd.DataFrame(side_a.to_numpy() - side_b.to_numpy(), columns=columns)


def _coverage(diffs: pd.DataFrame) -> pd.Series:
    if diffs.empty:
        return pd.Series(dtype=float)
    return diffs.notna().mean()


def load_corpus(name: str, data_root=None, min_coverage: float = 0.5) -> PairData:
    """Load one staged corpus under the canonical contract."""
    spec = common.get(name)
    corpus_dir = common.corpus_dir(name, data_root)
    raw_pairs = contract._read_csv(corpus_dir / "pairs.csv", dtype={"pair_id": str})
    pairs = contract._canonical_pairs(spec, raw_pairs)
    scores = load_scores(spec, corpus_dir)
    features = contract.feature_columns(scores)
    columns = features + [c for c in contract.BASELINE_COLUMNS if c in scores.columns]
    diffs = _pair_differences(spec, pairs, scores, columns)
    coverage = _coverage(diffs)
    keep = [c for c in features if coverage.get(c, 0.0) >= min_coverage]
    dropped = [c for c in features if c not in keep]
    if dropped:
        print(
            f"warning: {name}: dropping {len(dropped)} low-coverage feature(s): {dropped[:6]}",
            file=sys.stderr,
        )
    columns = keep + [c for c in contract.BASELINE_COLUMNS if c in diffs.columns]
    return PairData(
        spec=spec, pairs=pairs, diffs=diffs[columns], features=keep, scores=scores, corpus_dir=corpus_dir
    )


def balance_orientation(data: PairData, seed: int = 0) -> PairData:
    """Randomly swap the A/B orientation so every corpus carries both labels.

    Some corpora stage every pair in one orientation (TTS-Arena always has the
    human-chosen clip first), which would fit a constant reference head.
    """
    X = data.diffs.to_numpy(dtype=float)
    y = data.pairs.y.to_numpy()
    t = data.pairs.t.to_numpy(dtype=float)
    Xs, ys, ts, _ = contract.flip_pairs(np.random.default_rng(seed), X, y, t)
    data.diffs = pd.DataFrame(Xs, columns=data.diffs.columns, index=data.diffs.index)
    data.pairs = data.pairs.assign(y=ys, t=ts)
    return data


_CONTROL_COLUMNS = {
    "delivery_control": ("clip_orig", "clip_var"),
    "degradation_control": ("clip_orig", "clip_deg"),
}


def load_control(name: str, data_root=None, min_coverage: float = 0.5) -> ControlData:
    """Load a positive-control corpus (delivery or degradation)."""
    if name not in _CONTROL_COLUMNS:
        raise ContractError(f"unknown control corpus {name!r}")
    corpus_dir = common.corpus_dir(name, data_root)
    pairs = contract._read_csv(corpus_dir / "pairs.csv")
    scores = contract._read_csv(corpus_dir / "scores_all.csv")
    contract._require_columns(scores, ("clip_id",), f"{name}/scores_all.csv")
    orig_col, var_col = _CONTROL_COLUMNS[name]
    contract._require_columns(pairs, (orig_col, var_col), f"{name}/pairs.csv")
    features = contract.evaluable_columns(scores)
    by_clip = scores.set_index("clip_id")
    side_orig = by_clip.reindex(pairs[orig_col])[features].astype(float)
    side_var = by_clip.reindex(pairs[var_col])[features].astype(float)
    diffs = pd.DataFrame(side_orig.to_numpy() - side_var.to_numpy(), columns=features)
    coverage = _coverage(diffs)
    keep = [c for c in features if coverage.get(c, 0.0) >= min_coverage]
    dropped = [c for c in features if c not in keep]
    if dropped:
        print(f"warning: {name}: dropping {len(dropped)} low-coverage feature(s)", file=sys.stderr)
    return ControlData(
        pairs=pairs.reset_index(drop=True),
        diffs=diffs[keep].reset_index(drop=True),
    )


def shared_features(datasets: list) -> list:
    """Features present and kept in every loaded corpus, in canonical order."""
    if not datasets:
        return []
    common_cols = set(datasets[0].features)
    for data in datasets[1:]:
        common_cols &= set(data.features)
    return sorted(c for c in datasets[0].features if c in common_cols)
