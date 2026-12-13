"""Input contract for every analysis script.

One loader, one human target, one confidence rule, one feature policy.  All
analysis modules import this file instead of re-reading CSVs with their own
conventions.

Canonical pair table
--------------------
Every corpus is loaded into a frame with these guaranteed columns:

    pair_id    stable string id (synthesized as <corpus>_<row> when absent)
    clip_a     first clip id          clip_b   second clip id
    y          True when clip_a is human-preferred (or has the higher MOS)
    t          graded preference for clip_a (vote share difference or MOS delta)
    decisive   True when the human target is not a tie
    confident  True under the corpus's registry confidence rule
    group_a    grouping unit for group-disjoint folds (voice/system/clip)
    group_b    same for clip_b
    group_kind "voice", "system" or "clip"

All source columns (votes, MOS values, strategy, language, ...) are preserved.
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from corpora.registry import CorpusSpec

from ..dsp_features import FIELDS as DSP_FEATURES
from ..runners.prosody import FIELDS as PROSODY_FEATURES

METADATA_COLUMNS = frozenset({"clip_id", "pair_id", "side"})
NON_FEATURE_COLUMNS = frozenset({"dur_s", "wer", "cer", "n_ref_words"})
BASELINE_COLUMNS = frozenset({"dur_s"})
REFERENCE_ALPHA = 50.0


class ContractError(ValueError):
    """Raised when a staged corpus violates the analysis input contract."""


@dataclass
class PairData:
    """Canonical pair table plus pairwise score differences."""

    spec: CorpusSpec
    pairs: pd.DataFrame
    diffs: pd.DataFrame
    features: list
    scores: pd.DataFrame
    corpus_dir: Path

    def evaluation_mask(self) -> pd.Series:
        """Mask for the corpus's registered evaluation population."""
        if self.spec.eval_population == "confident":
            return self.pairs.confident
        return self.pairs.decisive


@dataclass
class ControlData:
    """Original-vs-manipulated control pairs plus score differences."""

    pairs: pd.DataFrame
    diffs: pd.DataFrame


def _read_csv(path: Path, **kwargs) -> pd.DataFrame:
    if not Path(path).exists():
        raise ContractError(f"missing {path}. Stage the corpus first (see data/README.md).")
    return pd.read_csv(path, **kwargs)


def _require_columns(df: pd.DataFrame, required, source: str) -> None:
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ContractError(f"{source} is missing required columns: {missing}")


def feature_columns(scores: pd.DataFrame) -> list:
    """Composite feature columns, in file order."""
    numeric = scores.select_dtypes(include=[np.number]).columns
    return [
        c
        for c in numeric
        if c not in METADATA_COLUMNS and c not in NON_FEATURE_COLUMNS and not c.startswith("abox_")
    ]


def evaluable_columns(scores: pd.DataFrame) -> list:
    """Feature columns plus the duration baseline."""
    cols = feature_columns(scores)
    for baseline in BASELINE_COLUMNS:
        if baseline in scores.columns and baseline not in cols:
            cols.append(baseline)
    return cols


def _confidence_mask(spec, pairs: pd.DataFrame) -> pd.Series:
    rule = spec.confidence_rule
    if rule == "majority_ge_11":
        _require_columns(pairs, ("votes_a", "votes_b"), f"{spec.name}/pairs.csv")
        return pairs[["votes_a", "votes_b"]].max(axis=1) >= 11
    if rule == "mos_delta_ge_1":
        _require_columns(pairs, ("mos_a", "mos_b"), f"{spec.name}/pairs.csv")
        return (pairs.mos_a - pairs.mos_b).abs() >= 1.0
    if rule == "unanimous":
        _require_columns(pairs, ("votes_a", "votes_b"), f"{spec.name}/pairs.csv")
        return (pairs.votes_a == 0) | (pairs.votes_b == 0)
    if rule == "all":
        return pd.Series(True, index=pairs.index)
    raise ContractError(f"{spec.name}: unknown confidence rule {rule!r}")


def _canonical_pairs(spec, raw: pd.DataFrame) -> pd.DataFrame:
    pairs = raw.copy()
    source = f"{spec.name}/pairs.csv"
    _require_columns(pairs, ("clip_a", "clip_b"), source)
    if spec.target == "mos":
        _require_columns(pairs, ("mos_a", "mos_b"), source)
        pairs["y"] = pairs.mos_a > pairs.mos_b
        pairs["t"] = (pairs.mos_a - pairs.mos_b).astype(float)
        pairs["decisive"] = pairs.mos_a != pairs.mos_b
    elif spec.target == "preference":
        _require_columns(pairs, ("votes_a", "votes_b"), source)
        pairs["y"] = pairs.votes_a > pairs.votes_b
        denominator = pairs.num_annotations if "num_annotations" in pairs else pairs.votes_a + pairs.votes_b
        denominator = pd.to_numeric(denominator, errors="coerce").replace(0, np.nan)
        pairs["t"] = ((pairs.votes_a - pairs.votes_b) / denominator).astype(float)
        pairs["decisive"] = pairs.votes_a != pairs.votes_b
    else:
        raise ContractError(f"{spec.name}: unsupported target {spec.target!r}")
    pairs["confident"] = _confidence_mask(spec, pairs).astype(bool)
    pairs["decisive"] = pairs["decisive"].astype(bool)

    if "pair_id" not in pairs.columns:
        pairs["pair_id"] = [f"{spec.name}_{i:06d}" for i in range(len(pairs))]
    pairs["pair_id"] = pairs.pair_id.astype(str)

    group_cols = {
        "voice": ("a_voice_id", "b_voice_id"),
        "system": ("sys_a", "sys_b"),
        "clip": ("clip_a", "clip_b"),
    }[spec.group_kind]
    if all(c in pairs.columns for c in group_cols):
        pairs["group_a"] = pairs[group_cols[0]].astype(str)
        pairs["group_b"] = pairs[group_cols[1]].astype(str)
        pairs["group_kind"] = spec.group_kind
    else:
        print(f"warning: {spec.name}: {group_cols} absent; falling back to clip groups", file=sys.stderr)
        pairs["group_a"] = pairs.clip_a.astype(str)
        pairs["group_b"] = pairs.clip_b.astype(str)
        pairs["group_kind"] = "clip"
    return pairs.reset_index(drop=True)


def reference_head():
    """The single reference composite used by every study and figure.

    Ridge on standardized pairwise feature differences with mean imputation,
    fitted on the graded human preference. Splits and budgets are the caller's
    responsibility: Table IV and the data-efficiency study use group-disjoint
    folds, the other studies use random K-fold.
    """
    return make_pipeline(
        SimpleImputer(strategy="mean"),
        StandardScaler(),
        Ridge(alpha=REFERENCE_ALPHA),
    )


def flip_pairs(rng: np.random.Generator, X: np.ndarray, y, t):
    """Randomly swap the A/B orientation to balance the binary label."""
    y = np.asarray(y).astype(int)
    t = np.asarray(t, dtype=float)
    flip = rng.random(len(y)) < 0.5
    Xs = np.where(flip[:, None], -X, X)
    ys = np.where(flip, 1 - y, y)
    ts = np.where(flip, -t, t)
    return Xs, ys, ts, flip


def accuracy(pick_a, y, mask=None) -> tuple:
    """Pairwise accuracy of an A-vs-B decision, skipping unscored rows."""
    pick_a = np.asarray(pick_a, dtype=float)
    y = np.asarray(y, dtype=bool)
    ok = ~np.isnan(pick_a)
    if mask is not None:
        ok &= np.asarray(mask, dtype=bool)
    if ok.sum() == 0:
        return float("nan"), 0
    return float(((pick_a[ok] > 0) == y[ok]).mean()), int(ok.sum())


def feature_family(column: str) -> str:
    """Classify a score column as 'prosody', 'dsp' or 'neural'."""
    if column in PROSODY_FEATURES:
        return "prosody"
    if column in DSP_FEATURES:
        return "dsp"
    return "neural"


def oof_predict(X, t, y, n_splits: int = 5) -> np.ndarray:
    """Out-of-fold predictions of the reference head on graded targets."""
    X = np.asarray(X, dtype=float)
    t = np.asarray(t, dtype=float)
    y = np.asarray(y)
    splitter = (
        StratifiedKFold(n_splits, shuffle=True, random_state=0)
        if len(np.unique(y)) > 1
        else KFold(n_splits, shuffle=True, random_state=0)
    )
    pred = np.zeros(len(y), dtype=float)
    for train, test in splitter.split(X, y):
        head = reference_head()
        pred[test] = head.fit(X[train], t[train]).predict(X[test])
    return pred
