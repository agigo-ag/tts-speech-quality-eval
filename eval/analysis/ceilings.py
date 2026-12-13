"""Single-rater human reliability ceilings, computed from staged annotations.

The ceiling is the probability that one annotator agrees with the majority.

- Vote corpora: ``mean(max(votes_a, votes_b) / n_votes)`` on the requested
  pair population.
- MOS corpora: when ``<corpus>/annotations/ratings.csv`` (clip_id, rater_id, score) is
  present, average ``max(p, 1-p)`` over P(a random rating of clip A beats a
  random rating of clip B), ties counting half; otherwise fall back to the
  within-rater pseudo-votes in ``pairs.csv``.  If neither exists the ceiling is
  NaN with a note, never a guessed number.

Writes ``<results>/ceilings.csv``.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import common, contract


def _vote_ceiling(pairs: pd.DataFrame, mask: pd.Series):
    """Mean majority share for corpora that carry per-pair votes."""
    if not {"votes_a", "votes_b"}.issubset(pairs.columns):
        return float("nan"), 0
    votes_a = pd.to_numeric(pairs.votes_a, errors="coerce")
    votes_b = pd.to_numeric(pairs.votes_b, errors="coerce")
    if "num_annotations" in pairs.columns:
        total = pd.to_numeric(pairs.num_annotations, errors="coerce")
    elif "n_ann" in pairs.columns:
        total = pd.to_numeric(pairs.n_ann, errors="coerce")
    else:
        total = votes_a + votes_b
    if "ties" in pairs.columns:
        total = total + pd.to_numeric(pairs.ties, errors="coerce").fillna(0)
    share = pd.concat([votes_a, votes_b], axis=1).max(axis=1) / total
    ok = mask & share.notna() & (total > 0)
    if ok.sum() == 0:
        return float("nan"), 0
    return float(share[ok].mean()), int(ok.sum())


def single_rater_ceiling(pairs: pd.DataFrame, mask=None):
    """Vote-based ceiling on the requested pair population."""
    if mask is None:
        mask = pd.Series(True, index=pairs.index)
    mask = pd.Series(np.asarray(mask, dtype=bool), index=pairs.index)
    return _vote_ceiling(pairs, mask)


def rater_ceiling(ratings: pd.DataFrame, pairs: pd.DataFrame):
    """Rater-level ceiling from per-rating scores on cross-clip pairs."""
    required = {"clip_id", "rater_id", "score"}
    if not required.issubset(ratings.columns):
        return float("nan"), 0
    by_clip = {
        str(cid): pd.to_numeric(group.score, errors="coerce").dropna().to_numpy()
        for cid, group in ratings.groupby(ratings.clip_id.astype(str))
    }
    accs = []
    for clip_a, clip_b in zip(pairs.clip_a.astype(str), pairs.clip_b.astype(str)):
        a, b = by_clip.get(clip_a), by_clip.get(clip_b)
        if a is None or b is None or len(a) < 2 or len(b) < 2:
            continue
        p_a = (a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean()
        if p_a == 0.5:
            continue
        accs.append(max(p_a, 1.0 - p_a))
    if not accs:
        return float("nan"), 0
    return float(np.mean(accs)), len(accs)


def _corpus_ceiling(spec, pairs, mask, corpus_dir):
    """Return (ceiling, n_pairs, method) for one corpus and population."""
    if spec.target == "mos":
        ratings_path = corpus_dir / "annotations" / "ratings.csv"
        if ratings_path.exists():
            ratings = pd.read_csv(ratings_path, dtype={"clip_id": str})
            value, n = rater_ceiling(ratings, pairs[np.asarray(mask, dtype=bool)])
            if n:
                return value, n, "rater_ratings"
    value, n = single_rater_ceiling(pairs, mask)
    if n:
        return value, n, "vote_share"
    return float("nan"), 0, "unavailable"


def _note(spec, method) -> str:
    if method == "unavailable":
        return "no per-rater votes or ratings in the staged table"
    if spec.name == "ttsarena":
        return "votes are binary by construction (chosen vs rejected)"
    return ""


def compute(data_root=None) -> pd.DataFrame:
    rows = []
    for name in common.CANONICAL_NAMES:
        spec = common.get(name)
        corpus_dir = common.corpus_dir(name, data_root)
        if not (corpus_dir / "pairs.csv").exists():
            print(f"{name}: not staged, skipping", file=sys.stderr)
            continue
        raw = pd.read_csv(corpus_dir / "pairs.csv", dtype={"pair_id": str})
        pairs = contract._canonical_pairs(spec, raw)
        ceiling_mask = pairs.confident if spec.ceiling_population == "confident" else pairs.decisive
        ceiling_eval, n_eval, method_eval = _corpus_ceiling(spec, pairs, ceiling_mask, corpus_dir)
        ceiling_dec, n_dec, method_dec = _corpus_ceiling(spec, pairs, pairs.decisive, corpus_dir)
        rows.append(
            {
                "corpus": name,
                "display": spec.display,
                "eval_population": spec.eval_population,
                "ceiling_population": spec.ceiling_population,
                "n_eval_pairs": n_eval,
                "ceiling_eval": ceiling_eval,
                "method_eval": method_eval,
                "n_decisive_pairs": n_dec,
                "ceiling_decisive": ceiling_dec,
                "method_decisive": method_dec,
                "note": _note(spec, method_eval),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out", default=None, help="default: <results>/ceilings.csv")
    args = ap.parse_args(argv)
    table = compute(args.data_root)
    if table.empty:
        print("no staged corpora found", file=sys.stderr)
        return 1
    out = args.out or common.results_path("ceilings.csv")
    common.ensure_parent(out)
    table.to_csv(out, index=False)
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
