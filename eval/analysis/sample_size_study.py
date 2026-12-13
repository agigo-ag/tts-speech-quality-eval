"""Data efficiency of the reference composite over the canonical corpora.

Group-disjoint learning curves: hold out 30% of groups (voices / systems /
clips), fit the reference head on increasing budgets of in-domain pairs, and
measure held-out accuracy on the corpus's registered evaluation population.
The best single metric is selected on the same training budget (never on the
held-out pairs).  The 0-pair point is the unfitted equal-weight mean.

Outputs under the results root:

  data_efficiency.csv          per seed / corpus / budget
  data_efficiency_summary.csv  mean +/- sd per corpus / budget (+ baselines)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, contract, dataset, recipe_disjoint

SIZES = [50, 100, 200, 400, 600, 800, 1000, 1200, 1400, 1600]
N_SEEDS = 15
MIN_TEST_PAIRS = 15
MIN_SINGLE_TRAIN = 10


def zero_point(data: dataset.PairData):
    """Unfitted equal-weight mean of the z-scored feature differences."""
    X = data.diffs[data.features].to_numpy(dtype=float)
    if X.size == 0:
        return float("nan"), 0
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0) + 1e-9
    score = np.nan_to_num((X - mu) / sd).mean(axis=1)
    eval_mask = data.evaluation_mask().to_numpy()
    return contract.accuracy(score, data.pairs.y.to_numpy(), eval_mask)


def _curve_for(data: dataset.PairData) -> pd.DataFrame:
    rows = []
    for fold in recipe_disjoint.group_disjoint_folds(data, N_SEEDS, MIN_TEST_PAIRS):
        pool = fold["pool"]
        for size in SIZES:
            if size > len(pool):
                continue
            train = fold["rng"].choice(pool, size=size, replace=False)
            acc = recipe_disjoint.composite_accuracy(fold, train)
            metric, single = recipe_disjoint.best_single(fold, train, MIN_SINGLE_TRAIN)
            if metric is None:
                continue
            rows.append(
                {
                    "corpus": data.spec.name,
                    "seed": fold["seed"],
                    "n_train": size,
                    "acc": acc,
                    "best_single": single,
                    "best_single_metric": metric,
                }
            )
    return pd.DataFrame(rows)


def compute(data_root=None, results_root=None):
    ceilings = recipe_disjoint.load_ceilings(results_root)
    curves, summaries = [], []
    for name in common.CANONICAL_NAMES:
        if not (common.corpus_dir(name, data_root) / "scores_all.csv").exists():
            print(f"{name}: not staged, skipping", file=sys.stderr)
            continue
        data = dataset.load_corpus(name, data_root)
        zero_acc, _ = zero_point(data)
        curve = _curve_for(data)
        if curve.empty:
            print(f"{name}: no valid group-disjoint split", file=sys.stderr)
            continue
        curves.append(curve)
        grouped = curve.groupby("n_train")
        for size, group in grouped:
            summaries.append(
                {
                    "corpus": name,
                    "display": data.spec.display,
                    "n_train": int(size),
                    "acc_mean": float(group.acc.mean()),
                    "acc_sd": float(group.acc.std(ddof=1)) if len(group) > 1 else np.nan,
                    "folds": int(len(group)),
                    "best_single_mean": float(group.best_single.mean()),
                    "zero_sample": zero_acc,
                    "ceiling": ceilings.get(name, np.nan),
                }
            )
    return (pd.concat(curves, ignore_index=True) if curves else pd.DataFrame(), pd.DataFrame(summaries))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    curves, summary = compute(args.data_root, args.results_root)
    if curves.empty:
        print("no corpus could be evaluated", file=sys.stderr)
        return 1
    out = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    out.mkdir(parents=True, exist_ok=True)
    curves.to_csv(out / "data_efficiency.csv", index=False)
    summary.to_csv(out / "data_efficiency_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"\nwrote {out / 'data_efficiency_summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
