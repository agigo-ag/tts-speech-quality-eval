"""Table IV: the reference composite vs the best single metric, group-disjoint.

Protocol (one implementation, the only Table IV producer):

- pairs are split by GROUPS, not by pair: a pair is in the test fold only when
  both of its clips belong to held-out groups (voices for TTS-HP, systems for
  MOS corpora, clips for vote corpora); a pair is in the training pool only
  when both clips are in training groups;
- budget = min(20% of pairs, 1000) training pairs per seed, 20 seeds;
- composite = reference head (Ridge alpha=50) on standardized pairwise feature
  differences, fitted on the graded human preference;
- the best single metric is selected on the same training budget and evaluated
  on the held-out evaluation population (decisive for every registered corpus);
- the human ceiling is read from ``<results>/ceilings.csv`` when present.

Output: ``<results>/tables/table4_recipe.csv``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, contract, dataset

N_SEEDS = 20
TEST_GROUP_FRAC = 0.30
BUDGET_FRAC = 0.20
BUDGET_MAX = 1000
MIN_TEST_PAIRS = 20


def load_ceilings(results_root=None) -> dict:
    """Corpus -> human ceiling from ``<results>/ceilings.csv`` (empty when absent)."""
    path = (Path(results_root) if results_root else common.RESULTS_ROOT) / "ceilings.csv"
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    return dict(zip(table.corpus, table.ceiling_eval))


def group_disjoint_folds(data: dataset.PairData, n_seeds: int, min_test: int):
    """Yield one group-disjoint split of the decisive pairs per seed.

    Each fold is a dict with the orientation-flipped arrays ``X``/``y``/``t``,
    the flip ``sign``, the per-metric differences ``singles``, the ``in_test``
    and ``test_mask`` (test pairs in the evaluation population) masks, the
    training ``pool`` and the seed's ``rng`` for drawing training budgets.
    Seeds whose test fold has fewer than ``min_test`` evaluation pairs are skipped.
    """
    mask = data.pairs.decisive.to_numpy()
    pairs = data.pairs[mask].reset_index(drop=True)
    diffs = data.diffs[mask].reset_index(drop=True)
    X = diffs[data.features].to_numpy(dtype=float)
    singles = {m: diffs[m].to_numpy(dtype=float) for m in data.features}
    y = pairs.y.to_numpy().astype(int)
    t = pairs.t.to_numpy(dtype=float)
    eval_mask = (pairs.confident if data.spec.eval_population == "confident" else pairs.decisive).to_numpy()
    groups = np.unique(np.concatenate([pairs.group_a.astype(str), pairs.group_b.astype(str)]))
    ga = pairs.group_a.astype(str).to_numpy()
    gb = pairs.group_b.astype(str).to_numpy()
    for seed in range(n_seeds):
        rng = np.random.default_rng(seed)
        Xs, ys, ts, flip = contract.flip_pairs(rng, X, y, t)
        shuffled = groups.copy()
        rng.shuffle(shuffled)
        test_groups = set(shuffled[: max(1, int(len(shuffled) * TEST_GROUP_FRAC))])
        in_test = np.array([a in test_groups and b in test_groups for a, b in zip(ga, gb)])
        in_pool = np.array([a not in test_groups and b not in test_groups for a, b in zip(ga, gb)])
        test_mask = in_test & eval_mask
        if test_mask.sum() < min_test:
            continue
        pool = np.where(in_pool)[0]
        yield {
            "seed": seed,
            "rng": rng,
            "X": Xs,
            "y": ys,
            "t": ts,
            "sign": np.where(flip, -1.0, 1.0),
            "singles": singles,
            "eval_mask": eval_mask,
            "in_test": in_test,
            "test_mask": test_mask,
            "pool": pool[~np.isnan(Xs[pool]).all(axis=1)],
        }


def composite_accuracy(fold: dict, train) -> float:
    """Held-out accuracy of the reference head fitted on ``train``."""
    X, y, in_test = fold["X"], fold["y"], fold["in_test"]
    pred = contract.reference_head().fit(X[train], fold["t"][train]).predict(X[in_test]) > 0
    return float((pred == y[in_test])[fold["eval_mask"][in_test]].mean())


def best_single(fold: dict, train, min_train: int):
    """Pick the best single metric on ``train``; return (metric, held-out accuracy)."""
    y = fold["y"]
    best_metric, best_train = None, -1.0
    for metric, values in fold["singles"].items():
        diff = values * fold["sign"]
        ok = ~np.isnan(diff[train])
        if ok.sum() < min_train:
            continue
        acc = float(((diff[train][ok] > 0) == y[train][ok]).mean())
        if acc > best_train:
            best_metric, best_train = metric, acc
    if best_metric is None:
        return None, np.nan
    diff = fold["singles"][best_metric] * fold["sign"]
    ok_test = fold["test_mask"] & ~np.isnan(diff)
    if ok_test.sum() == 0:
        return best_metric, np.nan
    return best_metric, float(((diff[ok_test] > 0) == y[ok_test]).mean())


def run_corpus(name: str, data: dataset.PairData, ceiling: float = np.nan):
    n = int(data.pairs.decisive.sum())
    if n < 2 * MIN_TEST_PAIRS:
        print(f"{name}: only {n} decisive pairs, skipping", file=sys.stderr)
        return None
    budget = min(int(BUDGET_FRAC * n), BUDGET_MAX)
    comp, single, gains, test_n, chosen = [], [], [], [], []
    for fold in group_disjoint_folds(data, N_SEEDS, MIN_TEST_PAIRS):
        pool = fold["pool"]
        if len(pool) < min(budget, MIN_TEST_PAIRS * 2):
            continue
        train = fold["rng"].choice(pool, size=min(budget, len(pool)), replace=False)
        acc_c = composite_accuracy(fold, train)
        metric, acc_s = best_single(fold, train, MIN_TEST_PAIRS)
        if metric is None or np.isnan(acc_s):
            continue
        comp.append(acc_c)
        single.append(acc_s)
        gains.append(acc_c - acc_s)
        test_n.append(int(fold["test_mask"].sum()))
        chosen.append(metric)

    if not comp:
        print(f"{name}: no valid group-disjoint fold, skipping", file=sys.stderr)
        return None
    comp = np.asarray(comp)
    single = np.asarray(single)
    gains = np.asarray(gains)
    rel = 100.0 * gains / np.maximum(single, 1e-9)
    eval_mask = data.evaluation_mask()[data.pairs.decisive]
    return {
        "corpus": name,
        "display": data.spec.display,
        "group_kind": data.pairs.group_kind.iloc[0],
        "n_pairs": n,
        "n_eval_pairs": int(eval_mask.sum()),
        "budget": budget,
        "folds": len(comp),
        "test_pairs": int(np.mean(test_n)),
        "single_metric": pd.Series(chosen).mode().iloc[0],
        "single": float(single.mean()),
        "composite": float(comp.mean()),
        "composite_sd": float(comp.std()),
        "gain": float(gains.mean()),
        "rel_gain_pct": float(rel.mean()),
        "ceiling": ceiling,
    }


def compute(data_root=None, results_root=None) -> pd.DataFrame:
    ceilings = load_ceilings(results_root)
    rows = []
    for name in common.CANONICAL_NAMES:
        if not (common.corpus_dir(name, data_root) / "scores_all.csv").exists():
            print(f"{name}: not staged, skipping", file=sys.stderr)
            continue
        data = dataset.load_corpus(name, data_root)
        row = run_corpus(name, data, ceilings.get(name, np.nan))
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    table = compute(args.data_root, args.results_root)
    if table.empty:
        print("no corpus could be evaluated", file=sys.stderr)
        return 1
    out_dir = (Path(args.results_root) if args.results_root else common.RESULTS_ROOT) / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "table4_recipe.csv", index=False)
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {out_dir / 'table4_recipe.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
