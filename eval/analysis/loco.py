"""Leave-one-corpus-out (LOCO) test of the reference composite.

For each held-out corpus: train on the union of the other corpora, evaluate on
the held-out corpus's registered population.  Reports the in-domain
out-of-fold number, LOCO with equal weight per pair, LOCO with equal total
weight per corpus, and the best single metric selected on the training union
(never on the held-out corpus).

Output: ``<results>/loco.csv``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, contract, dataset


def best_single_on_training(train_sets, features):
    """Pick the single metric with the best pairwise accuracy on training data."""
    best_metric, best_acc = None, -1.0
    for metric in features:
        correct = total = 0
        for X, y, t, decisive in train_sets:
            column = X[metric].to_numpy(dtype=float)
            ok = ~np.isnan(column) & decisive
            if ok.sum() == 0:
                continue
            correct += int(((column[ok] > 0) == y[ok]).sum())
            total += int(ok.sum())
        if total and correct / total > best_acc:
            best_metric, best_acc = metric, correct / total
    return best_metric, best_acc


def compute(data_root=None, allow_missing: bool = False) -> pd.DataFrame:
    loaded = {}
    for name in common.CANONICAL_NAMES:
        if not (common.corpus_dir(name, data_root) / "scores_all.csv").exists():
            print(f"{name}: not staged, skipping", file=sys.stderr)
            continue
        loaded[name] = dataset.balance_orientation(dataset.load_corpus(name, data_root))
    if len(loaded) < 2:
        raise contract.ContractError("LOCO needs at least two staged corpora")
    if not allow_missing and len(loaded) != len(common.CANONICAL_NAMES):
        missing = sorted(set(common.CANONICAL_NAMES) - set(loaded))
        raise contract.ContractError(f"missing corpora {missing}; stage all six or pass --allow-missing")
    names = [n for n in common.CANONICAL_NAMES if n in loaded]
    shared = dataset.shared_features(list(loaded.values()))
    if not shared:
        raise contract.ContractError("no feature is shared by every corpus")
    print(f"{len(shared)} shared features across {len(names)} corpora")

    rows = []
    for test_name in names:
        test = loaded[test_name]
        Xte = test.diffs[shared].to_numpy(dtype=float)
        yte = test.pairs.y.to_numpy()
        eval_mask = test.evaluation_mask().to_numpy()

        train_sets = []
        X_parts, t_parts, w_parts = [], [], []
        for name in names:
            if name == test_name:
                continue
            data = loaded[name]
            X = data.diffs[shared]
            decisive = data.pairs.decisive.to_numpy()
            X_parts.append(X.to_numpy(dtype=float)[decisive])
            t_parts.append(data.pairs.t.to_numpy(dtype=float)[decisive])
            w_parts.append(np.full(int(decisive.sum()), 1.0 / max(int(decisive.sum()), 1)))
            train_sets.append((X, data.pairs.y.to_numpy(), data.pairs.t.to_numpy(), decisive))
        Xtr = np.vstack(X_parts)
        ttr = np.concatenate(t_parts)
        weights = np.concatenate(w_parts)
        keep = ~np.isnan(Xtr).all(axis=1) & ~np.isnan(ttr)

        head = contract.reference_head().fit(Xtr[keep], ttr[keep])
        loco_pred = head.predict(Xte)
        balanced = contract.reference_head().fit(Xtr[keep], ttr[keep], ridge__sample_weight=weights[keep])
        balanced_pred = balanced.predict(Xte)

        oof = contract.oof_predict(Xte, test.pairs.t.to_numpy(dtype=float), yte)
        best_metric, _ = best_single_on_training(train_sets, shared)
        best_acc, _ = contract.accuracy(
            test.diffs[best_metric].to_numpy(dtype=float)
            if best_metric
            else np.full(len(test.pairs), np.nan),
            yte,
            eval_mask,
        )

        def acc(pred):
            return contract.accuracy(pred, yte, eval_mask)[0]

        rows.append(
            {
                "corpus": test_name,
                "n_train_pairs": int(keep.sum()),
                "n_test_pairs": int(eval_mask.sum()),
                "best_single_metric": best_metric,
                "best_single_acc": best_acc,
                "in_domain_oof": acc(oof),
                "loco": acc(loco_pred),
                "loco_balanced": acc(balanced_pred),
            }
        )
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    table = compute(args.data_root, args.allow_missing)
    out = (
        common.results_path("loco.csv") if args.results_root is None else Path(args.results_root) / "loco.csv"
    )
    common.ensure_parent(out)
    table.to_csv(out, index=False)
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
