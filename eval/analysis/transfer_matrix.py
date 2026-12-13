"""Cross-corpus transfer of the reference composite over the canonical corpora.

Train the reference head (Ridge on standardized pairwise feature differences,
graded preference target) on one corpus and evaluate on another; the diagonal
is 5-fold out-of-fold within the corpus.  Evaluation uses each corpus's
registered population (confident or decisive pairs).  Also writes risk-coverage
curves and block means (legacy / modern / frontier).

Outputs: ``<results>/transfer_matrix.csv``, ``coverage_curves.csv``,
``transfer_blocks.csv``.  The paper figure requires all six corpora; pass
``--allow-missing`` for partial local runs.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, contract, dataset

GROUPS = {
    "bvcc": "legacy",
    "somos": "legacy",
    "singmos": "modern",
    "speechjudge": "frontier",
    "ttsarena": "frontier",
    "ttshp": "frontier",
}
COVERAGES = (1.0, 0.5, 0.25)


def compute(data_root=None, allow_missing: bool = False):
    loaded = {}
    for name in common.CANONICAL_NAMES:
        if not (common.corpus_dir(name, data_root) / "scores_all.csv").exists():
            print(f"{name}: not staged, skipping", file=sys.stderr)
            continue
        loaded[name] = dataset.balance_orientation(dataset.load_corpus(name, data_root))
    if len(loaded) < 2:
        raise contract.ContractError("transfer matrix needs at least two staged corpora")
    if not allow_missing and len(loaded) != len(common.CANONICAL_NAMES):
        missing = set(common.CANONICAL_NAMES) - set(loaded)
        raise contract.ContractError(
            f"missing corpora {sorted(missing)}; stage all six or pass --allow-missing for a partial matrix"
        )

    shared = dataset.shared_features(list(loaded.values()))
    if not shared:
        raise contract.ContractError("no feature is shared by every corpus")
    print(f"{len(shared)} shared features across {len(loaded)} corpora")

    def arrays(data):
        X = data.diffs[shared].to_numpy(dtype=float)
        return (
            X,
            data.pairs.t.to_numpy(dtype=float),
            data.pairs.y.to_numpy(),
            data.pairs.decisive.to_numpy(),
            data.evaluation_mask().to_numpy(),
        )

    names = [n for n in common.CANONICAL_NAMES if n in loaded]
    arrays_by_name = {n: arrays(loaded[n]) for n in names}
    matrix = pd.DataFrame(index=names, columns=names, dtype=float)
    for train_name in names:
        Xtr, ttr, _, _, _ = arrays_by_name[train_name]
        keep = ~np.isnan(Xtr).all(axis=1) & ~np.isnan(ttr)
        head = contract.reference_head().fit(Xtr[keep], ttr[keep])
        for test_name in names:
            Xte, _, yte, _, eval_mask = arrays_by_name[test_name]
            if train_name == test_name:
                pred = contract.oof_predict(Xte, arrays_by_name[test_name][1], yte)
            else:
                pred = head.predict(Xte)
            matrix.loc[train_name, test_name] = contract.accuracy(pred, yte, eval_mask)[0]

    coverage = []
    for name in names:
        X, t, y, _, eval_mask = arrays_by_name[name]
        pred = contract.oof_predict(X, t, y)
        confidence = np.abs(pred)
        order = np.argsort(-confidence)
        correct = (pred > 0) == y
        row = {"corpus": name}
        for cov in COVERAGES:
            k = max(1, int(len(order) * cov))
            selected = order[:k]
            mask = eval_mask[selected] & ~np.isnan(pred[selected])
            row[f"acc@{int(cov * 100)}"] = float(correct[selected][mask].mean()) if mask.sum() else np.nan
        coverage.append(row)

    block_rows = []
    for train_group in sorted(set(GROUPS.values())):
        for test_group in sorted(set(GROUPS.values())):
            cells = [
                matrix.loc[tr, te]
                for tr in names
                for te in names
                if GROUPS[tr] == train_group
                and GROUPS[te] == test_group
                and not (tr == te and train_group == test_group)
            ]
            if cells:
                block_rows.append(
                    {
                        "train_group": train_group,
                        "eval_group": test_group,
                        "mean_acc": float(np.nanmean(cells)),
                        "n_cells": len(cells),
                    }
                )
    return matrix, pd.DataFrame(coverage), pd.DataFrame(block_rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--allow-missing", action="store_true")
    args = ap.parse_args(argv)
    matrix, coverage, blocks = compute(args.data_root, args.allow_missing)
    if args.results_root is None:
        out = common.results_dir()
    else:
        out = Path(args.results_root)
        out.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(out / "transfer_matrix.csv")
    coverage.to_csv(out / "coverage_curves.csv", index=False)
    blocks.to_csv(out / "transfer_blocks.csv", index=False)
    print("\n=== transfer matrix (eval population per corpus) ===")
    print(matrix.round(3).to_string())
    print("\n=== block means ===")
    print(blocks.round(3).to_string(index=False))
    print(f"\nwrote {out / 'transfer_matrix.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
