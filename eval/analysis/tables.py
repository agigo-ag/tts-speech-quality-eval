"""Pairwise accuracy, strategy, consensus and calibration tables."""

import sys

import numpy as np
import pandas as pd
from scipy import stats

from . import contract, dataset

MIN_PAIRS = 50


def bootstrap_ci(correct, n_boot: int = 2000, seed: int = 0):
    correct = np.asarray(correct, dtype=float)
    if len(correct) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(axis=1)
    return float(correct.mean()), float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))


def _human_share(pairs: pd.DataFrame) -> pd.Series:
    if "share_a" in pairs.columns:
        return pd.to_numeric(pairs.share_a, errors="coerce")
    if "num_annotations" in pairs.columns:
        return pd.to_numeric(pairs.votes_a, errors="coerce") / pd.to_numeric(
            pairs.num_annotations, errors="coerce"
        )
    return (pairs.t + 1.0) / 2.0


def accuracy_table(data: dataset.PairData) -> pd.DataFrame:
    pairs, diffs = data.pairs, data.diffs
    eval_mask = data.evaluation_mask().to_numpy()
    decisive = pairs.decisive.to_numpy()
    share = _human_share(pairs)
    rows = []
    for metric in diffs.columns:
        diff = diffs[metric].to_numpy(dtype=float)
        ok = ~np.isnan(diff) & eval_mask
        if ok.sum() < MIN_PAIRS:
            print(f"skipping {metric}: only {int(ok.sum())} scored pairs", file=sys.stderr)
            continue
        pick = diff > 0
        correct = (pick == pairs.y.to_numpy())[ok]
        acc, lo, hi = bootstrap_ci(correct)
        n = int(ok.sum())
        p_binom = stats.binomtest(int(correct.sum()), n, 0.5).pvalue
        soft = float(np.where(pick[ok], share[ok], 1.0 - share[ok]).mean())
        rho, _ = stats.spearmanr(diff[ok], share[ok])
        tau, _ = stats.kendalltau(diff[ok], share[ok])
        if np.std(diff[ok]) > 0 and np.std(share[ok]) > 0:
            r, _ = stats.pearsonr(diff[ok], share[ok])
        else:
            r = float("nan")
        dec_ok = ~np.isnan(diff) & decisive
        acc_dec = float(((pick == pairs.y.to_numpy())[dec_ok]).mean()) if dec_ok.sum() else float("nan")
        rows.append(
            {
                "metric": metric,
                "population": data.spec.eval_population,
                "n": n,
                "acc": acc,
                "ci_lo": lo,
                "ci_hi": hi,
                "p_binom": p_binom,
                "soft_acc": soft,
                "spearman": rho,
                "kendall": tau,
                "pearson": r,
                "n_decisive": int(dec_ok.sum()),
                "acc_decisive": acc_dec,
            }
        )
    if not rows:
        raise contract.ContractError(f"no metric has >= {MIN_PAIRS} scored pairs")
    return pd.DataFrame(rows).sort_values("acc", ascending=False)


def strategy_table(data: dataset.PairData, acc: pd.DataFrame):
    pairs = data.pairs
    if "strategy" not in pairs.columns:
        return None
    metrics = [m for m in acc.metric if m in data.diffs.columns]
    rows = []
    for metric in metrics:
        diff = data.diffs[metric].to_numpy(dtype=float)
        ok = ~np.isnan(diff)
        correct = pd.Series((diff > 0) == pairs.y.to_numpy()).where(ok)
        for column in ("strategy", "strategy_detail"):
            if column not in pairs.columns:
                continue
            for value, group in pairs.groupby(column):
                cc = correct.loc[group.index].dropna()
                label = str(value)
                if column == "strategy_detail":
                    label = "detail:" + label
                rows.append(
                    {
                        "metric": metric,
                        "breakdown": column,
                        "value": label,
                        "n": len(cc),
                        "acc": float(cc.mean()) if len(cc) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def consensus_table(data: dataset.PairData, acc: pd.DataFrame):
    pairs = data.pairs
    if not {"votes_a", "votes_b"}.issubset(pairs.columns):
        return None
    share = _human_share(pairs)
    consensus = np.maximum(share, 1.0 - share)
    bins = [0.5, 0.6, 0.7, 0.8, 1.0001]
    labels = ["0.5-0.6", "0.6-0.7", "0.7-0.8", "0.8-1.0"]
    binned = pd.cut(consensus, bins=bins, labels=labels, right=False)
    rows = []
    for metric in [m for m in acc.metric if m in data.diffs.columns]:
        diff = data.diffs[metric].to_numpy(dtype=float)
        correct = pd.Series((diff > 0) == pairs.y.to_numpy()).where(~np.isnan(diff))
        for label, group in pairs.groupby(binned, observed=True):
            cc = correct.loc[group.index].dropna()
            rows.append(
                {
                    "metric": metric,
                    "bin": str(label),
                    "n": len(cc),
                    "acc": float(cc.mean()) if len(cc) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def calibration_table(data: dataset.PairData):
    pairs = data.pairs
    if "votes_a" not in pairs.columns:
        return None
    if "num_annotations" in pairs.columns:
        target = (pairs.votes_a / pairs.num_annotations).to_numpy(dtype=float)
    else:
        target = ((pairs.t + 1.0) / 2.0).to_numpy(dtype=float)
    X = data.diffs[data.features].to_numpy(dtype=float)
    keep = ~np.isnan(X).all(axis=1) & ~np.isnan(target)
    X, target = X[keep], target[keep]
    if len(target) < MIN_PAIRS:
        return None
    from sklearn.model_selection import KFold

    pred = np.zeros(len(target))
    for train, test in KFold(5, shuffle=True, random_state=0).split(X):
        head = contract.reference_head()
        pred[test] = np.clip(head.fit(X[train], target[train]).predict(X[test]), 0.0, 1.0)
    try:
        binned = pd.qcut(pred, 6, duplicates="drop")
    except ValueError:
        return None
    frame = pd.DataFrame({"pred": pred, "obs": target})
    rows = []
    for interval, group in frame.groupby(binned, observed=True):
        rows.append(
            {
                "bin_lo": float(interval.left),
                "bin_hi": float(interval.right),
                "mean_pred": float(group.pred.mean()),
                "mean_obs": float(group.obs.mean()),
                "n": int(len(group)),
            }
        )
    return pd.DataFrame(rows)
