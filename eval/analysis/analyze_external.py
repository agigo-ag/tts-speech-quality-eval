"""Pairwise and clip-level analysis for a staged external corpus.

For MOS corpora (BVCC, SOMOS, SingMOS) the target is sign(delta MOS) on
same-content cross-system pairs; for vote corpora (SpeechJudge, TTS-Arena) it
is the human majority vote.  Outputs, under ``<results>/<corpus>/``:

  pair_acc.csv     per-metric pairwise accuracy, overall and stratified
  clip_corr.csv    per-metric clip-level Spearman/Pearson vs human MOS
  combination.csv  the reference composite, out-of-fold, same strata

Every value is computed from the staged tables.  ``--min-dmos`` filters the
pair population for MOS corpora (default 0 = all decisive pairs).

Usage: python -m eval.analysis.analyze_external [corpus ...]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import common, contract, dataset

MIN_PAIRS = 100


def _strata(pairs: pd.DataFrame, min_dmos: float):
    """Return the analysis pairs and the stratification masks."""
    mask = pairs.decisive.to_numpy()
    if "mos_a" in pairs.columns:
        dmos = (pairs.mos_a - pairs.mos_b).to_numpy(dtype=float)
        mask = mask & (np.abs(dmos) >= float(min_dmos))
        pairs = pairs[mask]
        dmos = (pairs.mos_a - pairs.mos_b).to_numpy(dtype=float)
        worse = np.minimum(pairs.mos_a, pairs.mos_b).to_numpy(dtype=float)
        strata = {"acc_dmos1": np.abs(dmos) >= 1.0, "acc_bothgood": worse >= 3.5, "acc_onebad": worse < 2.5}
    else:
        pairs = pairs[mask]
        strata = {"acc_confident": pairs.confident.to_numpy(dtype=bool)}
    return pairs, strata


def pair_accuracy(data: dataset.PairData, min_dmos: float = 0.0) -> pd.DataFrame:
    pairs, strata = _strata(data.pairs, min_dmos)
    diffs = data.diffs.loc[pairs.index]
    y = pairs.y.to_numpy()
    rows = []
    for metric in diffs.columns:
        diff = diffs[metric].to_numpy(dtype=float)
        ok = ~np.isnan(diff)
        if ok.sum() < MIN_PAIRS:
            continue
        correct = (diff > 0) == y
        row = {
            "metric": metric,
            "n": int(ok.sum()),
            "acc": float(correct[ok].mean()),
            "p_binom": stats.binomtest(int(correct[ok].sum()), int(ok.sum()), 0.5).pvalue,
        }
        for label, mask in strata.items():
            sel = ok & mask
            row[label] = float(correct[sel].mean()) if sel.sum() > 50 else np.nan
            row[f"n_{label.replace('acc_', '')}"] = int(sel.sum())
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["metric", "n", "acc", "p_binom"])
    return pd.DataFrame(rows).sort_values("acc", ascending=False)


def clip_correlation(data: dataset.PairData) -> pd.DataFrame:
    mos_path = data.corpus_dir / "mos.csv"
    if data.spec.target != "mos" or not mos_path.exists():
        return pd.DataFrame()
    mos = pd.read_csv(mos_path)
    merged = mos.merge(data.scores, on="clip_id")
    rows = []
    for metric in contract.evaluable_columns(data.scores):
        ok = merged[metric].notna() & merged.mos.notna()
        if ok.sum() < MIN_PAIRS:
            continue
        rho, _ = stats.spearmanr(merged.mos[ok], merged[metric][ok])
        pr, _ = stats.pearsonr(merged.mos[ok], merged[metric][ok])
        rows.append({"metric": metric, "n": int(ok.sum()), "spearman": rho, "pearson": pr})
    if not rows:
        return pd.DataFrame(columns=["metric", "n", "spearman", "pearson"])
    return pd.DataFrame(rows).sort_values("spearman", ascending=False)


def combination(data: dataset.PairData, min_dmos: float = 0.0) -> pd.DataFrame:
    pairs, strata = _strata(data.pairs, min_dmos)
    diffs = data.diffs.loc[pairs.index]
    features = [f for f in data.features if diffs[f].notna().mean() > 0.9]
    if len(features) < 2 or len(pairs) < MIN_PAIRS:
        return pd.DataFrame()
    X = diffs[features].to_numpy(dtype=float)
    y = pairs.y.to_numpy()
    t = pairs.t.to_numpy(dtype=float)
    keep = ~np.isnan(X).all(axis=1)
    X, y, t = X[keep], y[keep], t[keep]
    pred = contract.oof_predict(X, t, y) > 0
    correct = pred == y
    row = {
        "corpus": data.spec.name,
        "n": int(len(y)),
        "acc": float(correct.mean()),
        "features": " ".join(features),
    }
    for label, mask in strata.items():
        mask = np.asarray(mask, dtype=bool)[keep]
        row[label] = float(correct[mask].mean()) if mask.sum() > 50 else np.nan
    return pd.DataFrame([row])


def analyze(name: str, data_root=None, results_root=None, min_dmos: float = 0.0) -> dict:
    data = dataset.balance_orientation(dataset.load_corpus(name, data_root))
    if results_root is None:
        out = common.results_dir(name)
    else:
        out = Path(results_root) / name
        out.mkdir(parents=True, exist_ok=True)
    acc = pair_accuracy(data, min_dmos)
    if acc.empty:
        raise contract.ContractError(f"{name}: no metric has >= {MIN_PAIRS} scored pairs")
    acc.to_csv(out / "pair_acc.csv", index=False)
    corr = clip_correlation(data)
    if not corr.empty:
        corr.to_csv(out / "clip_corr.csv", index=False)
    combo = combination(data, min_dmos)
    if not combo.empty:
        combo.to_csv(out / "combination.csv", index=False)
    print(f"==== {name}: {len(data.pairs)} pairs, {len(data.pairs[data.pairs.decisive])} decisive ====")
    print(acc.head(10).round(3).to_string(index=False))
    if not combo.empty:
        print("\nreference composite (out-of-fold):")
        print(combo.round(3).to_string(index=False))
    return {"corpus": name, "pairs": len(data.pairs), "metrics": len(acc)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "corpora", nargs="*", default=None, help="corpus names (default: every staged canonical corpus)"
    )
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--min-dmos", type=float, default=0.0)
    args = ap.parse_args(argv)
    names = args.corpora or [n for n in common.CANONICAL_NAMES if n != "ttshp"]
    done = 0
    for name in names:
        d = common.corpus_dir(name, args.data_root)
        if not ((d / "pairs.csv").exists() and (d / "scores_all.csv").exists()):
            print(f"{name}: not staged, skipping", file=sys.stderr)
            continue
        analyze(name, args.data_root, args.results_root, args.min_dmos)
        done += 1
    return 0 if done else 1


if __name__ == "__main__":
    sys.exit(main())
