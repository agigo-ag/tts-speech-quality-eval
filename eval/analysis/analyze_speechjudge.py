"""SpeechJudge analysis: naturalness, intelligibility and per-language splits.

The corpus carries a naturalness majority vote per pair and per-clip
text-accuracy scores (lower error is better).  Outputs under
``<results>/speechjudge/``:

  naturalness_accuracy.csv   pairwise accuracy vs the naturalness majority
  intelligibility_split.csv  accuracy on intelligibility-differing vs tied pairs
  per_language.csv           per-language accuracy and reference composite
  family_combination.csv     neural / prosody / DSP / all feature families

The reference composite is fitted out-of-fold with the shared contract head;
the descriptive ``best_single_in_language`` column is a maximum over metrics
within the language and is therefore optimistic.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, contract, dataset

MIN_PAIRS = 50


def naturalness_accuracy(data: dataset.PairData) -> pd.DataFrame:
    pairs = data.pairs[data.pairs.decisive.to_numpy()]
    diffs = data.diffs.loc[pairs.index]
    rows = []
    for metric in diffs.columns:
        acc, n = contract.accuracy(diffs[metric].to_numpy(dtype=float), pairs.y.to_numpy())
        if n >= MIN_PAIRS:
            rows.append({"metric": metric, "n": n, "acc": acc})
    return pd.DataFrame(rows).sort_values("acc", ascending=False)


def intelligibility_split(data: dataset.PairData) -> pd.DataFrame:
    pairs = data.pairs[data.pairs.decisive.to_numpy()]
    diffs = data.diffs.loc[pairs.index]
    if not {"intel_a", "intel_b"}.issubset(pairs.columns):
        return pd.DataFrame()
    intel_a = pd.to_numeric(pairs.intel_a, errors="coerce").to_numpy()
    intel_b = pd.to_numeric(pairs.intel_b, errors="coerce").to_numpy()
    differs = ~np.isnan(intel_a) & ~np.isnan(intel_b) & (intel_a != intel_b)
    tied = ~np.isnan(intel_a) & ~np.isnan(intel_b) & (intel_a == intel_b)
    intel_pref_a = intel_a < intel_b
    y = pairs.y.to_numpy()
    rows = []
    for metric in diffs.columns:
        diff = diffs[metric].to_numpy(dtype=float)
        acc_intel, n_intel = contract.accuracy(diff, intel_pref_a, differs)
        acc_all, n_all = contract.accuracy(diff, y)
        acc_tied, n_tied = contract.accuracy(diff, y, tied)
        if n_intel >= MIN_PAIRS:
            rows.append(
                {
                    "metric": metric,
                    "n_intel_differs": n_intel,
                    "acc_intel_differs": acc_intel,
                    "n_naturalness_all": n_all,
                    "acc_naturalness_all": acc_all,
                    "n_intel_tied": n_tied,
                    "acc_naturalness_intel_tied": acc_tied,
                }
            )
    return pd.DataFrame(rows)


def _oof_composite(X: np.ndarray, y: np.ndarray, t: np.ndarray) -> float:
    keep = ~np.isnan(X).all(axis=1)
    X, y, t = X[keep], y[keep], t[keep]
    if len(y) < MIN_PAIRS:
        return float("nan")
    pred = contract.oof_predict(X, t, y) > 0
    return float((pred == y).mean())


def per_language(data: dataset.PairData) -> pd.DataFrame:
    pairs = data.pairs[data.pairs.decisive.to_numpy()]
    if "language_setting" not in pairs.columns:
        return pd.DataFrame()
    diffs = data.diffs.loc[pairs.index]
    rows = []
    for language, group in pairs.groupby("language_setting"):
        if len(group) < 100:
            continue
        sub = diffs.loc[group.index]
        y = group.y.to_numpy()
        accs = {}
        for metric in sub.columns:
            acc, n = contract.accuracy(sub[metric].to_numpy(dtype=float), y)
            if n >= MIN_PAIRS:
                accs[metric] = acc
        if not accs:
            continue
        best = max(accs, key=accs.get)
        combo = _oof_composite(sub[data.features].to_numpy(dtype=float), y, group.t.to_numpy(dtype=float))
        rows.append(
            {
                "language": language,
                "n": len(group),
                "utmosv2": accs.get("utmosv2", np.nan),
                "best_single_metric": best,
                "best_single_in_language": accs[best],
                "reference_composite_oof": combo,
            }
        )
    return pd.DataFrame(rows)


def family_combination(data: dataset.PairData) -> pd.DataFrame:
    pairs = data.pairs[data.pairs.decisive.to_numpy()]
    diffs = data.diffs.loc[pairs.index]
    y = pairs.y.to_numpy()
    families = {}
    for metric in data.features:
        families.setdefault(contract.feature_family(metric), []).append(metric)
    families["all"] = list(data.features)
    rows = []
    for family, features in families.items():
        features = [f for f in features if f in diffs.columns]
        if not features:
            continue
        acc = _oof_composite(diffs[features].to_numpy(dtype=float), y, pairs.t.to_numpy(dtype=float))
        rows.append(
            {"family": family, "n_features": len(features), "acc_oof": acc, "n_pairs": int(len(pairs))}
        )
    return pd.DataFrame(rows)


def analyze(data_root=None, results_root=None) -> dict:
    data = dataset.load_corpus("speechjudge", data_root)
    out = common.results_dir("speechjudge") if results_root is None else Path(results_root) / "speechjudge"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "naturalness_accuracy.csv": naturalness_accuracy(data),
        "intelligibility_split.csv": intelligibility_split(data),
        "per_language.csv": per_language(data),
        "family_combination.csv": family_combination(data),
    }
    for filename, table in tables.items():
        if not table.empty:
            table.to_csv(out / filename, index=False)
            print(f"wrote {out / filename}")
    print(f"speechjudge: {len(data.pairs)} pairs, {int(data.pairs.decisive.sum())} decisive")
    return {"corpus": "speechjudge", "pairs": len(data.pairs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    analyze(args.data_root, args.results_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
