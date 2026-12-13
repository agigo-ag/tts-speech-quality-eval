"""System-level (Bradley-Terry) correlations for TTS-HP.

Compares per-system human strength from within-strategy votes with the mean
predictor score over the clips of that system.  A metric that ranks systems
correctly can still fail at the pair level, and vice versa.
"""

import numpy as np
import pandas as pd
from scipy import stats

from . import dataset


def _bradley_terry(items, wins):
    index = {item: k for k, item in enumerate(items)}
    strength = np.zeros(len(items))
    for _ in range(500):
        new = np.zeros_like(strength)
        for k, item in enumerate(items):
            num = den = 0.0
            for (i, j), w in wins.items():
                if i == item:
                    n_ij = w + wins.get((j, i), 0)
                    num += w
                    den += n_ij / (np.exp(strength[index[i]]) + np.exp(strength[index[j]]))
            new[k] = np.log(num / den) if num > 0 and den > 0 else strength[k]
        if np.abs(new - strength).max() < 1e-8:
            strength = new
            break
        strength = new
    return {item: strength[index[item]] for item in items}


def system_table(data: dataset.PairData):
    pairs, scores = data.pairs, data.scores
    if "strategy" not in pairs.columns:
        return None
    levels = [("model", "1_model_gap", "model_id"), ("voice", "3_voice_gap", "voice_name")]
    rows = []
    for level, strategy, column in levels:
        cols = (f"a_{column}", f"b_{column}")
        if not all(c in pairs.columns for c in cols):
            continue
        subset = pairs[pairs.strategy == strategy]
        wins = {}
        for _, row in subset.iterrows():
            wins[(row[cols[0]], row[cols[1]])] = wins.get((row[cols[0]], row[cols[1]]), 0) + row.votes_a
            wins[(row[cols[1]], row[cols[0]])] = wins.get((row[cols[1]], row[cols[0]]), 0) + row.votes_b
        if not wins:
            continue
        items = sorted({item for pair in wins for item in pair})
        human = pd.Series(_bradley_terry(items, wins))
        meta = subset.assign(a=subset[cols[0]], b=subset[cols[1]])[["pair_id", "a", "b"]]
        merged = scores.merge(meta, on="pair_id")
        merged["system"] = np.where(merged.side == "a", merged.a, merged.b)
        for metric in data.features:
            means = merged.groupby("system")[metric].mean().reindex(human.index)
            if means.isna().any():
                continue
            rho, _ = stats.spearmanr(human, means)
            tau, _ = stats.kendalltau(human, means)
            rows.append(
                {"level": level, "n_systems": len(human), "metric": metric, "spearman": rho, "kendall": tau}
            )
    return pd.DataFrame(rows) if rows else None
