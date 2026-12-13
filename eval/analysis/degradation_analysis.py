"""Positive control: per-metric detection of controlled degradations.

A metric detects a degradation when it scores the original above the degraded
copy of the same clip.  Reads ``degradation_control`` staged by
``corpora.stage_degradation`` and writes ``<results>/degradation_control.csv``
with one row per metric and one detection column per degradation kind.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import common, dataset


def detection_table(data: dataset.ControlData) -> pd.DataFrame:
    pairs, diffs = data.pairs, data.diffs
    rows = []
    for metric in diffs.columns:
        row = {"metric": metric}
        rates = []
        for kind, group in pairs.groupby("kind"):
            diff = diffs.loc[group.index, metric].to_numpy(dtype=float)
            ok = ~np.isnan(diff)
            rate = float((diff[ok] > 0).mean()) if ok.sum() else np.nan
            row[kind] = rate
            row[f"n_{kind}"] = int(ok.sum())
            rates.append(rate)
        row["mean_detection"] = float(np.nanmean(rates)) if rates else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def analyze(data_root=None, results_root=None) -> pd.DataFrame:
    data = dataset.load_control("degradation_control", data_root)
    table = detection_table(data)
    out = common.results_path("degradation_control.csv")
    if results_root is not None:
        from pathlib import Path

        out = Path(results_root) / "degradation_control.csv"
    common.ensure_parent(out)
    table.to_csv(out, index=False)
    kinds = [c for c in table.columns if c not in ("metric", "mean_detection") and not c.startswith("n_")]
    print(table[["metric"] + kinds].round(3).to_string(index=False))
    print(f"\nmean detection over metrics: {table[['mean_detection']].mean().round(3).to_dict()}")
    print(f"wrote {out}")
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    analyze(args.data_root, args.results_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
