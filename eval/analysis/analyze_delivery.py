"""Dose-response analysis of the delivery / artifact controls.

For every manipulation at every dose, compute the fraction of pairs where a
metric prefers the original over the manipulated clip.  A fidelity metric
should increasingly prefer the original as an artifact grows; the question is
whether it also reacts to growing delivery manipulations.

Reads ``delivery_control`` staged by ``corpora.stage_delivery`` and writes:

  <results>/delivery_doseresponse.csv       wide: one row per dose, one column per metric
  <results>/delivery_doseresponse_long.csv  long: one row per metric per dose
  <results>/delivery_doseresponse_mean.csv  mean over metrics per dose
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import common, dataset

DOSE_ORDER = {
    "25dB": 1,
    "15dB": 2,
    "5kHz": 1,
    "3kHz": 2,
    "6pct": 1,
    "12pct": 2,
    "25pct": 3,
    "3st": 1,
    "6st": 2,
    "3x": 1,
    "6x": 2,
}


def dose_table(data: dataset.ControlData) -> pd.DataFrame:
    pairs, diffs = data.pairs, data.diffs
    rows = []
    for (family, kind, dose), group in pairs.groupby(["family", "kind", "dose"]):
        for metric in diffs.columns:
            diff = diffs.loc[group.index, metric].to_numpy(dtype=float)
            ok = ~np.isnan(diff)
            rows.append(
                {
                    "family": family,
                    "kind": kind,
                    "dose": dose,
                    "dose_ord": DOSE_ORDER.get(dose, 0),
                    "metric": metric,
                    "n": int(ok.sum()),
                    "prefers_orig": float((diff[ok] > 0).mean()) if ok.sum() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def mean_table(table: pd.DataFrame) -> pd.DataFrame:
    grouped = table.groupby(["family", "kind", "dose", "dose_ord"])
    out = grouped.prefers_orig.agg(["mean", "count"]).reset_index()
    return out.rename(columns={"mean": "mean_prefers_orig", "count": "n_metrics"})


def wide_table(table: pd.DataFrame) -> pd.DataFrame:
    """Wide schema: one row per dose, one column per metric."""
    wide = table.pivot_table(
        index=["family", "kind", "dose", "dose_ord"], columns="metric", values="prefers_orig", aggfunc="mean"
    ).reset_index()
    metrics = [c for c in wide.columns if c not in ("family", "kind", "dose", "dose_ord")]
    wide.insert(4, "mean_prefers_orig", wide[metrics].mean(axis=1))
    return wide


def analyze(data_root=None, results_root=None) -> pd.DataFrame:
    data = dataset.load_control("delivery_control", data_root)
    table = dose_table(data)
    out_dir = Path(results_root) if results_root is not None else common.RESULTS_ROOT
    out_dir.mkdir(parents=True, exist_ok=True)
    wide_table(table).to_csv(out_dir / "delivery_doseresponse.csv", index=False)
    table.to_csv(out_dir / "delivery_doseresponse_long.csv", index=False)
    summary = mean_table(table)
    summary.to_csv(out_dir / "delivery_doseresponse_mean.csv", index=False)
    print(summary.round(3).to_string(index=False))
    print(f"\nwrote {out_dir / 'delivery_doseresponse.csv'}")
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
