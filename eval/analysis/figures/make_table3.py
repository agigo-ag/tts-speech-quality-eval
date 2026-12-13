"""Table III: controlled-intervention detection, from results CSVs.

Reads ``<results>/degradation_control.csv`` and
``<results>/delivery_doseresponse.csv`` and writes a tidy
``<results>/tables/table3_controls.csv`` with one row per source / manipulation
/ dose / metric, plus a mean-over-metrics summary.  No value is typed here.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from .. import common

META = {"metric", "mean_detection"}


def _degradation(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_csv(path)
    rows = []
    kinds = [c for c in table.columns if c not in META and not c.startswith("n_")]
    for _, row in table.iterrows():
        for kind in kinds:
            rows.append(
                {
                    "source": "degradation",
                    "family": "artifact",
                    "kind": kind,
                    "dose": "single",
                    "dose_ord": 1,
                    "metric": row.metric,
                    "n": row.get(f"n_{kind}"),
                    "detection_acc": row[kind],
                }
            )
    return pd.DataFrame(rows)


def _delivery(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_csv(path)
    meta = ["family", "kind", "dose", "dose_ord", "mean_prefers_orig"]
    metrics = [c for c in table.columns if c not in meta]
    long = table.melt(
        id_vars=["family", "kind", "dose", "dose_ord"],
        value_vars=metrics,
        var_name="metric",
        value_name="detection_acc",
    )
    long["n"] = pd.NA
    return long.assign(source="delivery")[
        ["source", "family", "kind", "dose", "dose_ord", "metric", "n", "detection_acc"]
    ]


def build(results_root: Path) -> tuple:
    parts = [
        _degradation(results_root / "degradation_control.csv"),
        _delivery(results_root / "delivery_doseresponse.csv"),
    ]
    parts = [p for p in parts if not p.empty]
    if not parts:
        raise FileNotFoundError(
            "no degradation_control.csv or delivery_doseresponse.csv under "
            f"{results_root}; run the control analyses first"
        )
    tidy = pd.concat(parts, ignore_index=True)
    summary = (
        tidy.groupby(["source", "family", "kind", "dose", "dose_ord"], as_index=False)
        .detection_acc.mean()
        .rename(columns={"detection_acc": "mean_detection"})
    )
    return tidy, summary


def latex_body(summary: pd.DataFrame) -> str:
    lines = []
    for _, row in summary.sort_values(["source", "family", "kind", "dose_ord"]).iterrows():
        lines.append(f"{row.source} & {row.family} & {row.kind} & {row.dose} & {row.mean_detection:.3f} \\\\")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    try:
        tidy, summary = build(root)
    except FileNotFoundError as exc:
        print(f"warning: skipping table3: {exc}", file=sys.stderr)
        return 3
    out = root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tidy.to_csv(out / "table3_controls.csv", index=False)
    summary.to_csv(out / "table3_delivery_summary.csv", index=False)
    (out / "table3_controls.tex").write_text(latex_body(summary), encoding="utf-8")
    print(summary.round(3).to_string(index=False))
    print(f"\nwrote {out / 'table3_controls.csv'} and .tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
