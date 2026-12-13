"""Headline pairwise analysis for TTS-HP.

Inputs (under the data root): ``ttshp/pairs.csv`` and ``ttshp/scores_all.csv``.
Outputs (under the results root): accuracy tables, strategy/consensus
breakdowns, system-level correlations, predictor correlations, calibration
tables, and a generated ``summary.md``.  Every number is computed
from the staged tables; none is typed into this file.

Usage: python -m eval.analysis.analyze [--data-root DIR] [--results-root DIR]
"""

import argparse
import sys
from pathlib import Path

from . import ceilings, common, dataset, system_level
from .tables import (
    accuracy_table,
    calibration_table,
    consensus_table,
    strategy_table,
)


def write_summary(path, data, acc, ceiling):
    lines = ["# TTS-HP pairwise analysis", ""]
    lines.append(
        f"Pairs: {len(data.pairs)} | evaluation population: "
        f"{data.spec.eval_population} | ceiling population: "
        f"{data.spec.ceiling_population} | single-rater ceiling: "
        f"{ceiling[0]:.3f} (n={ceiling[1]})"
    )
    lines += ["", "## Overall pairwise accuracy", "", acc.head(40).to_string(index=False), ""]
    lines += [
        "",
        "Every value above is generated from ttshp/pairs.csv and "
        "ttshp/scores_all.csv; rerun `python -m eval.analysis.analyze`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    data = dataset.load_corpus("ttshp", args.data_root)
    if args.results_root is None:
        out = common.results_dir()
    else:
        out = Path(args.results_root)
        out.mkdir(parents=True, exist_ok=True)
    acc = accuracy_table(data)
    acc.to_csv(out / "accuracy_overall.csv", index=False)

    strategy = strategy_table(data, acc)
    if strategy is not None:
        strategy.to_csv(out / "accuracy_by_strategy_long.csv", index=False)
        strategy.pivot(index="metric", columns="value", values="acc").to_csv(out / "accuracy_by_strategy.csv")
    consensus = consensus_table(data, acc)
    if consensus is not None:
        consensus.to_csv(out / "accuracy_by_consensus_long.csv", index=False)
        consensus.pivot(index="metric", columns="bin", values="acc").to_csv(out / "accuracy_by_consensus.csv")
    for name, table in (
        ("system_level.csv", system_level.system_table(data)),
        ("calibration.csv", calibration_table(data)),
    ):
        if table is not None:
            table.to_csv(out / name, index=False)
    corr = data.scores[data.features].corr(method="spearman")
    corr.to_csv(out / "predictor_correlation.csv")

    ceiling_mask = (
        data.pairs.confident if data.spec.ceiling_population == "confident" else data.pairs.decisive
    )
    ceiling = ceilings.single_rater_ceiling(data.pairs, ceiling_mask)
    write_summary(out / "summary.md", data, acc, ceiling)
    print(open(out / "summary.md", encoding="utf-8").read())
    return 0


if __name__ == "__main__":
    sys.exit(main())
