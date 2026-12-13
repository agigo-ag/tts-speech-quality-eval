"""Table IV display: the composite recipe table.

``recipe_disjoint.py`` is the only producer of
``<results>/tables/table4_recipe.csv``.  This builder only orders the rows and
formats a LaTeX body; every number comes from that CSV.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from .. import common

DISPLAY = [
    "display",
    "n_pairs",
    "n_eval_pairs",
    "budget",
    "folds",
    "single_metric",
    "single",
    "composite",
    "composite_sd",
    "gain",
    "rel_gain_pct",
    "ceiling",
]


def build(results_root: Path) -> pd.DataFrame:
    path = results_root / "tables" / "table4_recipe.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run `python -m eval.analysis.recipe_disjoint` first")
    table = pd.read_csv(path)
    order = {name: i for i, name in enumerate(common.CANONICAL_NAMES)}
    table["_order"] = table.corpus.map(order).fillna(len(order))
    return table.sort_values("_order").drop(columns="_order")


def latex_body(table: pd.DataFrame) -> str:
    lines = []
    for _, row in table.iterrows():
        lines.append(
            f"{row.display} & {int(row.n_pairs)} & {int(row.budget)} & "
            f"{row.single_metric} & {row.single:.3f} & {row.composite:.3f} & "
            f"{row.gain:+.3f} & {row.rel_gain_pct:+.1f} & "
            f"{'--' if pd.isna(row.ceiling) else f'{row.ceiling:.3f}'} \\\\"
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    try:
        table = build(root)
    except FileNotFoundError as exc:
        print(f"warning: skipping table4: {exc}", file=sys.stderr)
        return 3
    out = root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table[DISPLAY].to_csv(out / "table4_recipe_display.csv", index=False)
    (out / "table4_recipe.tex").write_text(latex_body(table), encoding="utf-8")
    print(table[DISPLAY].round(3).to_string(index=False))
    print(f"\nwrote {out / 'table4_recipe_display.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
