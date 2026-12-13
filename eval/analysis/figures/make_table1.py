"""Table I: corpus table from the staging manifest.

Reads ``<results>/manifest.json`` written by ``corpora.verify`` and writes
``<results>/tables/table1_corpora.csv`` plus a LaTeX body.  Counts, revisions
and licenses come from the manifest; nothing is typed here.
"""

import argparse
import json
import math
import sys
from pathlib import Path

from .. import common

COLUMNS = [
    "corpus",
    "display",
    "target",
    "regime",
    "source",
    "revision",
    "license",
    "gate",
    "n_clips",
    "n_pairs",
    "n_confident_pairs",
    "status",
]


def build(manifest_path: Path) -> "object":
    import pandas as pd

    if not manifest_path.exists():
        raise FileNotFoundError(f"missing {manifest_path}; run `python -m corpora.verify` first")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = []
    for entry in manifest.get("corpora", []):
        if entry.get("corpus") not in common.CANONICAL_NAMES:
            continue  # positive controls are not benchmark corpora
        row = {column: entry.get(column) for column in COLUMNS}
        row["revision"] = row["revision"] or "manual"
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(value) -> str:
    return "--" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)


def latex_body(table) -> str:
    lines = []
    for _, row in table.iterrows():
        cells = [
            _fmt(row.display),
            _fmt(row.target),
            _fmt(row.regime),
            _fmt(row.n_clips),
            _fmt(row.n_pairs),
            _fmt(row.n_confident_pairs),
            _fmt(row.license),
            _fmt(row.revision),
        ]
        lines.append(" & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    try:
        table = build(root / "manifest.json")
    except FileNotFoundError as exc:
        print(f"warning: skipping table1: {exc}", file=sys.stderr)
        return 3
    out = root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "table1_corpora.csv", index=False)
    (out / "table1_corpora.tex").write_text(latex_body(table), encoding="utf-8")
    print(table.to_string(index=False))
    print(f"\nwrote {out / 'table1_corpora.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
