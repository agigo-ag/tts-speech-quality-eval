"""Figure 1 panel (b): composite vs best single metric per corpus.

Reads ``<results>/tables/table4_recipe.csv`` (the only Table IV producer) and
plots the paired comparison.  The data behind the figure is written to
``<results>/figures/fig1_composite.csv``; no value is hardcoded.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from .. import common
from .make_table4 import build

COLORS = {"single": "#D55E00", "composite": "#0072B2", "ceiling": "#009E73"}


def plot(table: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    y = list(range(len(table)))[::-1]
    ax.axvline(0.5, color="0.35", ls=(0, (3, 2)), lw=1.0)
    for yi, (_, row) in zip(y, table.iterrows()):
        ax.annotate(
            "",
            xy=(row.composite, yi),
            xytext=(row.single, yi),
            arrowprops=dict(arrowstyle="-|>", color="0.55", lw=1.4, shrinkA=4.5, shrinkB=4.5),
        )
        ax.plot(row.single, yi, "o", color=COLORS["single"], ms=6.5, zorder=5)
        ax.plot(row.composite, yi, "o", color=COLORS["composite"], ms=6.5, zorder=5)
        if "ceiling" in table.columns and pd.notna(row.get("ceiling")):
            ax.plot(row.ceiling, yi, "|", color=COLORS["ceiling"], ms=11, mew=1.6, zorder=4)
    ax.plot([], [], "o", color=COLORS["single"], label="best single metric")
    ax.plot([], [], "o", color=COLORS["composite"], label="composite")
    if "ceiling" in table.columns and table.ceiling.notna().any():
        ax.plot([], [], "|", color=COLORS["ceiling"], label="human ceiling")
    ax.set_yticks(y)
    ax.set_yticklabels(table.display)
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.set_xlabel("pairwise accuracy with human preference")
    ax.text(0.5, len(table) - 0.45, "chance", color="0.35", fontsize=7.5, ha="center", va="top")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(True, axis="x", lw=0.4, alpha=0.3)
    ax.legend(
        loc="lower right",
        frameon=True,
        framealpha=0.92,
        edgecolor="none",
        handlelength=1.0,
        labelspacing=0.3,
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_composite.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig1_composite.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    try:
        table = build(root)
    except FileNotFoundError as exc:
        print(f"warning: skipping fig1_composite: {exc}", file=sys.stderr)
        return 3
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    columns = [
        "corpus",
        "display",
        "single_metric",
        "single",
        "composite",
        "composite_sd",
        "gain",
        "rel_gain_pct",
        "ceiling",
    ]
    table[[c for c in columns if c in table.columns]].to_csv(out / "fig1_composite.csv", index=False)
    plot(table, out)
    print(table[["display", "single", "composite", "ceiling"]].round(3).to_string(index=False))
    print(f"\nwrote {out / 'fig1_composite.csv'} and .pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
