"""Figure 2: data efficiency of the reference composite.

Reads ``<results>/data_efficiency_summary.csv`` (produced by
``eval.analysis.sample_size_study``), which already carries the 0-pair equal-weight
point and the human ceiling per corpus.  The plotted table is written to
``<results>/figures/fig2_data_efficiency.csv``; no value is hardcoded.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from .. import common

COLORS = ["#2c7fb8", "#d95f02", "#1b9e77", "#7570b3", "#e7298a", "#66a61e"]


def build(results_root: Path) -> pd.DataFrame:
    path = results_root / "data_efficiency_summary.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run `python -m eval.analysis.sample_size_study` first")
    return pd.read_csv(path)


def plot(table: pd.DataFrame, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    corpora = [c for c in common.CANONICAL_NAMES if c in set(table.corpus)]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    for color, corpus in zip(COLORS, corpora):
        group = table[table.corpus == corpus].sort_values("n_train")
        label = group.display.iloc[0] if "display" in group else corpus
        ax.errorbar(
            group.n_train,
            group.acc_mean,
            yerr=group.acc_sd,
            marker="o",
            ms=3.5,
            lw=1.3,
            capsize=2,
            color=color,
            label=label,
        )
        zero = group.zero_sample.iloc[0] if "zero_sample" in group else None
        if zero is not None and pd.notna(zero):
            ax.plot(0, zero, marker="*", ms=7, color=color, zorder=6)
        ceiling = group.ceiling.iloc[0] if "ceiling" in group else None
        if ceiling is not None and pd.notna(ceiling):
            ax.axhline(ceiling, ls=":", lw=0.7, color=color, alpha=0.55)
    ax.axhline(0.5, ls="--", lw=0.8, color="gray")
    ax.set_xlabel("in-domain training pairs (0 = unfitted equal-weight mean)")
    ax.set_ylabel("held-out evaluation-population accuracy")
    ax.set_xlim(-40, table.n_train.max() + 60)
    ax.grid(True, lw=0.4, alpha=0.3)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=7, loc="lower right", frameon=True, framealpha=0.9, edgecolor="none", ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / "fig2_data_efficiency.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig2_data_efficiency.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    try:
        table = build(root)
    except FileNotFoundError as exc:
        print(f"warning: skipping fig2_data_efficiency: {exc}", file=sys.stderr)
        return 3
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "fig2_data_efficiency.csv", index=False)
    plot(table, out)
    print(f"wrote {out / 'fig2_data_efficiency.csv'} and .pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
