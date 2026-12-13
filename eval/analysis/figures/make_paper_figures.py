"""Publication figures assembled from results CSVs.

  fig_transfer  cross-corpus transfer heatmap from transfer_matrix.csv
  fig_recovery  (a) risk-coverage from coverage_curves.csv;
                (b) reliability from calibration.csv, when present

Every plotted value is read from a results CSV; nothing is typed here.  The
transfer figure requires the full six-corpus matrix (use --allow-partial for a
local subset).
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

from .. import common
from .figstyle import _clean, _panel_tag, _save, _style

COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
FULL, COL, BANNER_H = 7.16, 3.45, 2.85


def _transfer(results_root: Path, out_dir: Path, allow_partial: bool) -> None:
    import matplotlib.pyplot as plt

    path = results_root / "transfer_matrix.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; run `python -m eval.analysis.transfer_matrix` first")
    matrix = pd.read_csv(path, index_col=0).astype(float)
    if list(matrix.index) != list(matrix.columns):
        raise ValueError("transfer_matrix.csv index and columns differ")
    canonical = [name for name in common.CANONICAL_NAMES if name in matrix.index and name in matrix.columns]
    if len(canonical) != len(matrix.index):
        print(
            f"warning: transfer_matrix.csv has {len(matrix)} corpora; "
            f"plotting the canonical {len(canonical)} "
            f"({', '.join(canonical)})",
            file=sys.stderr,
        )
    matrix = matrix.loc[canonical, canonical]
    if not allow_partial and len(matrix) != len(common.CANONICAL_NAMES):
        raise ValueError(
            f"transfer matrix is {len(matrix)}x{len(matrix)}; the paper figure "
            "needs all six corpora (pass --allow-partial to plot a subset)"
        )
    labels = [common.get(name).display for name in matrix.index]
    fig, ax = plt.subplots(figsize=(COL + 0.5, 3.15))
    im = ax.imshow(matrix.values, cmap="RdYlGn", vmin=0.45, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(matrix)))
    ax.set_xticklabels(labels, fontsize=7.5, rotation=30, ha="right")
    ax.set_yticks(range(len(matrix)))
    ax.set_yticklabels(labels, fontsize=7.5)
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            value = matrix.values[i, j]
            color = "black" if 0.55 < value < 0.9 else "white"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7, color=color)
    ax.set_xlabel("evaluated on")
    ax.set_ylabel("trained on")
    bar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    bar.set_label("pairwise accuracy", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    _save(fig, out_dir, "fig_transfer")


def _recovery(results_root: Path, out_dir: Path) -> None:
    import matplotlib.pyplot as plt

    coverage_path = results_root / "coverage_curves.csv"
    calibration_path = results_root / "calibration.csv"
    if not coverage_path.exists():
        raise FileNotFoundError(f"missing {coverage_path}; run `python -m eval.analysis.transfer_matrix`")
    coverage = pd.read_csv(coverage_path)
    calibration = pd.read_csv(calibration_path) if calibration_path.exists() else None
    if calibration is None:
        fig, left = plt.subplots(figsize=(FULL * 1.32 / 2.32, BANNER_H))
    else:
        fig, (left, right) = plt.subplots(
            1, 2, figsize=(FULL, BANNER_H), gridspec_kw={"width_ratios": [1.32, 1.0]}
        )
    points = [("acc@25", 25), ("acc@50", 50), ("acc@100", 100)]
    for color, (_, row) in zip(COLORS, coverage.iterrows()):
        values = [row[key] for key, _ in points]
        left.plot(
            [p[1] for p in points],
            values,
            "-o",
            color=color,
            label=common.get(row.corpus).display if row.corpus in common.CANONICAL_NAMES else row.corpus,
        )
    left.axhline(0.5, color="0.35", ls=(0, (3, 2)), lw=1.0)
    left.set_xlim(20, 105)
    left.set_xticks([25, 50, 75, 100])
    left.set_xlabel("coverage (%): fraction of pairs answered, most confident first")
    left.set_ylabel("in-domain accuracy (out-of-fold)")
    _clean(left)
    if calibration is None:
        left.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, handlelength=1.4)
    else:
        left.legend(
            loc="lower left",
            frameon=True,
            framealpha=0.92,
            edgecolor="none",
            ncol=2,
            handlelength=1.4,
            columnspacing=0.9,
            labelspacing=0.3,
        )
    if calibration is not None:
        _panel_tag(left, "(a)")
        right.plot(
            [0.38, 0.62], [0.38, 0.62], color="0.5", ls=(0, (3, 2)), lw=1.0, label="perfect calibration"
        )
        right.plot(
            calibration.mean_pred, calibration.mean_obs, "-o", color=COLORS[0], label="vote-share head"
        )
        right.set_xlabel("predicted vote share")
        right.set_ylabel("observed human vote share")
        right.set_xlim(0.38, 0.62)
        right.set_ylim(0.38, 0.62)
        right.set_aspect("equal")
        right.set_xticks([0.4, 0.5, 0.6])
        right.set_yticks([0.4, 0.5, 0.6])
        _clean(right)
        right.legend(loc="upper left", frameon=False, handlelength=1.4)
        _panel_tag(right, "(b)")
    fig.tight_layout(w_pad=1.6)
    _save(fig, out_dir, "fig_recovery")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--only", choices=["transfer", "recovery"], default=None)
    args = ap.parse_args(argv)
    _style()
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    tasks = {
        "transfer": lambda: _transfer(root, out, args.allow_partial),
        "recovery": lambda: _recovery(root, out),
    }
    selected = [args.only] if args.only else list(tasks)
    built, skipped = 0, 0
    for name in selected:
        try:
            tasks[name]()
            built += 1
        except FileNotFoundError as exc:
            print(f"warning: skipping fig_{name}: {exc}", file=sys.stderr)
            skipped += 1
    print(f"figures built: {built}; skipped for missing inputs: {skipped}")
    return 3 if built == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
