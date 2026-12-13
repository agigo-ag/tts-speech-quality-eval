"""Evaluator-vs-ceiling ladder on TTS-HP, computed from results CSVs.

Rows: the neural single metrics in ``accuracy_overall.csv``, the duration
baseline, the best classical DSP feature, the Table IV composite, and the
single-rater human ceiling from ``ceilings.csv``.  Wilson intervals use each
row's own n.  No value is hardcoded; the data behind the figure is written to
``<results>/figures/fig_ceiling.csv``.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common, contract

NEURAL = [
    ("scoreq_synthetic", "SCOREQ"),
    ("utmos22", "UTMOS"),
    ("utmosv2", "UTMOSv2"),
    ("nisqa_mos", "NISQA"),
    ("dnsmos_ovrl", "DNSMOS"),
    ("distillmos", "Distill-MOS"),
    ("wvmos", "WV-MOS"),
    ("squim_pesq", "SQUIM-PESQ"),
    ("sigmos_loud", "SIGMOS"),
]


def wilson(acc: float, n: int, z: float = 1.96):
    if not n or np.isnan(acc):
        return np.nan, np.nan
    denom = 1 + z * z / n
    center = (acc + z * z / (2 * n)) / denom
    half = z * np.sqrt(acc * (1 - acc) / n + z * z / (4 * n * n)) / denom
    return center - half, center + half


def _row(label, acc, n, source):
    lo, hi = wilson(acc, n)
    return {"label": label, "acc": acc, "ci_lo": lo, "ci_hi": hi, "n": n, "source": source}


def build(results_root: Path) -> tuple:
    acc_path = results_root / "accuracy_overall.csv"
    if not acc_path.exists():
        raise FileNotFoundError(f"missing {acc_path}; run `python -m eval.analysis.analyze` first")
    acc = pd.read_csv(acc_path).set_index("metric")
    rows = []
    for metric, pretty in NEURAL:
        if metric in acc.index:
            rows.append(
                _row(pretty, float(acc.loc[metric, "acc"]), int(acc.loc[metric, "n"]), "accuracy_overall.csv")
            )
    if "dur_s" in acc.index:
        rows.append(
            _row(
                "duration", float(acc.loc["dur_s", "acc"]), int(acc.loc["dur_s", "n"]), "accuracy_overall.csv"
            )
        )
    dsp = [
        (m, float(acc.loc[m, "acc"]), int(acc.loc[m, "n"])) for m in contract.DSP_FEATURES if m in acc.index
    ]
    if dsp:
        metric, value, n = max(dsp, key=lambda item: item[1])
        rows.append(_row(f"best classical DSP ({metric})", value, n, "accuracy_overall.csv"))
    recipe_path = results_root / "tables" / "table4_recipe.csv"
    if not recipe_path.exists():
        raise FileNotFoundError(
            f"missing {recipe_path}; run `python -m eval.analysis.recipe_disjoint` "
            "first (the figure needs the Table IV composite)"
        )
    recipe = pd.read_csv(recipe_path)
    ttshp = recipe[recipe.corpus == "ttshp"]
    if ttshp.empty:
        raise FileNotFoundError(f"{recipe_path} has no ttshp row")
    rows.append(
        _row(
            "composite (Table IV)",
            float(ttshp.composite.iloc[0]),
            int(ttshp.n_eval_pairs.iloc[0]),
            "table4_recipe.csv",
        )
    )
    ceiling_path = results_root / "ceilings.csv"
    if not ceiling_path.exists():
        raise FileNotFoundError(f"missing {ceiling_path}; run `python -m eval.analysis.ceilings` first")
    table = pd.read_csv(ceiling_path)
    hit = table[table.corpus == "ttshp"]
    if hit.empty:
        raise FileNotFoundError(f"{ceiling_path} has no ttshp row")
    return pd.DataFrame(rows), float(hit.ceiling_eval.iloc[0])


def plot(table: pd.DataFrame, ceiling: float, out_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = table.sort_values("acc").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(3.45, 2.95))
    if not np.isnan(ceiling):
        ax.axvspan(0.5, ceiling, color="#cfe8cf", alpha=0.55, lw=0)
        ax.axvline(ceiling, ls=(0, (1, 1.2)), lw=1.3, color="#2e7d32")
        ax.text(ceiling, -0.62, "human ceiling", fontsize=7, color="#2e7d32", ha="right", va="bottom")
    ax.axvline(0.5, ls=(0, (3, 2)), lw=1.0, color="0.4")
    for i, row in data.iterrows():
        color = (
            "#1f6fb2"
            if row.label.startswith("composite")
            else "#e08214"
            if row.label.startswith("best classical")
            else "0.55"
            if row.label == "duration"
            else "#c0392b"
        )
        xerr = [[row.acc - row.ci_lo], [row.ci_hi - row.acc]]
        ax.errorbar(
            row.acc,
            i,
            xerr=xerr,
            fmt="o",
            ms=5,
            color=color,
            ecolor="0.7",
            elinewidth=0.8,
            capsize=2,
            zorder=5,
        )
    ax.set_yticks(range(len(data)))
    ax.set_yticklabels(data.label, fontsize=8)
    ax.set_ylim(-0.7, len(data) - 0.3)
    ax.set_xlabel("human-preference prediction accuracy", fontsize=8.5)
    ax.text(0.5, -0.62, "chance", fontsize=7, color="0.4", ha="center", va="bottom")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(left=False)
    ax.grid(True, axis="x", lw=0.4, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_ceiling.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig_ceiling.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    try:
        table, ceiling = build(root)
    except FileNotFoundError as exc:
        print(f"warning: skipping fig_ceiling: {exc}", file=sys.stderr)
        return 3
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "fig_ceiling.csv", index=False)
    plot(table, ceiling, out)
    print(table.round(3).to_string(index=False))
    print(f"\nwrote {out / 'fig_ceiling.csv'} and .pdf/.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
