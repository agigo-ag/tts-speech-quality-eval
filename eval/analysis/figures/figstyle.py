"""Shared matplotlib styling for the paper figures."""

from pathlib import Path


def _style():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.linewidth": 0.7,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.35,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.5,
            "figure.dpi": 200,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def _save(fig, out_dir: Path, name: str) -> None:
    import matplotlib.pyplot as plt

    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {out_dir / name}.pdf/.png")


def _panel_tag(ax, text):
    ax.text(0.0, 1.06, text, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")


def _clean(ax):
    ax.grid(True, ls="-", lw=0.4, alpha=0.35)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
