"""Table II: predictor-by-corpus heatmap, built from results CSVs.

Values:
  TTS-HP        ``<results>/accuracy_overall.csv`` (main population)
  other corpora ``<results>/<corpus>/pair_acc.csv``
  ceilings      ``<results>/ceilings.csv``
  composite     ``<results>/tables/table4_recipe.csv`` (when present)
  SpeechJudge-GRM row ``<results>/speechjudge_grm.csv`` (when present)

No accuracy, ceiling or trained-judge value is hardcoded.  Emits a long CSV and
a LaTeX body with per-column rank colors and best/second-single emphasis.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .. import common

DSP_ROWS = [
    ("spec_flux", "spectral flux"),
    ("crest_factor_db", "crest factor"),
    ("hf_energy_ratio", "HF energy ratio"),
    ("cpps_db", "CPPS (prosody)"),
    ("f0_std_semitones", "F0 std"),
]
NEURAL_ROWS = [
    ("scoreq_synthetic", "SCOREQ"),
    ("utmos22", "UTMOS"),
    ("utmosv2", "UTMOSv2"),
    ("nisqa_mos", "NISQA"),
    ("dnsmos_ovrl", "DNSMOS"),
    ("distillmos", "Distill-MOS"),
    ("wvmos", "WV-MOS"),
    ("squim_pesq", "SQUIM-PESQ"),
    ("sigmos_loud", "SIGMOS"),
    ("plcmos", "PLCMOS"),
    ("scoreq_natural", "SCOREQ-nat"),
    ("dnsmos_p808", "DNSMOS-P808"),
    ("squim_stoi", "SQUIM-STOI"),
    ("dnsmospro_nisqa", "DNSMOS-Pro"),
]


def _metric_map(path: Path) -> dict:
    if not path.exists():
        return {}
    table = pd.read_csv(path)
    if "metric" not in table.columns or "acc" not in table.columns:
        return {}
    return dict(zip(table.metric.astype(str), table.acc.astype(float)))


def load_values(results_root: Path) -> tuple:
    values = {"ttshp": _metric_map(results_root / "accuracy_overall.csv")}
    for name in common.CANONICAL_NAMES:
        if name == "ttshp":
            continue
        values[name] = _metric_map(results_root / name / "pair_acc.csv")
    ceilings = {}
    path = results_root / "ceilings.csv"
    if path.exists():
        table = pd.read_csv(path)
        ceilings = dict(zip(table.corpus, table.ceiling_eval))
    composite = {}
    path = results_root / "tables" / "table4_recipe.csv"
    if path.exists():
        table = pd.read_csv(path)
        composite = dict(zip(table.corpus, table.composite))
    judge = {}
    path = results_root / "speechjudge_grm.csv"
    if path.exists():
        table = pd.read_csv(path)
        if {"corpus", "acc"}.issubset(table.columns):
            judge = dict(zip(table.corpus, table.acc))
    return values, ceilings, composite, judge


def _rank_color(rank: int, n: int) -> str:
    t = rank / (n - 1) if n > 1 else 0.0
    green, yellow, red = (60, 185, 75), (250, 232, 120), (230, 70, 70)
    if t <= 0.5:
        u = t / 0.5
        color = [int(green[i] + u * (yellow[i] - green[i])) for i in range(3)]
    else:
        u = (t - 0.5) / 0.5
        color = [int(yellow[i] + u * (red[i] - yellow[i])) for i in range(3)]
    return f"\\cellcolor[RGB]{{{color[0]},{color[1]},{color[2]}}}"


def build(results_root: Path) -> tuple:
    values, ceilings, composite, judge = load_values(results_root)
    if not any(values.values()) and not ceilings and not composite and not judge:
        raise FileNotFoundError(f"no accuracy, ceiling or judge inputs under {results_root}")
    corpora = list(common.CANONICAL_NAMES)
    display_rows = (
        [("dur_s", "argmax clip duration", "baseline")]
        + [(m, p, "dsp") for m, p in DSP_ROWS]
        + [(m, p, "neural") for m, p in NEURAL_ROWS]
    )
    if judge:
        display_rows.append(("__sj__", "SpeechJudge-GRM", "judge"))
    if composite:
        display_rows.append(("__composite__", "composite (Table IV)", "composite"))

    def value(metric: str, corpus: str) -> float:
        if metric == "__sj__":
            return judge.get(corpus, np.nan)
        if metric == "__composite__":
            return composite.get(corpus, np.nan)
        return values.get(corpus, {}).get(metric, np.nan)

    records, rank_colors, best, second = [], {}, {}, {}
    for corpus in corpora:
        row_values = [(key, value(key, corpus)) for key, _, _ in display_rows]
        valid = [(k, v) for k, v in row_values if not np.isnan(v)]
        order = sorted(valid, key=lambda kv: -kv[1])
        for rank, (key, _) in enumerate(order):
            rank_colors[(key, corpus)] = _rank_color(rank, len(order))
        singles = [(k, v) for k, v in valid if k not in ("dur_s", "__composite__")]
        best[corpus] = max(singles, key=lambda kv: kv[1])[0] if singles else None
        second[corpus] = sorted(singles, key=lambda kv: -kv[1])[1][0] if len(singles) > 1 else None
        for key, val in row_values:
            records.append(
                {
                    "corpus": corpus,
                    "metric": key,
                    "acc": val,
                    "rank": next((r for r, (k, _) in enumerate(order) if k == key), np.nan),
                    "is_best": key == best[corpus],
                    "is_second": key == second[corpus],
                }
            )
    long = pd.DataFrame(records)

    def cell(key: str, corpus: str) -> str:
        val = value(key, corpus)
        if np.isnan(val):
            return "--"
        text = f"{val:.3f}"
        if key == best[corpus]:
            text = f"\\textbf{{{text}}}"
        elif key == second[corpus]:
            text = f"\\underline{{{text}}}"
        return f"{rank_colors.get((key, corpus), '')} {text}"

    lines = [
        "\\emph{human ceiling} & "
        + " & ".join("--" if np.isnan(ceilings.get(c, np.nan)) else f"{ceilings[c]:.3f}" for c in corpora)
        + " \\\\",
        "\\midrule",
        "argmax clip duration & " + " & ".join(cell("dur_s", c) for c in corpora) + " \\\\",
    ]
    for section, family in (("classical DSP", "dsp"), ("neural reference-free", "neural")):
        lines.append(f"\\midrule \\multicolumn{{{len(corpora) + 1}}}{{l}}{{\\emph{{{section}}}}} \\\\")
        for key, pretty, kind in display_rows:
            if kind == family:
                lines.append(f"{pretty} & " + " & ".join(cell(key, c) for c in corpora) + " \\\\")
    for key, pretty, kind in display_rows:
        if kind in ("judge", "composite"):
            lines.append(f"{pretty} & " + " & ".join(cell(key, c) for c in corpora) + " \\\\")
    return long, "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-root", default=None)
    args = ap.parse_args(argv)
    root = Path(args.results_root) if args.results_root else common.RESULTS_ROOT
    try:
        long, latex = build(root)
    except FileNotFoundError as exc:
        print(f"warning: skipping table2: {exc}", file=sys.stderr)
        return 3
    out = root / "tables"
    out.mkdir(parents=True, exist_ok=True)
    long.to_csv(out / "table2_heatmap.csv", index=False)
    (out / "table2_heatmap.tex").write_text(latex, encoding="utf-8")
    print(f"wrote {out / 'table2_heatmap.csv'} and .tex")
    return 0


if __name__ == "__main__":
    sys.exit(main())
