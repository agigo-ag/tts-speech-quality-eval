# Analysis layer

Everything here reads staged corpora under `$RFEVAL_DATA_ROOT` and writes
derived tables and figures under `$RFEVAL_RESULTS_ROOT`. There is one corpus
registry (`corpora/registry.py`), one input contract (`eval/analysis/contract.py`)
and one reference composite (Ridge alpha=50 on standardized pairwise feature
differences). No figure or table value is typed into a script.

## Input contract

Each corpus directory contains:

| File | Required | Contents |
|---|---|---|
| `pairs.csv` | yes | `clip_a`, `clip_b`, human target, grouping metadata |
| `scores_all.csv` | yes | `clip_id` plus numeric predictor columns (TTS-HP is long: `pair_id`, `side`) |
| `clips.csv` | staging | `clip_id`, relative `path`, `sr`, `dur_s` |
| `mos.csv` | MOS corpora | clip-level MOS used for clip correlation |
| `annotations/ratings.csv` | MOS corpora | `clip_id`, `rater_id`, `score` for rater-level ceilings |
| `transcripts.csv` | where shipped | `clip_id` -> text |

`eval/analysis/contract.py` turns `pairs.csv` into a canonical table with:

- `y` — `True` when clip A is human-preferred (vote majority, or higher MOS);
- `t` — graded preference for A: vote-share difference for vote corpora, MOS
  delta for MOS corpora;
- `decisive` — the target is not a tie;
- `confident` — the registry rule: `>=11/15` votes (TTS-HP), `|dMOS| >= 1`
  (BVCC/SOMOS/SingMOS), unanimous votes (SpeechJudge), all pairs (TTS-Arena);
- `group_a`/`group_b` — voice ids (TTS-HP), system ids (MOS corpora), clip ids
  (vote corpora), used for group-disjoint folds.

Each corpus declares two populations in the registry: `eval_population` for
predictor accuracy (the paper scores predictors on all decisive pairs) and
`ceiling_population` for the human ceiling (confident pairs, where the ceiling
is defined). Accuracy tables also report the decisive population as
`acc_decisive`.

**Feature policy.** Composite features are numeric score columns minus
`clip_id`/`pair_id`/`side`, minus `dur_s` (kept as a baseline evaluator only),
minus `wer`/`cer`/`n_ref_words` (direction and coverage differ across corpora),
and minus `abox_*` (partial coverage); the last group is excluded from both
composites and the pairwise tables. Features with pair coverage below 50%
are dropped with a warning.

**Missing data.** Pairs are never dropped by the loader. A metric's accuracy
skips pairs where either side is missing; composite heads impute inside the
fitted pipeline, so no statistic crosses a train/test boundary.

## Reference composite

`contract.reference_head()` is the only composite definition: mean imputation,
standardization, Ridge(alpha=50), fitted on the graded target `t`. All studies
(`recipe_disjoint`, `loco`, `transfer_matrix`, `sample_size_study`,
`analyze_external`, `analyze_speechjudge`, calibration) use it. Table IV uses
group-disjoint folds: a pair is in the test fold only when both clips belong to
held-out groups.

## Scripts and outputs

| Script | Outputs under the results root |
|---|---|
| `analyze.py` | `accuracy_overall.csv`, `accuracy_by_strategy.csv` (+`_long.csv`), `accuracy_by_consensus.csv` (+`_long.csv`), `system_level.csv`, `predictor_correlation.csv`, `calibration.csv`, `summary.md` |
| `analyze_external.py` | `<corpus>/pair_acc.csv`, `clip_corr.csv`, `combination.csv` |
| `analyze_speechjudge.py` | `speechjudge/naturalness_accuracy.csv`, `intelligibility_split.csv`, `per_language.csv`, `family_combination.csv` |
| `degradation_analysis.py` | `degradation_control.csv` |
| `analyze_delivery.py` | `delivery_doseresponse.csv` (wide schema), `delivery_doseresponse_long.csv`, `delivery_doseresponse_mean.csv` |
| `transfer_matrix.py` | `transfer_matrix.csv`, `coverage_curves.csv`, `transfer_blocks.csv` |
| `loco.py` | `loco.csv` |
| `recipe_disjoint.py` | `tables/table4_recipe.csv` (only Table IV producer) |
| `sample_size_study.py` | `data_efficiency.csv`, `data_efficiency_summary.csv` |
| `ceilings.py` | `ceilings.csv` (single-rater ceilings per corpus; rater-level when `annotations/ratings.csv` exists, otherwise vote share) |

## Figure and table builders

| Builder | Reads | Writes |
|---|---|---|
| `figures/make_table1.py` | `manifest.json` | `tables/table1_corpora.csv/.tex` |
| `figures/make_heatmap_table.py` | `accuracy_overall.csv`, `<corpus>/pair_acc.csv`, `ceilings.csv`, `tables/table4_recipe.csv`, optional `speechjudge_grm.csv` | `tables/table2_heatmap.csv/.tex` |
| `figures/make_table3.py` | `degradation_control.csv`, `delivery_doseresponse.csv` | `tables/table3_controls.csv/.tex`, `table3_delivery_summary.csv` |
| `figures/make_table4.py` | `tables/table4_recipe.csv` | `tables/table4_recipe_display.csv/.tex` |
| `figures/fig_ceiling.py` | `accuracy_overall.csv`, `ceilings.csv`, `tables/table4_recipe.csv` | `figures/fig_ceiling.csv/.pdf/.png` |
| `figures/fig1_composite.py` | `tables/table4_recipe.csv` | `figures/fig1_composite.csv/.pdf/.png` |
| `figures/fig2_data_efficiency.py` | `data_efficiency_summary.csv` | `figures/fig2_data_efficiency.csv/.pdf/.png` |
| `figures/make_paper_figures.py` | `transfer_matrix.csv`, `coverage_curves.csv`, optional `calibration.csv` | `figures/fig_transfer`, `fig_recovery` |

The SpeechJudge-GRM row of Table II is optional: it appears when an external
producer writes `results/speechjudge_grm.csv` with columns `corpus, acc`. No
producer ships in this release, and no trained-judge value is
hardcoded.

The analysis scripts resolve paths from `RFEVAL_DATA_ROOT` / `RFEVAL_RESULTS_ROOT`
and accept `--data-root` / `--results-root` overrides, except `ceilings.py`,
which takes `--data-root` and `--out`. The figure and table builders read the
results root and accept `--results-root`. CPU-only; no corpus audio is read by
the analysis layer.
