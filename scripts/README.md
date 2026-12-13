# Scripts

| Script | What it does |
|---|---|
| `fetch_data.sh` | preflight the corpora and print the gated/manual download steps |
| `fetch_models.sh` | fetch the pinned predictor repositories and weights |
| `prepare_corpora.sh` | stage one or more corpora into `RFEVAL_DATA_ROOT` |
| `score_all.sh` | run the predictor battery and merge the score tables |
| `analyze_all.sh` | run the analysis scripts whose inputs are staged |
| `make_figures.sh` | rebuild tables or figures from the regenerated CSVs |
| `python` | interpreter wrapper used by the Makefile |

Start with `data/README.md` for the corpus list, licenses and download URLs.
The usual path is:

```bash
make data
make backends
make prepare CORPORA=ttshp
make score CORPORA=ttshp
make analyze
```
