# AGENTS.md

Guide for coding agents. `README.md` covers usage; `eval/README.md` maps every paper table and figure to its producer.

## Setup and checks

```bash
make env-mos
ruff check . && ruff format --check .
```

## Rules

- Keep every file at 300 lines or fewer.
- Ask before adding a dependency or changing a public CLI.
- Never commit corpora, audio or weights; `results/` holds the released figures only.
- Do not add personal paths, secrets or internal hostnames.
