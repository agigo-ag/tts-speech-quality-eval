SHELL := /bin/bash
.DEFAULT_GOAL := help

# Single-word interpreter wrapper: the shell scripts invoke "$PYTHON" as one
# executable, so a multi-word command such as `uv run --no-sync python` cannot
# be exported directly.  scripts/python prefers the uv-managed .venv created by
# `make env-*` and otherwise falls back to python3.
PYTHON ?= $(CURDIR)/scripts/python

# One data root is shared by the corpora, metrics and analysis packages.
RFEVAL_DATA_ROOT ?= $(CURDIR)/data
RFEVAL_RAW_ROOT ?= $(RFEVAL_DATA_ROOT)/raw
RFEVAL_RESULTS_ROOT ?= $(CURDIR)/results
RFEVAL_BACKENDS_ROOT ?= $(CURDIR)/backends

export RFEVAL_DATA_ROOT RFEVAL_RAW_ROOT RFEVAL_RESULTS_ROOT RFEVAL_BACKENDS_ROOT PYTHON

.PHONY: help env-mos env-prosody env-dev data backends prepare score \
        analyze tables figures clean all

help:
	@echo "TTS speech quality evaluation"
	@echo ""
	@echo "  make env-mos       evaluator environment (uv sync --extra mos --extra dev)"
	@echo "  make env-prosody   evaluator plus the optional GPL-3.0 Praat extra"
	@echo "  make env-dev       lint-only (replaces the evaluator environment)"
	@echo ""
	@echo "  make data          preflight the gated and manual datasets"
	@echo "  make backends      fetch pinned predictor repositories and weights"
	@echo "  make prepare       stage the corpora (CORPORA='ttshp singmos ...')"
	@echo "  make score         run the predictor battery (CORPORA='ttshp ...')"
	@echo "  make analyze       run the analysis scripts"
	@echo "  make tables        rebuild the tables whose inputs are staged"
	@echo "  make figures       rebuild the figures whose inputs are staged"
	@echo ""
	@echo "Path overrides: RFEVAL_DATA_ROOT, RFEVAL_RAW_ROOT, RFEVAL_RESULTS_ROOT,"
	@echo "RFEVAL_BACKENDS_ROOT, SCORES_ROOT (see data/README.md)."

env-mos:
	uv sync --extra mos --extra dev

env-prosody:
	uv sync --extra mos --extra prosody-gpl --extra dev

env-dev:
	uv sync --extra dev

data:
	bash scripts/fetch_data.sh

backends:
	bash scripts/fetch_models.sh

prepare:
	bash scripts/prepare_corpora.sh $(CORPORA)

score:
	bash scripts/score_all.sh $(CORPORA)

analyze:
	bash scripts/analyze_all.sh

tables:
	bash scripts/make_figures.sh tables

figures:
	bash scripts/make_figures.sh figures

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .ruff_cache build dist *.egg-info

all: data backends prepare score analyze tables figures
