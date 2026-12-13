"""Shared paths and registry access for the analysis package.

The canonical corpus registry lives in ``corpora/registry.py``; analysis code
imports it from here so there is exactly one corpus list in the repository.
"""

from corpora import registry
from corpora.paths import (
    RESULTS_ROOT,
    corpus_dir,
    ensure_parent,
    results_dir,
    results_path,
)

CANONICAL_NAMES = registry.CANONICAL_NAMES


def get(name: str) -> registry.CorpusSpec:
    """Return a corpus spec."""
    return registry.get(name)


__all__ = [
    "CANONICAL_NAMES",
    "RESULTS_ROOT",
    "corpus_dir",
    "ensure_parent",
    "get",
    "results_dir",
    "results_path",
]
