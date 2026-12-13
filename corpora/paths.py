"""Path resolution for the corpora and analysis packages.

Every path is configurable through an environment variable and defaults to a
repo-relative location.  No machine-specific absolute path appears here.

Environment variables
---------------------
RFEVAL_DATA_ROOT      staged corpora and score tables   (default: <repo>/data)
RFEVAL_RAW_ROOT       downloaded / manually placed raw data (default: <data>/raw)
RFEVAL_RESULTS_ROOT   derived tables, figures, manifests (default: <repo>/results)
RFEVAL_BACKENDS_ROOT  pinned external predictor repos    (default: <repo>/backends)
"""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve(env_var: str, default: Path) -> Path:
    value = os.environ.get(env_var)
    return Path(value).expanduser().resolve() if value else default


DATA_ROOT = _resolve("RFEVAL_DATA_ROOT", REPO_ROOT / "data")
RAW_ROOT = _resolve("RFEVAL_RAW_ROOT", DATA_ROOT / "raw")
RESULTS_ROOT = _resolve("RFEVAL_RESULTS_ROOT", REPO_ROOT / "results")
BACKENDS_ROOT = _resolve("RFEVAL_BACKENDS_ROOT", REPO_ROOT / "backends")


def corpus_dir(name: str, data_root: Path = None) -> Path:
    """Staged corpus directory: <data root>/<name>."""
    return Path(data_root or DATA_ROOT) / name


def raw_dir(name: str, raw_root: Path = None) -> Path:
    """Raw (pre-staging) corpus directory: <raw root>/<name>."""
    return Path(raw_root or RAW_ROOT) / name


def results_dir(*parts: str) -> Path:
    """Return a results subdirectory, creating it if needed."""
    path = RESULTS_ROOT.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_path(*parts: str) -> Path:
    """Return a path under the results root without creating anything."""
    return RESULTS_ROOT.joinpath(*parts)


def ensure_parent(path: Path) -> Path:
    """Create the parent directory of a file path and return the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def display_path(path: Path) -> str:
    """Render a path relative to the repo root when possible (logs, manifests)."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)
