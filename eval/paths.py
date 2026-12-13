"""Score and backend locations for the evaluator.

The data and backend roots come from ``corpora.paths`` (``RFEVAL_DATA_ROOT``,
``RFEVAL_BACKENDS_ROOT``). On top of those:

    SCORES_ROOT      predictor outputs, one subdirectory per corpus
                     default: RFEVAL_DATA_ROOT
    NISQA_REPO       NISQA checkout (run_predict.py, weights/<model>.tar)
                     default: <backends>/nisqa_repo
    DNSMOSPRO_REPO   DNSMOS-Pro checkout (utils.py, runs/<variant>/model_best.pt)
                     default: <backends>/dnsmospro_repo
    SIGMOS_REPO      SIGMOS package directory (sigmos.py + model files)
                     default: <backends>/sig_challenge/ICASSP2024/sigmos

The backend defaults match the layout written by ``scripts/fetch_models.sh``.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from corpora.paths import BACKENDS_ROOT, DATA_ROOT

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _env_path(var: str, default: Path) -> Path:
    value = os.environ.get(var)
    return Path(value).expanduser().resolve() if value else default


def nisqa_repo() -> Path:
    return _env_path("NISQA_REPO", BACKENDS_ROOT / "nisqa_repo")


def dnsmospro_repo() -> Path:
    return _env_path("DNSMOSPRO_REPO", BACKENDS_ROOT / "dnsmospro_repo")


def sigmos_repo() -> Path:
    return _env_path("SIGMOS_REPO", BACKENDS_ROOT / "sig_challenge" / "ICASSP2024" / "sigmos")


def _validate_name(name: str) -> str:
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise ValueError(f"invalid corpus name {name!r}: expected letters, digits, '.', '_' or '-'")
    return name


def corpus_dir(name: str, root: Path | str | None = None) -> Path:
    """Directory holding one staged corpus (``<RFEVAL_DATA_ROOT>/<name>``)."""
    return Path(root or DATA_ROOT) / _validate_name(name)


def scores_dir(name: str, root: Path | str | None = None) -> Path:
    """Directory holding one corpus's score CSVs (``<SCORES_ROOT>/<name>``)."""
    return Path(root or _env_path("SCORES_ROOT", DATA_ROOT)) / _validate_name(name)


def require_dir(path: Path, *, what: str, env_var: str) -> Path:
    """Return ``path`` if it exists, otherwise raise with an actionable message."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"{what} not found at {path}; set {env_var} to its location")
    return path


def require_file(path: Path, *, what: str, env_var: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found at {path}; set {env_var} to its location")
    return path
