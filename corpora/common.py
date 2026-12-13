"""Shared helpers for corpus staging: audio IO, resampling, hashing, CSV output.

Only the staging scripts import this module; the analysis package is free of
audio dependencies and runs on CPUs with pandas/numpy/scipy/scikit-learn.
"""

import hashlib
import io
import math
import os
import sys
from pathlib import Path
from typing import NoReturn

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly


def fail(message: str) -> NoReturn:
    """Exit with an actionable error message (no traceback for user errors)."""
    raise SystemExit(f"error: {message}")


def require_file(path: Path, hint: str) -> Path:
    """Fail fast when an expected input file is missing."""
    path = Path(path)
    if not path.exists():
        fail(f"missing {path}. {hint}")
    return path


def safe_join(base: Path, part) -> Path:
    """Join a dataset-controlled relative path to ``base``, refusing escapes."""
    path = Path(part)
    if path.is_absolute():
        fail(f"absolute path in dataset metadata: {part}")
    target = (Path(base) / path).resolve()
    if not target.is_relative_to(Path(base).resolve()):
        fail(f"path escapes {base}: {part}")
    return target


def require_dir(path: Path, hint: str) -> Path:
    path = Path(path)
    if not path.is_dir():
        fail(f"missing directory {path}. {hint}")
    return path


def mono(x: np.ndarray) -> np.ndarray:
    """Down-mix to mono and cast to float32."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    return x


def read_audio(path: Path) -> tuple:
    """Read an audio file as (mono float32 array, sample rate)."""
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return mono(x), int(sr)


def decode_audio(value) -> tuple:
    """Decode one Hugging Face ``Audio`` field without requiring torch.

    Handles decoded arrays, raw bytes, and local file paths.  Remote-only paths
    are reported with an actionable message instead of silently skipped.
    """
    if isinstance(value, dict):
        if value.get("array") is not None:
            return mono(value["array"]), int(value["sampling_rate"])
        if value.get("bytes"):
            x, sr = sf.read(io.BytesIO(value["bytes"]), dtype="float32")
            return mono(x), int(sr)
        path = value.get("path")
        if path and os.path.isfile(str(path)):
            return read_audio(path)
        if path:
            fail(
                "audio is only available at a remote path "
                f"({str(path)[:120]}...); download the dataset with the "
                "`datasets` cache enabled or pass a local copy"
            )
    if isinstance(value, (str, os.PathLike)) and os.path.isfile(str(value)):
        return read_audio(value)
    raise TypeError(f"unsupported audio value of type {type(value).__name__}")


def resample_audio(x: np.ndarray, sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample mono audio with a polyphase filter (no torch dependency)."""
    if sr == target_sr:
        return np.asarray(x, dtype=np.float32)
    g = math.gcd(int(sr), int(target_sr))
    up, down = int(target_sr) // g, int(sr) // g
    return resample_poly(np.asarray(x, dtype=np.float32), up, down).astype(np.float32)


def write_wav16k(src: Path, dst: Path) -> float:
    """Read ``src``, resample to 16 kHz mono, write ``dst``; return duration."""
    x, sr = read_audio(src)
    y = resample_audio(x, sr, 16000)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), y, 16000)
    return round(len(y) / 16000.0, 3)


def write_wav(dst: Path, x: np.ndarray, sr: int) -> float:
    """Write a mono waveform and return its duration in seconds."""
    x = mono(x)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst), x, int(sr))
    return round(len(x) / float(sr), 3)


def wav_duration(path: Path) -> float:
    """Duration of an existing WAV in seconds."""
    info = sf.info(str(path))
    return round(info.frames / float(info.samplerate), 3)


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Content hash used by the staging manifest."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def warn(message: str) -> None:
    print(f"warning: {message}", file=sys.stderr, flush=True)


def progress(iterable, total: int, label: str, every: int = 500):
    """Yield items while printing coarse progress to stderr."""
    for i, item in enumerate(iterable):
        if i % every == 0:
            print(f"{label} {i}/{total}", file=sys.stderr, flush=True)
        yield item
    print(f"{label} {total}/{total}", file=sys.stderr, flush=True)
