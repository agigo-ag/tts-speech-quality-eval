"""Loudness-normalize a staged corpus to a fixed integrated loudness (LUFS).

The paper describes all audio as normalized to -23 LUFS before scoring.  This
stage is explicit and opt-in: it reads ``<corpus>/clips16k.csv`` (or
``clips.csv``) and writes a parallel data root, ``<out root>/<corpus>/`` with
``wav16k/<clip_id>.wav``, a matching ``clips.csv`` and copies of the corpus
metadata (``pairs.csv``, ``mos.csv``, transcripts, ``annotations/ratings.csv``).
The default out root is ``<data root>/norm``; score and analyze it with
``RFEVAL_DATA_ROOT=<out root>``.

Requires ``pyloudnorm`` (pip install pyloudnorm).  Clips shorter than 0.4 s
cannot be measured reliably and are copied unchanged with a warning.
"""

import argparse
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import common, paths, registry

METADATA = ("pairs.csv", "mos.csv", "transcripts.csv", "annotations/ratings.csv")


def _normalize_one(row: dict, src_dir, dst_dir, target_lufs: float) -> dict:
    import pyloudnorm as pyln

    clip_id = row["clip_id"]
    src = common.safe_join(src_dir, row["path"])
    dst = common.safe_join(dst_dir / "wav16k", f"{clip_id}.wav")
    x, sr = common.read_audio(src)
    y = x
    if len(x) / float(sr) >= 0.4:
        meter = pyln.Meter(sr)
        loudness = meter.integrated_loudness(x.astype(np.float64))
        if np.isfinite(loudness):
            y = pyln.normalize.loudness(x.astype(np.float64), loudness, float(target_lufs))
            peak = float(np.abs(y).max())
            if peak > 0.99:
                y = y / peak * 0.99
    else:
        common.warn(f"{clip_id}: shorter than 0.4 s, copied without normalization")
    y = np.asarray(y, dtype=np.float32)
    common.write_wav(dst, y, sr)
    result = dict(row)
    result["path"] = f"wav16k/{clip_id}.wav"
    result["dur_s"] = round(len(y) / float(sr), 3)
    return result


def stage(corpus: str, data_root=None, out_root=None, target_lufs: float = -23.0, workers: int = 8) -> int:
    src_dir = paths.corpus_dir(corpus, data_root)
    listing = src_dir / "clips16k.csv"
    if not listing.exists():
        listing = src_dir / "clips.csv"
    common.require_file(listing, "run the corpus staging script first")
    clips = pd.read_csv(listing, dtype={"pair_id": str, "clip_id": str})
    if (clips.sr != 16000).any():
        raise SystemExit(
            f"{listing} is not 16 kHz; run `python -m corpora.resample_16k --corpus {corpus}` first"
        )
    dst_dir = paths.corpus_dir(corpus, out_root or paths.corpus_dir("norm", data_root))
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in (*METADATA, f"texts_{corpus}.csv"):
        if (src_dir / name).exists():
            (dst_dir / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_dir / name, dst_dir / name)
    rows = clips.to_dict("records")
    print(f"normalizing {len(rows)} clips from {src_dir} to {target_lufs} LUFS", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        out = list(
            common.progress(
                pool.map(lambda r: _normalize_one(r, src_dir, dst_dir, target_lufs), rows),
                len(rows),
                "normalized",
            )
        )
    common.write_csv(pd.DataFrame(out), dst_dir / "clips.csv")
    print(f"wrote {dst_dir / 'clips.csv'} ({len(out)} clips)")
    return len(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="all", help="corpus name or 'all' for the canonical six")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-root", default=None, help="default: <data root>/norm")
    ap.add_argument("--lufs", type=float, default=-23.0)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    names = registry.CANONICAL_NAMES if args.corpus == "all" else (args.corpus,)
    for name in names:
        if not (paths.corpus_dir(name, args.data_root) / "clips.csv").exists():
            common.warn(f"{name}: not staged, skipping")
            continue
        stage(name, args.data_root, args.out_root, args.lufs, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
