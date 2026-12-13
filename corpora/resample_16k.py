"""Build a 16 kHz mono copy of a staged corpus.

Reads ``<corpus>/clips.csv`` (whose ``path`` column is relative to the corpus
directory), resamples every clip to 16 kHz with a polyphase filter, writes
``<corpus>/wav16k/<clip_id>.wav`` and records the result in
``<corpus>/clips16k.csv``.  The input sample rate is read per row, so mixed-rate
corpora are handled without an assert.

Usage: python -m corpora.resample_16k --corpus ttshp [--workers 8]
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import common, paths


def _one(row: dict, out_dir, force: bool) -> dict:
    clip_id = row["clip_id"]
    src = common.safe_join(out_dir, row["path"])
    dst = common.safe_join(out_dir / "wav16k", f"{clip_id}.wav")
    if force or not dst.exists():
        dur = common.write_wav16k(src, dst)
    else:
        dur = common.wav_duration(dst)
    result = dict(row)
    result["path"] = f"wav16k/{clip_id}.wav"
    result["sr"] = 16000
    result["dur_s"] = dur
    return result


def stage(corpus: str, data_root=None, workers: int = 8, force: bool = False) -> int:
    out = paths.corpus_dir(corpus, data_root)
    clips_path = out / "clips.csv"
    common.require_file(clips_path, "run the corpus staging script first")
    clips = pd.read_csv(clips_path, dtype={"pair_id": str, "clip_id": str})
    if "path" not in clips.columns:
        common.fail(f"{clips_path} has no `path` column")
    rows = clips.to_dict("records")
    print(f"resampling {len(rows)} clips from {out}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(common.progress(pool.map(lambda r: _one(r, out, force), rows), len(rows), "resampled"))
    df = pd.DataFrame(results)
    common.write_csv(df, out / "clips16k.csv")
    print(f"wrote {out / 'clips16k.csv'} ({len(df)} clips at 16 kHz)")
    return len(df)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--corpus", default="ttshp")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    stage(args.corpus, args.data_root, args.workers, args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
