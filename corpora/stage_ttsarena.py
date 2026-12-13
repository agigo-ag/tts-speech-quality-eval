"""Stage the TTS-Arena resynthesized preference corpus.

Source: ``typhoon-ai/tts_arena_resynthesized`` (pinned in the registry).  Each
row is a human Arena vote between two systems on the same text; ``path_chosen``
is the human-preferred clip.  We stage 16 kHz mono wavs, a ``pairs.csv`` where
``clip_a`` is the chosen clip (votes_a=1, votes_b=0 by construction), and
``transcripts.csv`` with the shared text.

The dataset card states no license; audio is not redistributed by this repo.
"""

import argparse
import sys

import pandas as pd

from . import common, paths, registry


def _load(revision: str, token: str = None):
    try:
        from datasets import Audio, load_dataset
    except ImportError:
        common.fail("the `datasets` package is required: pip install datasets")
    spec = registry.get("ttsarena")
    ds = load_dataset(spec.source, split="train", revision=revision, token=token)
    for column in ("path_chosen", "path_rejected"):
        if column in ds.column_names:
            ds = ds.cast_column(column, Audio(decode=False))
    return ds


def stage(data_root=None, revision: str = None, limit: int = None, token: str = None) -> dict:
    spec = registry.get("ttsarena")
    revision = revision or spec.revision
    ds = _load(revision, token)
    n = len(ds) if limit is None else min(int(limit), len(ds))
    out = paths.corpus_dir("ttsarena", data_root)
    out.mkdir(parents=True, exist_ok=True)
    print(f"staging {n} TTS-Arena pairs from {spec.source}@{revision}", flush=True)

    clip_rows, pair_rows, text_rows, seen = [], [], [], set()
    for i in range(n):
        r = ds[i]
        vid = r.get("votelog_id", i)
        ca, cb = f"arena{vid}_chosen", f"arena{vid}_rejected"
        try:
            xa, sra = common.decode_audio(r["path_chosen"])
            xb, srb = common.decode_audio(r["path_rejected"])
        except Exception as exc:
            common.warn(f"skipping row {i}: {str(exc)[:100]}")
            continue
        for cid, x, sr in ((ca, xa, sra), (cb, xb, srb)):
            if cid in seen:
                continue
            y = common.resample_audio(x, sr, 16000)
            dur = common.write_wav(common.safe_join(out / "wav16k", f"{cid}.wav"), y, 16000)
            clip_rows.append((cid, f"wav16k/{cid}.wav", 16000, dur))
            seen.add(cid)
        pair_rows.append(
            (
                f"arena_{vid}",
                ca,
                cb,
                1,
                0,
                str(r.get("chosen", "")),
                str(r.get("rejected", "")),
                r.get("text", ""),
            )
        )
        if r.get("text"):
            text_rows.append((ca, r["text"]))
            text_rows.append((cb, r["text"]))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{n} pairs", flush=True)

    if not pair_rows:
        common.fail("staged zero TTS-Arena pairs; check the dataset revision")
    common.write_csv(pd.DataFrame(clip_rows, columns=["clip_id", "path", "sr", "dur_s"]), out / "clips.csv")
    pairs = pd.DataFrame(
        pair_rows, columns=["pair_id", "clip_a", "clip_b", "votes_a", "votes_b", "sys_a", "sys_b", "text"]
    )
    common.write_csv(pairs, out / "pairs.csv")
    common.write_csv(
        pd.DataFrame(text_rows, columns=["clip_id", "text"]).drop_duplicates("clip_id"),
        out / "transcripts.csv",
    )
    print(f"staged {len(clip_rows)} clips, {len(pairs)} pairs -> {out}")
    return {"corpus": "ttsarena", "clips": len(clip_rows), "pairs": len(pairs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--revision", default=None, help="default: registry pin")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--token", default=None)
    args = ap.parse_args(argv)
    stage(args.data_root, args.revision, args.limit, args.token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
