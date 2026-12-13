"""Stage SpeechJudge-Data (RMSnow/SpeechJudge-Data) from parquet shards.

The paper's subset is the six ``dev`` shards plus the first 24 of 200 ``other``
shards; both lists are explicit CLI options so the subset is reproducible.
Each row holds two audio clips, a naturalness label, per-rater naturalness
annotations and per-clip text-accuracy scores.  We stage 16 kHz mono wavs,
``pairs.csv`` (naturalness votes + intelligibility), and ``transcripts.csv``
(clip_id -> text) for the WER runner.

The dataset is gated (CC BY-NC 4.0): accept the terms on the Hub and run
``hf auth login`` first.  Revision is pinned in ``corpora/registry.py``.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import common, paths, registry


def _shard_url(repo: str, revision: str, shard: str) -> str:
    return f"hf://datasets/{repo}@{revision}/{shard}"


def _stage_audio(value, dst) -> float:
    if dst.exists():
        return common.wav_duration(dst)
    x, sr = common.decode_audio(value)
    y = common.resample_audio(x, sr, 16000)
    return common.write_wav(dst, y, 16000)


def stage(data_root=None, revision: str = None, dev_shards: int = 6, other_shards: int = 24) -> dict:
    spec = registry.get("speechjudge")
    revision = revision or spec.revision
    out = paths.corpus_dir("speechjudge", data_root)
    out.mkdir(parents=True, exist_ok=True)
    shards = [f"dev-{i:05d}-of-00006.parquet" for i in range(dev_shards)]
    shards += [f"other-{i:05d}-of-00200.parquet" for i in range(other_shards)]

    clip_rows, pair_rows, text_rows, seen = [], [], [], set()
    read_ok, skipped = 0, 0
    for shard in shards:
        url = _shard_url(spec.source, revision, shard)
        try:
            df = pd.read_parquet(url)
        except Exception as exc:
            text = str(exc).lower()
            if "gated" in text or "401" in text or "authenticated" in text:
                common.fail(
                    f"{spec.source} is gated. Accept the terms at "
                    f"https://huggingface.co/datasets/{spec.source} and run "
                    "`hf auth login`, then retry."
                )
            common.warn(f"skipping {shard}: {str(exc)[:120]}")
            continue
        read_ok += 1
        for _, r in df.iterrows():
            pid = f"{r['subset']}_{r['language_setting']}_{r['index']}"
            ca, cb = f"{pid}_A", f"{pid}_B"
            try:
                da = _stage_audio(r.audioA, common.safe_join(out / "wav16k", f"{ca}.wav"))
                db = _stage_audio(r.audioB, common.safe_join(out / "wav16k", f"{cb}.wav"))
            except Exception:
                skipped += 1
                continue
            for cid, dur in ((ca, da), (cb, db)):
                if cid not in seen:
                    clip_rows.append((cid, f"wav16k/{cid}.wav", 16000, dur))
                    seen.add(cid)
            ta = float(np.mean(r.audioA_text_accuracy)) if r.audioA_text_accuracy is not None else np.nan
            tb = float(np.mean(r.audioB_text_accuracy)) if r.audioB_text_accuracy is not None else np.nan
            ann = list(r.naturalness_annotation) if r.naturalness_annotation is not None else []
            va = sum(1 for a in ann if str(a).startswith("A"))
            vb = sum(1 for a in ann if str(a).startswith("B"))
            pair_rows.append(
                (
                    pid,
                    ca,
                    cb,
                    r.naturalness_label,
                    va,
                    vb,
                    len(ann),
                    ta,
                    tb,
                    r.language_setting,
                    r.subset,
                    r.target_text,
                )
            )
            if r.target_text:
                text_rows.append((ca, r.target_text))
                text_rows.append((cb, r.target_text))
        print(f"{shard}: cumulative {len(pair_rows)} pairs", flush=True)

    if not pair_rows:
        common.fail(
            f"staged zero pairs from {read_ok} shard(s). Check HF authentication "
            f"and that the dataset revision {revision} still contains these shards."
        )
    if skipped:
        common.warn(f"skipped {skipped} rows with undecodable audio")

    common.write_csv(pd.DataFrame(clip_rows, columns=["clip_id", "path", "sr", "dur_s"]), out / "clips.csv")
    pairs = pd.DataFrame(
        pair_rows,
        columns=[
            "pair_id",
            "clip_a",
            "clip_b",
            "label",
            "votes_a",
            "votes_b",
            "n_ann",
            "intel_a",
            "intel_b",
            "language_setting",
            "subset",
            "target_text",
        ],
    )
    common.write_csv(pairs, out / "pairs.csv")
    common.write_csv(
        pd.DataFrame(text_rows, columns=["clip_id", "text"]).drop_duplicates("clip_id"),
        out / "transcripts.csv",
    )
    print(f"staged {len(clip_rows)} clips, {len(pairs)} pairs -> {out}")
    print("languages:", pairs.language_setting.value_counts().to_dict())
    return {"corpus": "speechjudge", "clips": len(clip_rows), "pairs": len(pairs)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--revision", default=None, help="default: registry pin")
    ap.add_argument("--dev-shards", type=int, default=6)
    ap.add_argument(
        "--other-shards", type=int, default=24, help="number of other-XXXXX shards to read (paper subset: 24)"
    )
    args = ap.parse_args(argv)
    stage(args.data_root, args.revision, args.dev_shards, args.other_shards)
    return 0


if __name__ == "__main__":
    sys.exit(main())
