"""Stage SingMOS-Pro (TangRain/SingMOS-Pro) as the cross-domain corpus.

The dataset ships a metadata.json with one record per clip (``id``, ``wav``,
``judge_score`` list, ``system``, ``raw_wav_id``).  We write 16 kHz mono wavs,
a clip-level naturalness MOS table, and same-content cross-system pairs.

Revision and license are pinned in ``corpora/registry.py`` (CC BY 4.0).  The
snapshot is downloaded into the raw root; staged audio lives under the data
root and is not committed.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import common, paths, registry


def _download(revision: str, raw: object) -> object:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        common.fail("huggingface_hub is required: pip install huggingface_hub")
    spec = registry.get("singmos")
    raw.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        spec.source,
        repo_type="dataset",
        revision=revision,
        local_dir=str(raw),
        max_workers=16,
    )
    return path


def stage(raw_root=None, data_root=None, revision: str = None, workers: int = 8) -> dict:
    spec = registry.get("singmos")
    revision = revision or spec.revision
    raw = paths.raw_dir("singmos", raw_root)
    _download(revision, raw)
    meta_path = common.require_file(raw / "metadata.json", "unexpected SingMOS-Pro snapshot layout")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not meta:
        common.fail(f"{meta_path} is empty")
    print(f"downloaded {len(meta)} SingMOS-Pro records at {revision}", flush=True)

    out = paths.corpus_dir("singmos", data_root)
    out.mkdir(parents=True, exist_ok=True)

    def one(rec):
        cid = rec["id"]
        src = common.safe_join(raw, rec["wav"])
        dst = common.safe_join(out / "wav16k", f"{cid}.wav")
        if not dst.exists():
            if not src.exists():
                return None
            dur = common.write_wav16k(src, dst)
        else:
            dur = common.wav_duration(dst)
        return (cid, f"wav16k/{cid}.wav", 16000, dur)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        staged = [x for x in common.progress(pool.map(one, meta), len(meta), "staged") if x]
    if not staged:
        common.fail("no SingMOS-Pro clips could be staged")
    common.write_csv(pd.DataFrame(staged, columns=["clip_id", "path", "sr", "dur_s"]), out / "clips.csv")

    rows = []
    for rec in meta:
        scores = rec.get("judge_score") or []
        rows.append(
            (
                rec["id"],
                float(np.mean(scores)) if scores else np.nan,
                len(scores),
                rec.get("system", ""),
                rec.get("raw_wav_id", ""),
                rec.get("dataset", ""),
            )
        )
    mos = pd.DataFrame(rows, columns=["clip_id", "mos", "n_ratings", "system", "raw_wav_id", "dataset"])
    common.write_csv(mos, out / "mos.csv")
    rating_rows = []
    for rec in meta:
        judges = rec.get("judge_score") or []
        judge_ids = rec.get("judge_id") or [f"j{k}" for k in range(len(judges))]
        for k, score in enumerate(judges):
            rating_rows.append(
                (rec["id"], str(judge_ids[k]) if k < len(judge_ids) else f"j{k}", float(score))
            )
    if rating_rows:
        common.write_csv(
            pd.DataFrame(rating_rows, columns=["clip_id", "rater_id", "score"]),
            out / "annotations" / "ratings.csv",
        )

    pairs = []
    for raw_id, group in mos.groupby("raw_wav_id"):
        if not raw_id:
            continue
        records = group.to_dict("records")
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                a, b = records[i], records[j]
                if a["system"] == b["system"]:
                    continue
                if np.isnan(a["mos"]) or np.isnan(b["mos"]):
                    continue
                pairs.append(
                    (
                        f"singmos_{len(pairs):06d}",
                        raw_id,
                        a["clip_id"],
                        b["clip_id"],
                        a["mos"],
                        b["mos"],
                        a["system"],
                        b["system"],
                        a["dataset"],
                    )
                )
    p = pd.DataFrame(
        pairs, columns=["pair_id", "utt", "clip_a", "clip_b", "mos_a", "mos_b", "sys_a", "sys_b", "dataset"]
    )
    if p.empty:
        common.fail("no same-content cross-system pairs could be formed")
    common.write_csv(p, out / "pairs.csv")
    print(f"staged {len(staged)} clips, {len(p)} pairs -> {out}")
    return {"corpus": "singmos", "clips": len(staged), "pairs": len(p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default=None, help="default: $RFEVAL_RAW_ROOT")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--revision", default=None, help="default: registry pin")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    stage(args.raw_root, args.data_root, args.revision, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
