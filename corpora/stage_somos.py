"""Stage SOMOS into the canonical corpus layout.

Expected raw tree (user-supplied; audio is not redistributed)::

  <raw>/somos/raw_scores_with_metadata/raw_scores_removed_excess_gt.tsv
  <raw>/somos/audios/**/*.wav

Output: ``somos/{clips.csv,wav16k/,mos.csv,pairs.csv}``.  Only listeners with
reliability >= 0.7 are used (the threshold is a CLI option).  Pairs connect two
systems rendering the same sentence; votes come from listeners who rated both
clips.  SOMOS is CC BY-NC-SA 4.0 (non-commercial), so audio is never committed.
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from . import common, paths

HINT = (
    "SOMOS is user-supplied. Place raw_scores_with_metadata/"
    "raw_scores_removed_excess_gt.tsv and the audios/ tree under the raw "
    "directory (see the SOMOS dataset release for the download)."
)


def stage(raw_root=None, data_root=None, min_reliability: float = 0.7, workers: int = 8) -> dict:
    raw = paths.raw_dir("somos", raw_root)
    ratings_path = common.require_file(
        raw / "raw_scores_with_metadata" / "raw_scores_removed_excess_gt.tsv", HINT
    )
    audio_root = common.require_dir(raw / "audios", HINT)

    r = pd.read_csv(ratings_path, sep="\t")
    required = {"utteranceId", "listenerId", "choice", "systemId", "sentenceId", "listenerReliability"}
    missing = required - set(r.columns)
    if missing:
        common.fail(f"{ratings_path} is missing columns: {sorted(missing)}")
    before = len(r)
    r = r[r.listenerReliability >= min_reliability].copy()
    print(f"ratings={before} reliable(>={min_reliability})={len(r)}", flush=True)

    wavs = {p.stem: p for p in audio_root.rglob("*.wav")}
    r = r[r.utteranceId.isin(wavs)]
    if r.empty:
        common.fail(f"no rated audio files found under {audio_root}")
    print(f"rows with audio={len(r)} clips={r.utteranceId.nunique()}", flush=True)

    out = paths.corpus_dir("somos", data_root)
    out.mkdir(parents=True, exist_ok=True)
    items = sorted(r.utteranceId.unique())

    def one(clip_id):
        dst = out / "wav16k" / f"{clip_id}.wav"
        if not dst.exists():
            dur = common.write_wav16k(wavs[clip_id], dst)
        else:
            dur = common.wav_duration(dst)
        return (clip_id, f"wav16k/{clip_id}.wav", 16000, dur)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        clips = list(common.progress(pool.map(one, items), len(items), "staged"))
    common.write_csv(pd.DataFrame(clips, columns=["clip_id", "path", "sr", "dur_s"]), out / "clips.csv")

    mos = (
        r.groupby("utteranceId")
        .agg(
            mos=("choice", "mean"),
            n_ratings=("choice", "size"),
            system=("systemId", "first"),
            sentence=("sentenceId", "first"),
            clean=("clean", "max"),
        )
        .reset_index()
        .rename(columns={"utteranceId": "clip_id"})
    )
    common.write_csv(mos, out / "mos.csv")
    common.write_csv(
        r[["utteranceId", "listenerId", "choice"]].rename(
            columns={"utteranceId": "clip_id", "listenerId": "rater_id", "choice": "score"}
        ),
        out / "annotations" / "ratings.csv",
    )

    by_clip_listener = {(c, li): s for c, li, s in zip(r.utteranceId, r.listenerId, r.choice)}
    listeners_of = r.groupby("utteranceId").listenerId.apply(set).to_dict()
    pairs = []
    for sentence, group in mos.groupby("sentence"):
        records = group.to_dict("records")
        for i in range(len(records)):
            for j in range(i + 1, len(records)):
                a, b = records[i], records[j]
                if a["system"] == b["system"]:
                    continue
                shared = listeners_of[a["clip_id"]] & listeners_of[b["clip_id"]]
                va = vb = ties = 0
                for listener in shared:
                    sa = by_clip_listener[(a["clip_id"], listener)]
                    sb = by_clip_listener[(b["clip_id"], listener)]
                    if sa > sb:
                        va += 1
                    elif sb > sa:
                        vb += 1
                    else:
                        ties += 1
                pairs.append(
                    (
                        f"somos_{len(pairs):06d}",
                        sentence,
                        a["clip_id"],
                        b["clip_id"],
                        a["mos"],
                        b["mos"],
                        a["system"],
                        b["system"],
                        len(shared),
                        va,
                        vb,
                        ties,
                    )
                )
    p = pd.DataFrame(
        pairs,
        columns=[
            "pair_id",
            "utt",
            "clip_a",
            "clip_b",
            "mos_a",
            "mos_b",
            "sys_a",
            "sys_b",
            "n_shared_raters",
            "votes_a",
            "votes_b",
            "ties",
        ],
    )
    if p.empty:
        common.fail("no same-sentence cross-system pairs could be formed")
    common.write_csv(p, out / "pairs.csv")
    print(f"staged {len(clips)} clips, {len(p)} pairs -> {out}")
    return {"corpus": "somos", "clips": len(clips), "pairs": len(p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default=None, help="default: $RFEVAL_RAW_ROOT")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--min-reliability", type=float, default=0.7)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    stage(args.raw_root, args.data_root, args.min_reliability, args.workers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
