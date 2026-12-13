"""Stage BVCC (VoiceMOS 2022 main track) into the canonical corpus layout.

Expected raw tree (user-supplied; audio is not redistributed)::

  <raw>/bvcc/main/secret_utt_mappings.txt   # anon_wav<TAB>original_name
  <raw>/bvcc/main/DATA/sets/{TRAINSET,DEVSET,TESTSET}
  <raw>/bvcc/main/DATA/wav/<anon>.wav

Output (under the data root)::

  bvcc/clips.csv   clip_id, path (relative), sr, dur_s
  bvcc/wav16k/     16 kHz mono copies
  bvcc/mos.csv     clip-level mean MOS + metadata
  bvcc/pairs.csv   same-text cross-system pairs with within-rater votes

Source: VoiceMOS 2022 challenge (BVCC).  See the Zenodo record linked from the
challenge page for the download and terms.
"""

import argparse
import sys

import pandas as pd

from . import common, paths

HINT = (
    "BVCC is user-supplied. Download the VoiceMOS 2022 main track and place "
    "main/DATA plus main/secret_utt_mappings.txt under the raw directory "
    "(see https://zenodo.org/records/6572573)."
)


def _utt_map(path):
    mapping = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            anon, original = parts
            tokens = original[:-4].split("-")
            mapping[anon] = tokens[0] + "|" + tokens[-1]
    return mapping


def stage(raw_root=None, data_root=None) -> dict:
    raw = paths.raw_dir("bvcc", raw_root)
    main = raw / "main"
    common.require_file(main / "secret_utt_mappings.txt", HINT)
    wav_dir = common.require_dir(main / "DATA" / "wav", HINT)
    utt_map = _utt_map(main / "secret_utt_mappings.txt")

    rows, skipped = [], 0
    for setname in ("TRAINSET", "DEVSET", "TESTSET"):
        listing = main / "DATA" / "sets" / setname
        if not listing.exists():
            common.warn(f"missing {listing}; skipping")
            continue
        with open(listing, encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split(",")
                if len(parts) < 5:
                    skipped += 1
                    continue
                try:
                    score = int(parts[2])
                except ValueError:
                    skipped += 1
                    continue
                rater = parts[4].split("_")
                rater_id = rater[2] if len(rater) > 2 else parts[4]
                utt = utt_map.get(parts[1])
                if utt is None:
                    continue
                rows.append((parts[0], parts[1], score, utt, rater_id, setname))
    if skipped:
        common.warn(f"skipped {skipped} malformed rating line(s)")
    if not rows:
        common.fail(f"no ratings parsed under {main}; check the BVCC layout")
    r = pd.DataFrame(rows, columns=["system", "wav", "score", "utt", "rater", "set"])
    have = {p.name for p in wav_dir.glob("*.wav")}
    r = r[r.wav.isin(have)]
    if r.empty:
        common.fail(f"no rated wav files found in {wav_dir}")
    print(
        f"ratings={len(r)} clips={r.wav.nunique()} systems={r.system.nunique()} texts={r.utt.nunique()}",
        flush=True,
    )

    out = paths.corpus_dir("bvcc", data_root)
    out.mkdir(parents=True, exist_ok=True)
    clips = []
    for wav in sorted(r.wav.unique()):
        clip_id = wav[:-4]
        src = wav_dir / wav
        dst = out / "wav16k" / f"{clip_id}.wav"
        if not dst.exists():
            dur = common.write_wav16k(src, dst)
        else:
            dur = common.wav_duration(dst)
        clips.append((clip_id, f"wav16k/{clip_id}.wav", 16000, dur))
    common.write_csv(pd.DataFrame(clips, columns=["clip_id", "path", "sr", "dur_s"]), out / "clips.csv")

    r["clip_id"] = r.wav.str[:-4]
    mos = (
        r.groupby("clip_id")
        .agg(
            mos=("score", "mean"),
            n_ratings=("score", "size"),
            system=("system", "first"),
            utt=("utt", "first"),
            set=("set", "first"),
        )
        .reset_index()
    )
    common.write_csv(mos, out / "mos.csv")
    # per-rater table for the human-ceiling computation
    common.write_csv(
        r[["clip_id", "rater", "score"]].rename(columns={"rater": "rater_id"}),
        out / "annotations" / "ratings.csv",
    )

    by_clip_rater = {(c, ra): s for c, ra, s in zip(r.clip_id, r.rater, r.score)}
    raters_of = r.groupby("clip_id").rater.apply(set).to_dict()
    pairs = []
    for utt, group in mos.groupby("utt"):
        items = group.sort_values("clip_id").to_dict("records")
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if a["system"] == b["system"]:
                    continue
                shared = raters_of[a["clip_id"]] & raters_of[b["clip_id"]]
                va = vb = ties = 0
                for rater in shared:
                    sa = by_clip_rater[(a["clip_id"], rater)]
                    sb = by_clip_rater[(b["clip_id"], rater)]
                    if sa > sb:
                        va += 1
                    elif sb > sa:
                        vb += 1
                    else:
                        ties += 1
                pairs.append(
                    (
                        f"bvcc_{len(pairs):06d}",
                        utt,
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
                        a["set"],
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
            "set",
        ],
    )
    if p.empty:
        common.fail("no same-text cross-system pairs could be formed")
    common.write_csv(p, out / "pairs.csv")
    print(f"staged {len(clips)} clips, {len(p)} pairs -> {out}")
    return {"corpus": "bvcc", "clips": len(clips), "pairs": len(p)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", default=None, help="default: $RFEVAL_RAW_ROOT")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args(argv)
    stage(args.raw_root, args.data_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
