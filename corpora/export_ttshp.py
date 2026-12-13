"""Stage TTS-HP (datapointai/tts-human-preferences-large) as wav files + CSVs.

Each dataset row holds two renderings of the same prompt and 15 forced-choice
votes.  The script writes ``wav/<clip_id>.wav`` at the native sample rate and
three metadata tables under the corpus directory:

  pairs.csv        one row per pair: human votes, graded shares, clip ids,
                   model/voice settings for both sides
  clips.csv        one row per clip: clip_id, pair_id, side, relative path,
                   native sample rate, duration
  texts_ttshp.csv  one row per clip: clip_id, text (the pair prompt)

All paths in the CSVs are relative to the corpus directory.  Dataset revision
and license are pinned in ``corpora/registry.py``.
"""

import argparse
import sys

import numpy as np
import pandas as pd

from . import common, paths, registry

META_FIELDS = [
    "voice_name",
    "voice_id",
    "model_id",
    "stability",
    "similarity_boost",
    "style",
    "speed",
    "speaker_boost",
]
EXPECTED_VOTES = 15


def _load_dataset(revision: str, token: str = None):
    try:
        from datasets import Audio, load_dataset
    except ImportError:
        common.fail("the `datasets` package is required: pip install datasets")
    spec = registry.get("ttshp")
    try:
        ds = load_dataset(spec.source, split="train", revision=revision, token=token)
    except Exception as exc:  # gated repos raise several exception types
        text = str(exc)
        if "gated" in text.lower() or "401" in text or "authenticated" in text.lower():
            common.fail(
                f"{spec.source} is gated ({spec.gate}). Accept the terms at "
                f"https://huggingface.co/datasets/{spec.source} and run "
                "`hf auth login` (or export HF_TOKEN), then retry."
            )
        raise
    for side in ("a", "b"):
        column = f"audio_{side}"
        if column in ds.column_names:
            ds = ds.cast_column(column, Audio(decode=False))
    return ds


def _validate_row(i: int, raw: dict, row: dict, errors: list) -> None:
    votes_a, votes_b = int(row["votes_a"]), int(row["votes_b"])
    n_ann = int(row["num_annotations"])
    details = raw["detailed_results"]
    if n_ann != EXPECTED_VOTES:
        errors.append(f"row {i}: num_annotations={n_ann}, expected {EXPECTED_VOTES}")
    if len(details) != n_ann:
        errors.append(f"row {i}: {len(details)} detailed results for {n_ann} votes")
    if votes_a + votes_b != n_ann:
        errors.append(f"row {i}: votes_a+votes_b={votes_a + votes_b} != {n_ann}")
    bad = {d["winner"] for d in details} - {"audio_a", "audio_b"}
    if bad:
        errors.append(f"row {i}: unexpected winner values {sorted(bad)}")
    share = float(row["share_a"]) + float(row["share_b"])
    if abs(share - 1.0) > 1e-3:
        errors.append(f"row {i}: share_a+share_b={share:.4f}, expected 1")


def stage(data_root, revision: str, limit: int = None, force: bool = False, token: str = None) -> dict:
    spec = registry.get("ttshp")
    out = paths.corpus_dir("ttshp", data_root)
    wav_dir = out / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    ds = _load_dataset(revision, token)
    n_rows = len(ds) if limit is None else min(int(limit), len(ds))
    print(f"staging {n_rows} TTS-HP pairs from {spec.source}@{revision}", flush=True)

    pair_rows, clip_rows, text_rows, errors = [], [], [], []
    for i in range(n_rows):
        r = ds[i]
        votes_a = sum(1 for d in r["detailed_results"] if d["winner"] == "audio_a")
        votes_b = sum(1 for d in r["detailed_results"] if d["winner"] == "audio_b")
        times = sorted(d["time_taken_ms"] for d in r["detailed_results"])
        row = {
            "pair_id": f"{i:04d}",
            "prompt": r["prompt"],
            "strategy": r["strategy"],
            "strategy_detail": r["strategy_detail"],
            "share_a": float(r["weighted_results_audio_a"]),
            "share_b": float(r["weighted_results_audio_b"]),
            "num_annotations": int(r["num_annotations"]),
            "votes_a": votes_a,
            "votes_b": votes_b,
            "median_time_ms": times[len(times) // 2] if times else np.nan,
        }
        _validate_row(i, r, row, errors)
        for f in META_FIELDS:
            row[f"a_{f}"] = r[f"audio_a_{f}"]
            row[f"b_{f}"] = r[f"audio_b_{f}"]
        row["clip_a"] = f"{row['pair_id']}_a"
        row["clip_b"] = f"{row['pair_id']}_b"
        pair_rows.append(row)

        for side in ("a", "b"):
            wav, sr = common.decode_audio(r[f"audio_{side}"])
            clip_id = f"{row['pair_id']}_{side}"
            rel = f"wav/{clip_id}.wav"
            dst = out / rel
            if force or not dst.exists():
                common.write_wav(dst, wav, sr)
            clip_rows.append(
                {
                    "clip_id": clip_id,
                    "pair_id": row["pair_id"],
                    "side": side,
                    "path": rel,
                    "sr": sr,
                    "dur_s": round(len(wav) / float(sr), 3),
                }
            )
            text_rows.append({"clip_id": clip_id, "text": r["prompt"]})
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{n_rows} pairs", flush=True)

    if errors:
        print("\n".join(f"  {e}" for e in errors[:20]), file=sys.stderr)
        common.fail(f"{len(errors)} schema violation(s); nothing written")

    common.write_csv(pd.DataFrame(pair_rows), out / "pairs.csv")
    common.write_csv(pd.DataFrame(clip_rows), out / "clips.csv")
    common.write_csv(pd.DataFrame(text_rows), out / "texts_ttshp.csv")
    print(f"wrote {len(pair_rows)} pairs, {len(clip_rows)} clips -> {out}")
    return {"corpus": "ttshp", "pairs": len(pair_rows), "clips": len(clip_rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None, help="default: $RFEVAL_DATA_ROOT")
    ap.add_argument("--revision", default=registry.get("ttshp").revision)
    ap.add_argument("--limit", type=int, default=None, help="stage only the first N pairs")
    ap.add_argument("--force", action="store_true", help="rewrite existing wav files")
    ap.add_argument(
        "--token",
        default=None,
        help="HF token (default: cached login); prefer `hf auth login` or HF_TOKEN",
    )
    args = ap.parse_args(argv)
    stage(args.data_root, args.revision, args.limit, args.force, args.token)
    return 0


if __name__ == "__main__":
    sys.exit(main())
