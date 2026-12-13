"""Verify staged corpora and write the release manifest.

For every staged corpus this checks the required files, counts clips and pairs,
samples audio headers for 16 kHz mono, counts confident pairs under the
registry rule, and hashes ``pairs.csv`` / ``clips.csv`` / ``scores_all.csv``.
The result is ``<results root>/manifest.json``, the input to Table I.

Usage:
  python -m corpora.verify [--data-root DIR] [--strict] [--audio-sample 50]
"""

import argparse
import json
import sys
from datetime import datetime, timezone

import pandas as pd

from . import common, paths, registry

SCHEMA_VERSION = 1
REQUIRED_FILES = ("pairs.csv", "clips.csv")
HASHED_FILES = ("pairs.csv", "clips.csv", "scores_all.csv")


def _confidence_count(name: str, pairs: pd.DataFrame) -> int:
    rule = registry.get_any(name).confidence_rule
    if rule == "majority_ge_11":
        return int((pairs[["votes_a", "votes_b"]].max(axis=1) >= 11).sum())
    if rule == "mos_delta_ge_1":
        return int((pairs.mos_a - pairs.mos_b).abs().ge(1.0).sum())
    if rule == "unanimous":
        return int(((pairs.votes_a == 0) | (pairs.votes_b == 0)).sum())
    if rule == "all":
        return int(len(pairs))
    raise ValueError(f"{name}: unknown confidence rule {rule!r}")


def _audio_check(listing: pd.DataFrame, corpus_path, sample: int) -> dict:
    import soundfile as sf

    rows = listing.sample(min(sample, len(listing)), random_state=0)
    bad_rate, bad_channels, missing = [], [], []
    for _, row in rows.iterrows():
        path = corpus_path / row["path"]
        if not path.exists():
            missing.append(row["clip_id"])
            continue
        info = sf.info(str(path))
        if info.samplerate != 16000:
            bad_rate.append((row["clip_id"], info.samplerate))
        if info.channels != 1:
            bad_channels.append((row["clip_id"], info.channels))
    return {
        "sampled": len(rows),
        "missing": missing[:10],
        "non_16k": bad_rate[:10],
        "non_mono": bad_channels[:10],
    }


def _entry(name: str, data_root, audio_sample: int) -> dict:
    spec = registry.get_any(name)
    cdir = paths.corpus_dir(name, data_root)
    entry = {
        "corpus": name,
        "display": spec.display,
        "target": spec.target,
        "regime": spec.regime,
        "source": spec.source,
        "revision": spec.revision,
        "license": spec.license,
        "gate": spec.gate,
        "expected_clips": spec.expected_clips,
        "expected_pairs": spec.expected_pairs,
        "status": "missing",
    }
    if not cdir.is_dir():
        return entry
    files = {f: cdir / f for f in HASHED_FILES}
    missing = [f for f in REQUIRED_FILES if not files[f].exists()]
    if missing:
        entry["status"] = "incomplete"
        entry["missing_files"] = missing
        return entry

    pairs = pd.read_csv(files["pairs.csv"], dtype={"pair_id": str})
    listing = cdir / "clips16k.csv"
    if not listing.exists():
        listing = files["clips.csv"]
    clips = pd.read_csv(listing, dtype={"clip_id": str})
    entry.update(
        {
            "status": "ok",
            "n_clips": int(len(clips)),
            "n_pairs": int(len(pairs)),
            "n_confident_pairs": _confidence_count(name, pairs),
            "audio": _audio_check(clips, cdir, audio_sample),
            "files": {},
        }
    )
    for label, path in files.items():
        if path.exists():
            entry["files"][label] = {
                "sha256": common.sha256_file(path),
                "bytes": path.stat().st_size,
            }
    return entry


def verify(data_root=None, results_root=None, audio_sample: int = 50, strict: bool = False) -> dict:
    names = list(registry.CANONICAL_NAMES) + list(registry.CONTROL_CORPORA)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_root": paths.display_path(paths.DATA_ROOT if data_root is None else data_root),
        "corpora": [_entry(name, data_root, audio_sample) for name in names],
    }
    from pathlib import Path

    root = Path(results_root) if results_root is not None else paths.RESULTS_ROOT
    out = paths.ensure_parent(root / "manifest.json")
    out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"{'corpus':18s} {'status':10s} {'clips':>7s} {'pairs':>7s} {'confident':>9s}")
    problems = []
    for e in manifest["corpora"]:
        if e["status"] == "missing":
            print(f"{e['corpus']:18s} {'missing':10s}")
            if e["corpus"] in registry.CANONICAL_NAMES:
                problems.append(f"{e['corpus']}: not staged")
            continue
        if e["status"] == "incomplete":
            problems.append(f"{e['corpus']}: missing files {e['missing_files']}")
        print(
            f"{e['corpus']:18s} {e['status']:10s} "
            f"{e.get('n_clips', 0):7d} {e.get('n_pairs', 0):7d} "
            f"{e.get('n_confident_pairs', 0):9d}"
        )
        audio = e.get("audio", {})
        if audio.get("missing"):
            problems.append(f"{e['corpus']}: missing audio {audio['missing'][:3]}")
        if audio.get("non_16k"):
            problems.append(f"{e['corpus']}: non-16k audio {audio['non_16k'][:3]}")
        if audio.get("non_mono"):
            problems.append(f"{e['corpus']}: non-mono audio {audio['non_mono'][:3]}")
        for key in ("expected_clips", "expected_pairs"):
            expected = e.get(key)
            actual_key = key.replace("expected_", "n_")
            if expected and e.get(actual_key) and abs(e[actual_key] - expected) > max(0.05 * expected, 1):
                problems.append(f"{e['corpus']}: {actual_key}={e[actual_key]} vs expected {expected}")
    print(f"\nwrote {out}")
    for p in problems:
        print(f"  ! {p}", file=sys.stderr)
    if strict and problems:
        common.fail(f"{len(problems)} verification problem(s) under --strict")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--results-root", default=None)
    ap.add_argument("--audio-sample", type=int, default=50)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)
    verify(args.data_root, args.results_root, args.audio_sample, args.strict)
    return 0


if __name__ == "__main__":
    sys.exit(main())
