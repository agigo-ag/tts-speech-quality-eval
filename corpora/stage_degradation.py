"""Stage the degradation positive control.

Take N clean TTS-HP clips (default 500), create four degraded versions each
(white noise at 30 dB SNR, click insertion, 3% speed-up, 3.5 kHz low-pass) and
stage original-vs-degraded same-clip pairs.  A valid quality metric must prefer
the original.  Output: ``<data root>/degradation_control/{clips.csv,wav16k/,pairs.csv}``.
"""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from . import common, paths

SR = 16000
KINDS = ("noise", "clicks", "speed", "lowpass")


def _degrade(x: np.ndarray, kind: str, rng) -> np.ndarray:
    if kind == "noise":
        p_sig = float(np.mean(x**2))
        noise = rng.standard_normal(len(x)).astype(np.float32)
        noise *= np.sqrt(p_sig / (10 ** (30 / 10.0)) / np.mean(noise**2))
        return (x + noise).astype(np.float32)
    if kind == "clicks":
        y = x.copy()
        for _ in range(3):
            i = int(rng.integers(SR // 2, max(SR // 2 + 1, len(y) - SR // 2)))
            y[i : i + 8] = np.clip(y[i : i + 8] + float(rng.choice([-0.6, 0.6])), -1.0, 1.0)
        return y
    if kind == "speed":
        # 3% speed-up: resample to a shorter length, then treat it as 16 kHz.
        idx = np.arange(0, len(x), 1.03)
        return np.interp(idx, np.arange(len(x)), x).astype(np.float32)
    if kind == "lowpass":
        sos = butter(8, 3500.0 / (SR / 2.0), btype="low", output="sos")
        return sosfilt(sos, x).astype(np.float32)
    raise ValueError(f"unknown degradation {kind!r}")


def stage(data_root=None, source_corpus: str = "ttshp", n_clips: int = 500, seed: int = 7) -> dict:
    src_dir = paths.corpus_dir(source_corpus, data_root)
    listing = src_dir / "clips16k.csv"
    if not listing.exists():
        listing = src_dir / "clips.csv"
    common.require_file(listing, "stage TTS-HP and resample it to 16 kHz first")
    clips = pd.read_csv(listing, dtype={"pair_id": str, "clip_id": str})
    n = min(int(n_clips), len(clips))
    if n < n_clips:
        common.warn(f"only {len(clips)} clips available; staging {n}")
    sel = clips.sample(n, random_state=seed)
    rng = np.random.default_rng(seed)
    out = paths.corpus_dir("degradation_control", data_root)
    out.mkdir(parents=True, exist_ok=True)

    clip_rows, pair_rows = [], []
    for _, row in sel.iterrows():
        base_id = row["clip_id"]
        x, sr = common.read_audio(src_dir / row["path"])
        if sr != SR:
            x = common.resample_audio(x, sr, SR)
        orig_id = f"{base_id}_orig"
        dur = common.write_wav(out / "wav16k" / f"{orig_id}.wav", x, SR)
        clip_rows.append((orig_id, f"wav16k/{orig_id}.wav", SR, dur))
        for kind in KINDS:
            y = _degrade(x, kind, rng)
            deg_id = f"{base_id}_{kind}"
            dur = common.write_wav(out / "wav16k" / f"{deg_id}.wav", y, SR)
            clip_rows.append((deg_id, f"wav16k/{deg_id}.wav", SR, dur))
            pair_rows.append((base_id, orig_id, deg_id, kind))
    if not pair_rows:
        common.fail("no control pairs were staged")
    common.write_csv(pd.DataFrame(clip_rows, columns=["clip_id", "path", "sr", "dur_s"]), out / "clips.csv")
    common.write_csv(
        pd.DataFrame(pair_rows, columns=["base", "clip_orig", "clip_deg", "kind"]), out / "pairs.csv"
    )
    print(f"staged {len(clip_rows)} clips, {len(pair_rows)} pairs -> {out}")
    return {"corpus": "degradation_control", "clips": len(clip_rows), "pairs": len(pair_rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--source-corpus", default="ttshp")
    ap.add_argument("--n-clips", type=int, default=500)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    stage(args.data_root, args.source_corpus, args.n_clips, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
