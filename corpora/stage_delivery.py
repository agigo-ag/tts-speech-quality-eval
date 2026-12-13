"""Stage the delivery / artifact dose-response control corpus.

From N clean TTS-HP clips (default 500, matching the paper), create variants at
increasing strength for two families:

  artifact  noise 25/15 dB SNR, low-pass 5/3 kHz
  delivery  time-stretch +6/+12/+25% (pitch preserving), pitch +3/+6 st,
            pauses 3x/6x (0.2 s inserted gaps)

and stage original-vs-variant same-clip pairs.  A fidelity metric should
increasingly prefer the original as an artifact dose grows; the question is
whether it also reacts to growing delivery doses.

Output: ``<data root>/delivery_control/{clips.csv,wav16k/,pairs.csv}``.
Requires librosa (time-stretch and pitch-shift).
"""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt

from . import common, paths

SR = 16000
VARIANTS = [
    ("artifact", "noise", "25dB", 25.0),
    ("artifact", "noise", "15dB", 15.0),
    ("artifact", "lowpass", "5kHz", 5000.0),
    ("artifact", "lowpass", "3kHz", 3000.0),
    ("delivery", "speed", "6pct", 1.06),
    ("delivery", "speed", "12pct", 1.12),
    ("delivery", "speed", "25pct", 1.25),
    ("delivery", "pitch", "3st", 3.0),
    ("delivery", "pitch", "6st", 6.0),
    ("delivery", "pause", "3x", 3),
    ("delivery", "pause", "6x", 6),
]


def _make(x: np.ndarray, kind: str, mag: float, rng) -> np.ndarray:
    if kind == "noise":
        p_sig = float(np.mean(x**2))
        noise = rng.standard_normal(len(x)).astype(np.float32)
        noise *= np.sqrt(p_sig / (10 ** (mag / 10.0)) / np.mean(noise**2))
        return (x + noise).astype(np.float32)
    if kind == "lowpass":
        sos = butter(8, float(mag) / (SR / 2.0), btype="low", output="sos")
        return sosfilt(sos, x).astype(np.float32)
    if kind in ("speed", "pitch"):
        try:
            import librosa
        except ImportError:
            common.fail("librosa is required for time-stretch and pitch-shift: pip install librosa")
        if kind == "speed":
            return librosa.effects.time_stretch(x, rate=float(mag)).astype(np.float32)
        return librosa.effects.pitch_shift(x, sr=SR, n_steps=float(mag)).astype(np.float32)
    if kind == "pause":
        gap = np.zeros(int(0.2 * SR), dtype=np.float32)
        y = x.copy()
        for _ in range(int(mag)):
            lo, hi = SR // 4, max(SR // 4 + 1, len(y) - SR // 4)
            i = int(rng.integers(lo, hi))
            y = np.concatenate([y[:i], gap, y[i:]])
        return y
    raise ValueError(f"unknown variant {kind!r}")


def stage(data_root=None, source_corpus: str = "ttshp", n_clips: int = 500, seed: int = 11) -> dict:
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
    out = paths.corpus_dir("delivery_control", data_root)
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
        for family, kind, dose, mag in VARIANTS:
            try:
                y = _make(x, kind, mag, rng)
            except Exception as exc:
                common.warn(f"{base_id} {kind} {dose}: {str(exc)[:80]}")
                continue
            variant_id = f"{base_id}_{kind}_{dose}"
            dur = common.write_wav(out / "wav16k" / f"{variant_id}.wav", y, SR)
            clip_rows.append((variant_id, f"wav16k/{variant_id}.wav", SR, dur))
            pair_rows.append((base_id, orig_id, variant_id, family, kind, dose))
    if not pair_rows:
        common.fail("no control pairs were staged")
    common.write_csv(pd.DataFrame(clip_rows, columns=["clip_id", "path", "sr", "dur_s"]), out / "clips.csv")
    common.write_csv(
        pd.DataFrame(pair_rows, columns=["base", "clip_orig", "clip_var", "family", "kind", "dose"]),
        out / "pairs.csv",
    )
    print(f"staged {len(clip_rows)} clips, {len(pair_rows)} pairs -> {out}")
    return {"corpus": "delivery_control", "clips": len(clip_rows), "pairs": len(pair_rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--source-corpus", default="ttshp")
    ap.add_argument("--n-clips", type=int, default=500)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args(argv)
    stage(args.data_root, args.source_corpus, args.n_clips, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
