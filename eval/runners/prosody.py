"""Reference-free prosody and voice-quality features (Praat via parselmouth).

Computes F0 dynamism, terminal contour slope, pause profile and voice quality
(jitter/shimmer/HNR/CPPS) per clip, with NaN where a measure is undefined.
Sharded: ``--shard I --nshards N``.
"""

from __future__ import annotations

import logging

import numpy as np

from .. import runner_common as rc

_NAN = float("nan")
FIELDS = [
    "f0_mean_hz",
    "f0_std_semitones",
    "f0_range_semitones",
    "f0_terminal_slope_st_per_s",
    "voiced_fraction",
    "pause_count",
    "pause_time_fraction",
    "leading_silence_s",
    "trailing_silence_s",
    "jitter_local_pct",
    "shimmer_local_pct",
    "hnr_db",
    "cpps_db",
]

_F0_FLOOR_HZ = 75.0
_F0_CEILING_HZ = 600.0
_TERMINAL_WINDOW_S = 0.3
_PAUSE_MIN_S = 0.3
_SILENCE_DB_BELOW_PEAK = 25.0


def _f0_metrics(out, pitch):
    f0 = pitch.selected_array["frequency"]
    times = pitch.xs()
    voiced = f0 > 0
    if f0.size:
        out["voiced_fraction"] = float(voiced.mean())
    if voiced.sum() < 5:
        return
    f0v = f0[voiced]
    semitones = 12.0 * np.log2(f0v / np.median(f0v))
    out["f0_mean_hz"] = float(f0v.mean())
    out["f0_std_semitones"] = float(semitones.std())
    out["f0_range_semitones"] = float(np.percentile(semitones, 95) - np.percentile(semitones, 5))
    voiced_times = times[voiced]
    tail = voiced_times >= voiced_times[-1] - _TERMINAL_WINDOW_S
    if tail.sum() >= 3:
        out["f0_terminal_slope_st_per_s"] = float(np.polyfit(voiced_times[tail], semitones[tail], 1)[0])


def _pause_metrics(out, snd):
    intensity = snd.to_intensity(minimum_pitch=_F0_FLOOR_HZ, time_step=0.01)
    values = intensity.values[0]
    times = intensity.xs()
    if values.size < 2:
        return
    speech = values > (values.max() - _SILENCE_DB_BELOW_PEAK)
    if not speech.any():
        return
    first, last = np.flatnonzero(speech)[[0, -1]]
    out["leading_silence_s"] = float(max(0.0, times[first]))
    out["trailing_silence_s"] = float(max(0.0, snd.duration - times[last]))
    step = float(times[1] - times[0])
    min_run = max(1, int(round(_PAUSE_MIN_S / step)))
    silent = ~speech[first : last + 1]
    edges = np.diff(silent.astype(np.int8))
    starts = np.flatnonzero(edges == 1) + 1
    ends = np.flatnonzero(edges == -1) + 1
    if silent[0]:
        starts = np.concatenate(([0], starts))
    if silent[-1]:
        ends = np.concatenate((ends, [silent.size]))
    runs = [e - s for s, e in zip(starts, ends, strict=True) if e - s >= min_run]
    out["pause_count"] = float(len(runs))
    out["pause_time_fraction"] = float(sum(runs) * step / snd.duration)


def _voice_quality_metrics(out, snd, call):
    try:
        points = call(snd, "To PointProcess (periodic, cc)", _F0_FLOOR_HZ, _F0_CEILING_HZ)
        out["jitter_local_pct"] = float(
            call(points, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3) * 100.0
        )
        out["shimmer_local_pct"] = float(
            call([snd, points], "Get shimmer (local)", 0.0, 0.0, 0.0001, 0.02, 1.3, 1.6) * 100.0
        )
    except Exception:
        pass
    try:
        harmonicity = call(snd, "To Harmonicity (cc)", 0.01, _F0_FLOOR_HZ, 0.1, 1.0)
        out["hnr_db"] = float(call(harmonicity, "Get mean", 0.0, 0.0))
    except Exception:
        pass
    try:
        cepstrogram = call(snd, "To PowerCepstrogram", 60.0, 0.002, 5000.0, 50.0)
        out["cpps_db"] = float(
            call(
                cepstrogram,
                "Get CPPS",
                False,
                0.02,
                0.0005,
                60.0,
                330.0,
                0.05,
                "Parabolic",
                0.001,
                0.05,
                "Straight",
                "Robust",
            )
        )
    except Exception:
        pass


def compute_prosody(samples: np.ndarray, sample_rate: int) -> dict:
    logging.getLogger().setLevel(logging.ERROR)
    import parselmouth
    from parselmouth.praat import call

    out = dict.fromkeys(FIELDS, _NAN)
    if sample_rate <= 0 or samples.size < int(sample_rate * 0.1):
        return out
    snd = parselmouth.Sound(samples.astype(np.float64), sampling_frequency=float(sample_rate))
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=_F0_FLOOR_HZ, pitch_ceiling=_F0_CEILING_HZ)
    _f0_metrics(out, pitch)
    _pause_metrics(out, snd)
    _voice_quality_metrics(out, snd, call)
    return out


def main(argv=None) -> None:
    parser = rc.base_parser(__doc__, shards=True)
    args = parser.parse_args(argv)
    shard, nshards = rc.validate_shard(args.shard, args.nshards)

    clips = rc.clip_list(args.corpus, sixteen_k=True)
    with (
        rc.ScoreWriter(f"shards/prosody_s{shard}", FIELDS, corpus=args.corpus) as writer,
        rc.FailureLog(f"prosody_s{shard}", corpus=args.corpus) as failures,
    ):
        todo = rc.todo_clips(clips, writer, shard, nshards)
        for index, row in enumerate(todo.itertuples(index=False)):
            try:
                wav, sr = rc.load_wav(row.path, expected_sr=16000)
                features = compute_prosody(wav, sr)
                writer.write(row.clip_id, *[features[f] for f in FIELDS])
            except Exception as exc:
                failures.write(row.clip_id, exc)
            if index % 200 == 0:
                print(f"prosody s{shard} {index}/{len(todo)}", flush=True)
    print(f"done prosody shard {shard} ({failures.count} failures)")


if __name__ == "__main__":
    main()
