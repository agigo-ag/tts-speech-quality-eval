"""Classical signal-processing descriptors for the DSP predictor.

Spectral shape, temporal-modulation (syllabic-rate) energy, rhythm and dynamics
features the neural quality metrics were never trained to preserve. The
predictor runner in :mod:`eval.runners.dsp` imports this module.
"""

from __future__ import annotations

import numpy as np

FIELDS = [
    "spec_centroid_hz",
    "spec_centroid_std",
    "spec_rolloff_hz",
    "spec_flatness",
    "spec_bandwidth_hz",
    "spec_tilt_db_per_khz",
    "spec_flux",
    "hf_energy_ratio",
    "zcr",
    "mod_energy_3_8hz",
    "mod_peak_hz",
    "rms_db",
    "rms_dynamic_db",
    "crest_factor_db",
    "speech_rate_hz",
    "ltas_tilt",
    "mfcc_c1",
    "mfcc_c2",
]


def dsp_features(x: np.ndarray, sr: int = 16000) -> dict:
    import librosa
    from scipy.signal import find_peaks, periodogram

    out = {field: float("nan") for field in FIELDS}
    if len(x) < sr // 5:
        return out
    spectrum = np.abs(librosa.stft(x, n_fft=1024, hop_length=256))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
    power = spectrum**2 + 1e-10
    centroid = librosa.feature.spectral_centroid(S=spectrum, sr=sr)
    out["spec_centroid_hz"] = float(centroid.mean())
    out["spec_centroid_std"] = float(centroid.std())
    out["spec_rolloff_hz"] = float(librosa.feature.spectral_rolloff(S=spectrum, sr=sr).mean())
    out["spec_flatness"] = float(librosa.feature.spectral_flatness(S=spectrum).mean())
    out["spec_bandwidth_hz"] = float(librosa.feature.spectral_bandwidth(S=spectrum, sr=sr).mean())
    # spectral tilt: slope of mean log-power vs frequency (per kHz)
    mean_log_power = np.log10(power.mean(axis=1))
    slope = np.polyfit(freqs / 1000.0, 10 * mean_log_power, 1)[0]
    out["spec_tilt_db_per_khz"] = float(slope)
    out["ltas_tilt"] = float(slope)
    flux = np.sqrt(((np.diff(spectrum, axis=1)) ** 2).sum(axis=0))
    out["spec_flux"] = float(flux.mean())
    out["hf_energy_ratio"] = float(power[freqs >= 4000].sum() / power.sum())
    out["zcr"] = float(librosa.feature.zero_crossing_rate(x, hop_length=256).mean())
    # temporal modulation of the amplitude envelope
    envelope = librosa.feature.rms(y=x, hop_length=160, frame_length=400)[0]
    envelope_sr = sr / 160.0
    if len(envelope) > 16:
        frequencies, psd = periodogram(envelope - envelope.mean(), fs=envelope_sr)
        band = (frequencies >= 3) & (frequencies <= 8)
        out["mod_energy_3_8hz"] = float(psd[band].sum() / (psd.sum() + 1e-12))
        sub = (frequencies >= 1) & (frequencies <= 12)
        if sub.any():
            out["mod_peak_hz"] = float(frequencies[sub][np.argmax(psd[sub])])
        peaks, _ = find_peaks(envelope, distance=int(envelope_sr * 0.12), height=envelope.mean())
        out["speech_rate_hz"] = float(len(peaks) / (len(x) / sr))
    rms = librosa.feature.rms(y=x, hop_length=256)[0] + 1e-9
    rms_db = 20 * np.log10(rms)
    out["rms_db"] = float(rms_db.mean())
    out["rms_dynamic_db"] = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))
    peak = np.abs(x).max() + 1e-9
    out["crest_factor_db"] = float(20 * np.log10(peak / np.sqrt((x**2).mean() + 1e-12)))
    mfcc = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=3)
    out["mfcc_c1"] = float(mfcc[1].mean())
    out["mfcc_c2"] = float(mfcc[2].mean())
    return out
