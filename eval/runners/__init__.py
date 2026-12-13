"""Predictor runners, one module per backend.

Each module exposes ``main(argv=None)`` and writes a resumable score CSV under
``<SCORES_ROOT>/<corpus>/``. Heavy model packages are imported inside the
runner, so importing this package never requires them.
"""

RUNNERS = (
    "utmos22",
    "utmosv2",
    "distillmos",
    "wvmos",
    "squim",
    "dnsmos",
    "dnsmospro",
    "sigmos",
    "scoreq",
    "audiobox",
    "plcmos",
    "dsp",
    "prosody",
    "wer",
    "nisqa",
)

__all__ = ["RUNNERS"]
