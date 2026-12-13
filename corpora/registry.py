"""Canonical corpus registry for the speech quality benchmark.

This module is the single source of truth for the corpus set. The YAML files
in ``configs/`` are a readable copy that no script reads.

The canonical six corpora are the ones the paper evaluates (Table I):
BVCC, SOMOS, SingMOS-Pro, SpeechJudge, TTS-Arena and TTS-HP.  TTSDS2 is not
part of the paper's benchmark and is deliberately not registered.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class CorpusSpec:
    """Static description of one staged corpus.

    Attributes
    ----------
    name:            directory name under the data root
    display:         human-readable label used in tables and figures
    target:          "mos" for a clip-level MOS target, "preference" for votes
    regime:          descriptive tag only (ordering / discussion)
    source:          Hugging Face dataset id, or "manual" for user-supplied data
    revision:        pinned dataset revision (commit sha); None for manual data
    license:         license statement for the source data
    gate:            "none", "auto" (accept terms on the Hub) or "manual"
    confidence_rule: which pairs count as confident (see eval/analysis/contract.py)
    eval_population: canonical pair population for predictor accuracy
    ceiling_population: pair population used to measure the human ceiling
    group_kind:      grouping unit for group-disjoint folds
    expected_clips:  expected clip count, when the source documents one
    expected_pairs:  expected pair count, when the source documents one
    """

    name: str
    display: str
    target: str
    regime: str
    source: str
    revision: Optional[str]
    license: str
    gate: str
    confidence_rule: str
    eval_population: str
    group_kind: str
    ceiling_population: str = "confident"
    expected_clips: Optional[int] = None
    expected_pairs: Optional[int] = None


CANONICAL_CORPORA: Tuple[CorpusSpec, ...] = (
    CorpusSpec(
        name="bvcc",
        display="BVCC",
        target="mos",
        regime="artifact-rich",
        source="manual: VoiceMOS 2022 challenge main track (BVCC)",
        revision=None,
        license="VoiceMOS 2022 challenge terms; audio is not redistributed",
        gate="manual",
        confidence_rule="mos_delta_ge_1",
        eval_population="decisive",
        group_kind="system",
        expected_clips=3400,
        expected_pairs=27800,
    ),
    CorpusSpec(
        name="somos",
        display="SOMOS",
        target="mos",
        regime="artifact-rich",
        source="manual: SOMOS corpus",
        revision=None,
        license="CC BY-NC-SA 4.0 (non-commercial); audio is not redistributed",
        gate="manual",
        confidence_rule="mos_delta_ge_1",
        eval_population="decisive",
        group_kind="system",
        expected_clips=20000,
        expected_pairs=89000,
    ),
    CorpusSpec(
        name="singmos",
        display="SingMOS",
        target="mos",
        regime="cross-domain (singing)",
        source="TangRain/SingMOS-Pro",
        revision="9e83332dc481752ce17146ced86aa68da0bd84aa",
        license="CC BY 4.0",
        gate="none",
        confidence_rule="mos_delta_ge_1",
        eval_population="decisive",
        group_kind="system",
        expected_clips=7981,
        expected_pairs=37700,
    ),
    CorpusSpec(
        name="speechjudge",
        display="SpeechJudge",
        target="preference",
        regime="frontier zero-shot multilingual",
        source="RMSnow/SpeechJudge-Data",
        revision="9adfa017dd88b450e437eba7c7a51538e3123a3f",
        license="CC BY-NC 4.0 (non-commercial); audio is not redistributed",
        gate="auto",
        confidence_rule="unanimous",
        eval_population="decisive",
        group_kind="clip",
        expected_clips=15300,
        expected_pairs=7600,
    ),
    CorpusSpec(
        name="ttsarena",
        display="TTS-Arena",
        target="preference",
        regime="frontier zero-shot multilingual",
        source="typhoon-ai/tts_arena_resynthesized",
        revision="7d335be4144d2afec77f948f1fbb0357b0b84ce5",
        license="No license stated by the dataset card; audio is not redistributed",
        gate="none",
        confidence_rule="all",
        eval_population="decisive",
        group_kind="clip",
        expected_clips=10500,
        expected_pairs=5226,
    ),
    CorpusSpec(
        name="ttshp",
        display="TTS-HP",
        target="preference",
        regime="commercial TTS (defect-free)",
        source="datapointai/tts-human-preferences-large",
        revision="a26a3e138a286ea0486933eb2e1d5cbbd482da1a",
        license="CC BY 4.0",
        gate="auto",
        confidence_rule="majority_ge_11",
        eval_population="decisive",
        group_kind="voice",
        expected_clips=5400,
        expected_pairs=2700,
    ),
)

CANONICAL_NAMES: Tuple[str, ...] = tuple(spec.name for spec in CANONICAL_CORPORA)
CORPORA_BY_NAME = {spec.name: spec for spec in CANONICAL_CORPORA}

# Positive-control corpora staged from TTS-HP clips.  They are inputs to the
# delivery/degradation analyses, not benchmark corpora.
CONTROL_SPECS = {
    "delivery_control": CorpusSpec(
        name="delivery_control",
        display="Delivery control",
        target="preference",
        regime="control",
        source="derived from TTS-HP clips",
        revision=None,
        license="derived from TTS-HP (CC BY 4.0)",
        gate="none",
        confidence_rule="all",
        eval_population="decisive",
        group_kind="clip",
    ),
    "degradation_control": CorpusSpec(
        name="degradation_control",
        display="Degradation control",
        target="preference",
        regime="control",
        source="derived from TTS-HP clips",
        revision=None,
        license="derived from TTS-HP (CC BY 4.0)",
        gate="none",
        confidence_rule="all",
        eval_population="decisive",
        group_kind="clip",
    ),
}
CONTROL_CORPORA: Tuple[str, ...] = tuple(CONTROL_SPECS)


def get(name: str) -> CorpusSpec:
    """Return the spec for a canonical corpus or fail with an actionable error."""
    try:
        return CORPORA_BY_NAME[name]
    except KeyError:
        raise KeyError(
            f"unknown corpus {name!r}; canonical corpora are {', '.join(CANONICAL_NAMES)}"
        ) from None


def get_any(name: str) -> CorpusSpec:
    """Return a canonical or control corpus spec."""
    if name in CORPORA_BY_NAME:
        return CORPORA_BY_NAME[name]
    if name in CONTROL_SPECS:
        return CONTROL_SPECS[name]
    raise KeyError(
        f"unknown corpus {name!r}; canonical corpora are "
        f"{', '.join(CANONICAL_NAMES)}; controls are "
        f"{', '.join(CONTROL_CORPORA)}"
    )
