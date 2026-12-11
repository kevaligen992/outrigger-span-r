"""Terrain reconnaissance intake and hydraulic jack-slot masking subsystem."""

from .contracts import (
    IntakeBatch,
    JackPadReading,
    MaskedOutriggerSample,
    OutriggerCandidate,
    SurveyWindow,
)
from .service import (
    TerrainIntakeService,
    candidate_from_dict,
    canonical_sample_key,
    slice_micro_batches,
)

__all__ = [
    "IntakeBatch",
    "JackPadReading",
    "MaskedOutriggerSample",
    "OutriggerCandidate",
    "SurveyWindow",
    "TerrainIntakeService",
    "candidate_from_dict",
    "canonical_sample_key",
    "slice_micro_batches",
]
