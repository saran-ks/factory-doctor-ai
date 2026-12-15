"""Public data types."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .config import LABELS


@dataclass(frozen=True)
class MachineMetadata:
    """Operating context of one machine."""

    machine_type: str
    rpm: float
    load_pct: float
    power_kw: float
    bearing_model: str
    sensor_mount: str
    age_years: float
    temperature_c: float
    id: str | None = None


@dataclass(frozen=True)
class ValidationWarning:
    """The record was processed, but lies outside the conditions seen in training."""

    field: str
    message: str
    severity: str = "out_of_distribution"


@dataclass(frozen=True)
class StageTimings:
    """Wall-clock seconds per record for each stage.

    For batches, each value is the time spent on the record's chunk divided by
    the number of records in that chunk. Input validation is not included.
    """

    feature_extraction_seconds: float
    """Raw signal to all feature groups."""
    base_model_seconds: float
    """Assembling model inputs and running the five base learners."""
    stacking_seconds: float
    """Running the meta-model on the base learners' probabilities."""

    @property
    def model_inference_seconds(self) -> float:
        return self.base_model_seconds + self.stacking_seconds

    @property
    def total_seconds(self) -> float:
        return self.feature_extraction_seconds + self.model_inference_seconds


@dataclass(frozen=True)
class PredictionResult:
    id: str | None
    predicted_label: str
    probabilities: dict[str, float]
    model_version: str
    timings: StageTimings
    warnings: tuple[ValidationWarning, ...] = field(default_factory=tuple)

    @property
    def feature_extraction_seconds(self) -> float:
        return self.timings.feature_extraction_seconds

    @property
    def model_inference_seconds(self) -> float:
        """Base learners plus meta-model."""
        return self.timings.model_inference_seconds

    @property
    def inference_seconds(self) -> float:
        """Feature extraction plus all model inference."""
        return self.timings.total_seconds

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class DiagnosticResult(PredictionResult):
    """Prediction plus intermediate model outputs; see ``predict(..., diagnostic=True)``."""

    base_model_probabilities: dict[str, dict[str, float]] = field(default_factory=dict)
    """Final output of each of the five base learners."""
    rotational_pair_stages: dict[str, dict[str, float]] = field(default_factory=dict)
    """Base model, healthy/imbalance specialist, and blended probabilities."""


def probabilities_from_array(row) -> dict[str, float]:
    return {label: float(p) for label, p in zip(LABELS, row)}
