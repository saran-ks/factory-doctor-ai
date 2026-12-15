"""Public inference interface."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from ..config import DEFAULT_CHUNK_SIZE, LABELS
from ..exceptions import ValidationError
from ..features.condition import condition_features
from ..features.pipeline import BASE_MODEL_GROUPS, SPECIALIST_GROUPS, FeatureBundle
from ..features.rotational_pair import blend, specialist_features
from ..models.loader import LoadedArtifacts, load_artifacts
from ..schemas import (
    DiagnosticResult,
    MachineMetadata,
    PredictionResult,
    StageTimings,
    probabilities_from_array,
)
from .validate import validate_batch, validate_metadata, validate_signal


@dataclass(frozen=True)
class _ChunkOutput:
    probabilities: np.ndarray
    base_probabilities: dict[str, np.ndarray]
    pair_stages: dict[str, np.ndarray]
    timings: StageTimings


def _class_probabilities(model, x) -> np.ndarray:
    """Predicted probabilities in `LABELS` order, normalized per record."""
    order = [list(model.classes_).index(label) for label in LABELS]
    p = model.predict_proba(x)[:, order]
    return p / p.sum(1, keepdims=True)


def _require_finite(features: FeatureBundle, first_row: int) -> None:
    finite = np.ones(len(features.meta), dtype=bool)
    for frame in (features.shared_base, *features.groups.values()):
        finite &= np.isfinite(frame.to_numpy(dtype="float64")).all(1)
    if not finite.all():
        rows = [first_row + int(i) for i in np.flatnonzero(~finite)]
        message = ("Feature extraction produced non-finite values. The signal's amplitude is probably far outside "
                   "the expected range; signals must be acceleration in g.")
        raise ValidationError(f"{message} Rows: {rows[:5]}{'...' if len(rows) > 5 else ''}", dict.fromkeys(rows, message))


class FactoryDoctor:
    """Diagnoses machines from one-second vibration records.

    Create with `FactoryDoctor.load` and reuse: loading reads every model from
    disk. Prediction does not modify the instance, but concurrent use from
    several threads has not been tested.
    """

    def __init__(self, artifacts: LoadedArtifacts):
        self._artifacts = artifacts

    @classmethod
    def load(cls, model_directory: str | Path | None = None, verify_checksums: bool = True) -> FactoryDoctor:
        """Load a model bundle.

        Without ``model_directory``, the ``FACTORY_DOCTOR_MODEL_DIR`` variable
        is used, then the ``models/`` folder of a source checkout. Bundles
        contain pickled objects, so load them only from a trusted source.
        """
        return cls(load_artifacts(model_directory, verify_checksums=verify_checksums))

    @property
    def model_version(self) -> str:
        return self._artifacts.model_version

    def predict(self, vibration: np.ndarray, metadata: MachineMetadata | dict, diagnostic: bool = False,
                severity_convention: str = "test") -> PredictionResult:
        """Diagnose one machine.

        ``vibration`` holds 2048 acceleration samples in g, taken at 2048 Hz.
        With ``diagnostic=True`` the result also contains the base learners'
        outputs. ``severity_convention`` should keep its default; see
        `features.rotational_bearing.severity_features`.

        Raises `ValidationError` for unusable input. Unusual but usable
        operating conditions are listed in the result's ``warnings``.
        """
        clean, warnings = validate_metadata(metadata)
        signal = validate_signal(vibration)
        record_id = clean.pop("id")
        out = self._predict_chunk(np.asarray(signal, dtype="float32")[None, :], pd.DataFrame([clean]), severity_convention)
        common = dict(id=record_id, predicted_label=LABELS[int(out.probabilities[0].argmax())],
                      probabilities=probabilities_from_array(out.probabilities[0]), model_version=self.model_version,
                      timings=out.timings, warnings=tuple(warnings))
        if not diagnostic:
            return PredictionResult(**common)
        healthy, imbalance = out.pair_stages["specialist"][0]
        return DiagnosticResult(
            **common,
            base_model_probabilities={k: probabilities_from_array(p[0]) for k, p in out.base_probabilities.items()},
            rotational_pair_stages={
                "base": probabilities_from_array(out.pair_stages["base"][0]),
                "specialist": {"healthy": float(healthy), "imbalance": float(imbalance)},
                "blended": probabilities_from_array(out.base_probabilities["rotational_pair"][0]),
            })

    def predict_batch(self, signals: np.ndarray, metadata: pd.DataFrame | list, batch_size: int = DEFAULT_CHUNK_SIZE,
                      ids: list | None = None, severity_convention: str = "test") -> list[PredictionResult]:
        """Diagnose several machines, returning one result per record in input order.

        ``signals`` has shape (records, 2048). ``metadata`` is a DataFrame or a
        sequence of mappings or `MachineMetadata`, one per record. Record ids
        come from ``ids`` if given, otherwise from the metadata's ``id`` field.

        The whole batch is validated with the same rules as `predict` before
        any computation. If any record is invalid the batch is rejected, and
        the exception's ``row_errors`` lists every invalid row. Warnings are
        attached to the records they concern. Extreme amplitudes that overflow
        feature extraction are only detected later, and also reject the batch.

        Records are processed ``batch_size`` at a time to bound memory use.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValidationError(f"batch_size must be a positive integer, got {batch_size!r}.")
        signals, meta, ids, warnings = validate_batch(signals, metadata, ids)
        results = []
        for start in range(0, len(meta), batch_size):
            rows = slice(start, start + batch_size)
            out = self._predict_chunk(np.asarray(signals[rows], dtype="float32"), meta.iloc[rows], severity_convention,
                                      first_row=start)
            results.extend(
                PredictionResult(id=record_id, predicted_label=LABELS[int(p.argmax())],
                                 probabilities=probabilities_from_array(p), model_version=self.model_version,
                                 timings=out.timings, warnings=warned)
                for record_id, p, warned in zip(ids[rows], out.probabilities, warnings[rows]))
        return results

    def _predict_chunk(self, signals: np.ndarray, meta: pd.DataFrame, severity_convention: str,
                       first_row: int = 0) -> _ChunkOutput:
        a = self._artifacts
        started = perf_counter()
        features = FeatureBundle(signals, meta, a.bearing_geometry, a.type_rms_stats, severity_convention)
        _require_finite(features, first_row)
        extracted = perf_counter()

        base: dict[str, np.ndarray] = {}
        for name, spec in a.base_models.items():
            x = features.assemble(BASE_MODEL_GROUPS[name])
            if spec.condition_reference is not None:
                x = pd.concat([x, condition_features(features.meta, features.groups["tones"], spec.condition_reference)], axis=1)
            base[name] = _class_probabilities(spec.model, x[spec.feature_columns])

        pair = a.rotational_pair
        x = features.assemble(BASE_MODEL_GROUPS["rotational_pair"])
        pair_base = _class_probabilities(pair.base_model, x[pair.base_feature_columns])
        x = specialist_features(features.meta, features.assemble(SPECIALIST_GROUPS, include_base=False),
                                pair.specialist_reference)
        specialist = pair.specialist_model.predict_proba(x)
        base["rotational_pair"] = blend(pair_base, specialist)
        modelled = perf_counter()

        stacked = np.concatenate([base[name] for name in a.stacking_order], axis=1)
        probabilities = _class_probabilities(a.meta_model, stacked)
        finished = perf_counter()

        n = len(signals)
        timings = StageTimings(feature_extraction_seconds=(extracted - started) / n,
                               base_model_seconds=(modelled - extracted) / n,
                               stacking_seconds=(finished - modelled) / n)
        return _ChunkOutput(probabilities, base, {"base": pair_base, "specialist": specialist}, timings)
