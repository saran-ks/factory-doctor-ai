"""Input validation shared by single-record and batch prediction.

Errors mean a record cannot be processed. Warnings mean it was processed but
lies outside the operating conditions seen in training.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import fields

import numpy as np
import pandas as pd

from ..config import BEARING_MODELS, DEFAULT_CHUNK_SIZE, FS, MACHINE_TYPES, SENSOR_MOUNTS, N
from ..exceptions import UnsupportedCategoryError, ValidationError
from ..schemas import MachineMetadata, ValidationWarning

CATEGORIES = {"machine_type": MACHINE_TYPES, "sensor_mount": SENSOR_MOUNTS, "bearing_model": BEARING_MODELS}
NUMERIC_FIELDS = ("rpm", "load_pct", "power_kw", "age_years", "temperature_c")
REQUIRED_FIELDS = tuple(f.name for f in fields(MachineMetadata) if f.name != "id")

# Extremes observed in training. They describe the data, not physical limits.
TRAINING_RANGES = {
    "rpm": (696, 3613), "load_pct": (20, 100), "power_kw": (1.5, 75), "age_years": (0, 32.9),
    "temperature_c": (20.3, 79.3),
}
_MAX_ROWS_IN_MESSAGE = 5


def _is_missing(value) -> bool:
    return value is None or (np.ndim(value) == 0 and bool(pd.isna(value)))


def validate_metadata(metadata: Mapping | MachineMetadata) -> tuple[dict, list[ValidationWarning]]:
    """Check one record's metadata.

    Returns the cleaned fields (categories as text, numbers as float, plus
    ``id``) and any warnings.
    """
    if isinstance(metadata, MachineMetadata):
        metadata = {f.name: getattr(metadata, f.name) for f in fields(metadata)}
    if not isinstance(metadata, Mapping):
        raise ValidationError(f"Metadata must be a MachineMetadata or a mapping, got {type(metadata).__name__}.")

    missing = [name for name in REQUIRED_FIELDS if name not in metadata or
               (name not in NUMERIC_FIELDS and _is_missing(metadata[name])) or metadata[name] is None]
    if missing:
        raise ValidationError(f"Missing required metadata: {', '.join(missing)}.")

    clean: dict = {"id": None if _is_missing(metadata.get("id")) else metadata["id"]}
    for name, supported in CATEGORIES.items():
        # Bearing names such as "6205" are often parsed as integers when read from CSV.
        value = str(metadata[name])
        if value not in supported:
            raise UnsupportedCategoryError(
                f"{name}={value!r} is not supported. The models were trained only on: {', '.join(supported)}.")
        clean[name] = value

    for name in NUMERIC_FIELDS:
        value = metadata[name]
        is_number = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value):
            raise ValidationError(f"{name} must be a finite number, got {value!r}.")
        clean[name] = float(value)
    for name in ("rpm", "power_kw"):
        if clean[name] <= 0:
            raise ValidationError(f"{name} must be positive, got {clean[name]:g}.")
    for name in ("load_pct", "age_years"):
        if clean[name] < 0:
            raise ValidationError(f"{name} must not be negative, got {clean[name]:g}.")

    warnings = [
        ValidationWarning(name, f"{name}={clean[name]:g} is outside the range seen in training ({lo} to {hi}); "
                                "the prediction may be unreliable.")
        for name, (lo, hi) in TRAINING_RANGES.items() if not lo <= clean[name] <= hi
    ]
    return clean, warnings


def _numeric_array(signal, what: str) -> np.ndarray:
    try:
        arr = np.asarray(signal)
    except ValueError as exc:
        raise ValidationError(f"{what} must be a rectangular numeric array: {exc}") from exc
    if not (np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.integer)):
        raise ValidationError(f"{what} must be real-valued numbers, got dtype {arr.dtype}.")
    return arr


def _signal_problem(nan: bool, finite: bool, constant: bool) -> str | None:
    if nan:
        return "signal contains NaN values."
    if not finite:
        return "signal contains infinite values, or values too large for float32."
    if constant:
        return "signal is constant, so it carries no vibration information (check the sensor)."
    return None


def validate_signal(signal) -> np.ndarray:
    """Check one record's waveform and return it as a 1-D array."""
    arr = _numeric_array(signal, "Signal")
    if arr.ndim != 1:
        raise ValidationError(f"Expected a 1-D signal, got shape {arr.shape}. Use predict_batch for several records.")
    if arr.shape[0] != N:
        raise ValidationError(f"Expected {N} samples (1 s at {FS} Hz), got {arr.shape[0]}.")
    errors = _signal_row_errors(arr[None, :])
    if errors:
        raise ValidationError(errors[0][0].upper() + errors[0][1:])
    return arr


def _signal_row_errors(arr: np.ndarray) -> dict[int, str]:
    errors = {}
    for start in range(0, len(arr), DEFAULT_CHUNK_SIZE):
        with np.errstate(over="ignore"):
            block = np.asarray(arr[start:start + DEFAULT_CHUNK_SIZE], dtype="float32")
        nan, finite = np.isnan(block).any(1), np.isfinite(block).all(1)
        constant = block.max(1) == block.min(1)
        for i in np.flatnonzero(nan | ~finite | constant):
            errors[start + int(i)] = _signal_problem(nan[i], finite[i], constant[i])
    return errors


def _metadata_records(metadata) -> list:
    if isinstance(metadata, pd.DataFrame):
        absent = [name for name in REQUIRED_FIELDS if name not in metadata.columns]
        if absent:
            raise ValidationError(f"Missing required metadata columns: {', '.join(absent)}.")
        wanted = [c for c in ("id", *REQUIRED_FIELDS) if c in metadata.columns]
        if metadata[wanted].shape[1] != len(wanted):
            raise ValidationError("Metadata has duplicate column names.")
        # Column by column, so each value keeps its own type.
        return [dict(zip(wanted, row)) for row in zip(*(metadata[c].tolist() for c in wanted))]
    if isinstance(metadata, (Mapping, MachineMetadata, str)) or not isinstance(metadata, Iterable):
        raise ValidationError("Batch metadata must be a DataFrame or a sequence with one entry per record.")
    return list(metadata)


def validate_batch(signals, metadata, ids=None) -> tuple[np.ndarray, pd.DataFrame, list, list[tuple]]:
    """Check a whole batch before any feature is computed.

    A batch is accepted or rejected as a unit. If any record is invalid, the
    error reports every rejected row. Returns the signals, a clean metadata
    frame, the record ids and each record's warnings, all in input order.
    """
    arr = _numeric_array(signals, "Signals")
    if arr.ndim != 2:
        raise ValidationError(f"Expected signals of shape (records, {N}), got {arr.shape}.")
    records = _metadata_records(metadata)
    if len(arr) != len(records):
        raise ValidationError(f"Got {len(arr)} signals but {len(records)} metadata records.")
    if len(arr) == 0:
        raise ValidationError("The batch contains no records.")
    if arr.shape[1] != N:
        raise ValidationError(f"Expected {N} samples per record (1 s at {FS} Hz), got {arr.shape[1]}.")
    if ids is not None:
        ids = list(ids)
        if len(ids) != len(arr):
            raise ValidationError(f"Got {len(ids)} ids but {len(arr)} records.")

    clean, warnings, errors, category_only = [], [], {}, True
    for i, record in enumerate(records):
        try:
            fields_, warned = validate_metadata(record)
            clean.append(fields_)
            warnings.append(tuple(warned))
        except ValidationError as exc:
            errors[i] = str(exc)
            category_only &= isinstance(exc, UnsupportedCategoryError)
    for i, message in _signal_row_errors(arr).items():
        errors[i] = f"{errors[i]} Also: {message}" if i in errors else message[0].upper() + message[1:]
        category_only = False

    if errors:
        errors = dict(sorted(errors.items()))
        shown = [f"row {i}: {message}" for i, message in list(errors.items())[:_MAX_ROWS_IN_MESSAGE]]
        if len(errors) > len(shown):
            shown.append(f"... and {len(errors) - len(shown)} more (see row_errors)")
        kind = UnsupportedCategoryError if category_only else ValidationError
        raise kind(f"Batch rejected: {len(errors)} of {len(arr)} records are invalid.\n  " + "\n  ".join(shown), errors)

    frame = pd.DataFrame(clean)
    if ids is None:
        ids = [record["id"] for record in clean]
    return arr, frame.drop(columns="id"), ids, warnings
