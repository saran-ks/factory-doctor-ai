"""Signal format, supported categories and defaults."""
from __future__ import annotations

from pathlib import Path

FS: int = 2048
"""Sampling frequency in Hz."""

N: int = 2048
"""Samples per record (one second)."""

LABELS: tuple[str, ...] = ("bearing_fault", "healthy", "imbalance", "looseness", "misalignment")
"""Class order of every probability array in the package."""

MACHINE_TYPES: tuple[str, ...] = ("pump", "fan", "compressor", "conveyor_motor")
SENSOR_MOUNTS: tuple[str, ...] = ("bearing_housing", "motor_base")
BEARING_MODELS: tuple[str, ...] = ("NU206", "6308", "22310", "6205", "6206", "6305")

DEFAULT_CHUNK_SIZE: int = 500
"""Records processed at once by `FactoryDoctor.predict_batch`. Bounds peak memory."""

MODEL_DIR_ENV_VAR = "FACTORY_DOCTOR_MODEL_DIR"
MODEL_BUNDLE_NAME = "factory_doctor_v1"

SOURCE_CHECKOUT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models" / MODEL_BUNDLE_NAME
"""Bundle location in a source checkout. It does not exist for an installed package."""
