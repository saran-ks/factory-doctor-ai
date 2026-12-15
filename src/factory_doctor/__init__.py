"""Vibration-based fault diagnosis for rotating machines.

Example::

    from factory_doctor import FactoryDoctor

    engine = FactoryDoctor.load("path/to/model_bundle")
    result = engine.predict(signal, metadata)
"""
import os

# Takes effect only if NumPy has not been imported yet; existing values win.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "2")

from .exceptions import (  # noqa: E402
    ArtifactError,
    FactoryDoctorError,
    UnsupportedCategoryError,
    ValidationError,
)
from .inference.engine import FactoryDoctor  # noqa: E402
from .schemas import (  # noqa: E402
    DiagnosticResult,
    MachineMetadata,
    PredictionResult,
    StageTimings,
    ValidationWarning,
)

__version__ = "0.1.0"
__all__ = [
    "ArtifactError", "DiagnosticResult", "FactoryDoctor", "FactoryDoctorError", "MachineMetadata",
    "PredictionResult", "StageTimings", "UnsupportedCategoryError", "ValidationError", "ValidationWarning",
    "__version__",
]
