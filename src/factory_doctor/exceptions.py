"""Exceptions raised by factory_doctor."""
from __future__ import annotations


class FactoryDoctorError(Exception):
    """Base class for all package errors."""


class ArtifactError(FactoryDoctorError):
    """The model bundle is missing, incomplete, malformed or fails its checksums.

    Raised by `FactoryDoctor.load`, never deferred to the first prediction.
    """


class ValidationError(FactoryDoctorError, ValueError):
    """The input cannot be processed.

    For batches, ``row_errors`` maps each rejected row position to its message.
    It is empty when the problem concerns the batch as a whole.
    """

    def __init__(self, message: str, row_errors: dict[int, str] | None = None):
        super().__init__(message)
        self.row_errors = dict(row_errors or {})


class UnsupportedCategoryError(ValidationError):
    """A machine type, sensor mount or bearing model the models were not trained on."""
