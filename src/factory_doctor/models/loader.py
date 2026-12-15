"""Locate, verify and load a model bundle.

Models are stored with joblib, which is based on pickle: loading a file can run
arbitrary code. Checksums detect corruption and incomplete copies. They do not
prove who produced a bundle, because a manifest can be rewritten along with the
files it describes. Load only bundles from a source you trust.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from ..config import BEARING_MODELS, LABELS, MACHINE_TYPES, MODEL_DIR_ENV_VAR, SOURCE_CHECKOUT_MODEL_DIR
from ..exceptions import ArtifactError

DIRECT_MODELS = ("robust_dyn_bg_cond", "resonance", "bearing_only", "catboost")
STACK_SOURCES = (*DIRECT_MODELS, "rotational_pair")
_PAIR = "base_models/rotational_pair"

REQUIRED_FILES = (
    *(f"base_models/{name}/{file}" for name in DIRECT_MODELS for file in ("model_full.joblib", "feature_columns.json")),
    "base_models/robust_dyn_bg_cond/condition_reference_full.joblib",
    f"{_PAIR}/base_model_full.joblib", f"{_PAIR}/base_feature_columns.json",
    f"{_PAIR}/specialist_model.joblib", f"{_PAIR}/specialist_reference.joblib",
    "meta_model.joblib", "type_rms_stats.json", "bearing_geometry.csv",
)


@dataclass(frozen=True)
class BaseModel:
    model: object
    feature_columns: list[str]
    condition_reference: object | None = None


@dataclass(frozen=True)
class RotationalPair:
    base_model: object
    base_feature_columns: list[str]
    specialist_model: object
    specialist_reference: object


@dataclass(frozen=True)
class LoadedArtifacts:
    model_version: str
    stacking_order: tuple[str, ...]
    base_models: dict[str, BaseModel]
    rotational_pair: RotationalPair
    meta_model: object
    type_rms_stats: pd.Series
    bearing_geometry: pd.DataFrame


def resolve_model_directory(model_directory: str | Path | None = None) -> Path:
    """Explicit argument, then the environment variable, then a source checkout's ``models/`` folder."""
    if model_directory is not None:
        directory, origin = Path(model_directory).expanduser(), "the model_directory argument"
    elif os.environ.get(MODEL_DIR_ENV_VAR):
        directory, origin = Path(os.environ[MODEL_DIR_ENV_VAR]).expanduser(), f"the {MODEL_DIR_ENV_VAR} variable"
    elif SOURCE_CHECKOUT_MODEL_DIR.is_dir():
        return SOURCE_CHECKOUT_MODEL_DIR
    else:
        raise ArtifactError(
            "No model bundle found. The trained models are distributed separately from this package. "
            f"Pass the bundle's path to FactoryDoctor.load(...) or set {MODEL_DIR_ENV_VAR}.")
    if not directory.is_dir():
        raise ArtifactError(f"Model bundle directory not found: {directory} (from {origin}).")
    return directory


def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ArtifactError(f"Could not read {path}: {exc}") from exc


def _read_manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    if not path.is_file():
        raise ArtifactError(f"{directory} is not a model bundle: manifest.json is missing.")
    manifest = _read_json(path)
    keys = ("model_version", "class_order", "stacking_input_order", "file_checksums_sha256")
    if not isinstance(manifest, dict) or any(k not in manifest for k in keys):
        raise ArtifactError(f"{path} is not a valid manifest. Required keys: {', '.join(keys)}.")
    if manifest["class_order"] != list(LABELS):
        raise ArtifactError(f"{path}: class_order must be {list(LABELS)}, got {manifest['class_order']}.")
    if not isinstance(manifest["stacking_input_order"], list) or \
            sorted(map(str, manifest["stacking_input_order"])) != sorted(STACK_SOURCES):
        raise ArtifactError(f"{path}: stacking_input_order must list each of {', '.join(STACK_SOURCES)} once.")
    if not isinstance(manifest["file_checksums_sha256"], dict):
        raise ArtifactError(f"{path}: file_checksums_sha256 must map file names to checksums.")
    return manifest


def _check_files(directory: Path, checksums: dict[str, str], verify_checksums: bool) -> None:
    problems = []
    for name in REQUIRED_FILES:
        path = directory / name
        if not path.is_file():
            problems.append(f"{name}: missing")
        elif verify_checksums and name not in checksums:
            problems.append(f"{name}: no checksum in the manifest")
        elif verify_checksums and hashlib.sha256(path.read_bytes()).hexdigest() != checksums[name]:
            problems.append(f"{name}: checksum mismatch")
    if problems:
        raise ArtifactError(f"Model bundle {directory} failed verification:\n  " + "\n  ".join(problems) +
                            "\nNo model was loaded. Copy the complete bundle again from its trusted source.")


def load_artifacts(model_directory: str | Path | None = None, verify_checksums: bool = True) -> LoadedArtifacts:
    """Load a bundle. Nothing is unpickled until every required file is present and verified."""
    directory = resolve_model_directory(model_directory)
    manifest = _read_manifest(directory)
    _check_files(directory, manifest["file_checksums_sha256"], verify_checksums)

    def load(name: str):
        try:
            return joblib.load(directory / name)
        except Exception as exc:
            raise ArtifactError(f"Could not load {name}: {exc}. Check that the installed library versions match "
                                "those required by this package.") from exc

    base_models = {}
    for name in DIRECT_MODELS:
        has_reference = name == "robust_dyn_bg_cond"
        base_models[name] = BaseModel(
            model=load(f"base_models/{name}/model_full.joblib"),
            feature_columns=_read_json(directory / f"base_models/{name}/feature_columns.json"),
            condition_reference=load(f"base_models/{name}/condition_reference_full.joblib") if has_reference else None)
    pair = RotationalPair(
        base_model=load(f"{_PAIR}/base_model_full.joblib"),
        base_feature_columns=_read_json(directory / f"{_PAIR}/base_feature_columns.json"),
        specialist_model=load(f"{_PAIR}/specialist_model.joblib"),
        specialist_reference=load(f"{_PAIR}/specialist_reference.joblib"))

    type_rms = pd.Series(_read_json(directory / "type_rms_stats.json"), dtype="float64")
    geometry = pd.read_csv(directory / "bearing_geometry.csv", dtype={"bearing_model": str}).set_index("bearing_model")
    if not set(MACHINE_TYPES) <= set(type_rms.index) or not set(BEARING_MODELS) <= set(geometry.index):
        raise ArtifactError(f"Model bundle {directory} does not cover every supported machine type and bearing model.")
    return LoadedArtifacts(
        model_version=str(manifest["model_version"]), stacking_order=tuple(manifest["stacking_input_order"]),
        base_models=base_models, rotational_pair=pair, meta_model=load("meta_model.joblib"),
        type_rms_stats=type_rms, bearing_geometry=geometry)
