"""Synthetic inputs and stand-in models. Nothing here comes from recorded data."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from factory_doctor.config import BEARING_MODELS, FS, LABELS, MACHINE_TYPES, SENSOR_MOUNTS, N
from factory_doctor.models.loader import DIRECT_MODELS, STACK_SOURCES, BaseModel, LoadedArtifacts, RotationalPair

TIME = np.arange(N) / FS


def record(**changes) -> dict:
    base = dict(id="m-1", machine_type="pump", rpm=1800.0, load_pct=60.0, power_kw=15.0, bearing_model="6205",
                sensor_mount="bearing_housing", age_years=5.0, temperature_c=45.0)
    return {**base, **changes}


def tone(freq: float, amplitude: float = 1.0, phase: float = 0.0) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * freq * TIME + phase)


def noise(level: float = .02, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, level, N)


GOOD_SIGNAL = (tone(30, .2) + noise()).astype("float32")


def varied_batch(n: int, seed: int = 1) -> tuple[np.ndarray, pd.DataFrame]:
    """Distinct records that together cover every supported category."""
    rng = np.random.default_rng(seed)
    rows, signals = [], []
    for i in range(n):
        rpm = float(rng.uniform(800, 3500))
        rows.append(record(id=f"m-{i}", rpm=rpm, machine_type=MACHINE_TYPES[i % 4], sensor_mount=SENSOR_MOUNTS[(i // 4) % 2],
                           bearing_model=BEARING_MODELS[i % 6], load_pct=float(rng.uniform(25, 95))))
        signals.append(tone(rpm / 60, rng.uniform(.03, .3)) + tone(rpm / 30, rng.uniform(0, .2)) + noise(.03, seed=100 + i))
    return np.stack(signals).astype("float32"), pd.DataFrame(rows)


def bearing_geometry() -> pd.DataFrame:
    """Fault orders from the standard kinematic formulas for made-up bearing dimensions."""
    rows = {}
    for i, name in enumerate(BEARING_MODELS):
        balls, ratio = 8 + i, .20 + .01 * i
        rows[name] = (balls / 2 * (1 - ratio), balls / 2 * (1 + ratio), (1 - ratio ** 2) / (2 * ratio), (1 - ratio) / 2)
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=["bpfo_order", "bpfi_order", "bsf_order", "ftf_order"])
    return frame.rename_axis("bearing_model")


def type_rms() -> pd.Series:
    return pd.Series(dict.fromkeys(MACHINE_TYPES, .1))


class StubClassifier:
    """Input-dependent scores, with classes deliberately not in package order and rows not summing to one."""

    def __init__(self, classes=LABELS[::-1], seed=0, delay=0.0):
        self.classes_, self.seed, self.delay = np.array(classes), seed, delay

    def predict_proba(self, x):
        time.sleep(self.delay)
        x = np.asarray(x, dtype="float64")
        weights = np.random.default_rng(self.seed).normal(size=(x.shape[1], len(self.classes_)))
        scores = np.exp(np.tanh(x) @ weights / x.shape[1])
        return 2 * scores / scores.sum(1, keepdims=True)


class StubPair(StubClassifier):
    def __init__(self):
        super().__init__(classes=("healthy", "imbalance"))

    def predict_proba(self, x):
        return np.tile([.9, .1], (len(x), 1))


class ZeroRegressor:
    def predict(self, x):
        return np.zeros(len(x))


def stub_artifacts(base_delay: float = 0.0, meta_delay: float = 0.0) -> LoadedArtifacts:
    reference = ([ZeroRegressor()] * 4, [1.0] * 4)
    columns = ["rms", "ratio_2x_1x", "tone_amp_0", "comb_outer_380_max"]
    models = {name: BaseModel(StubClassifier(seed=i, delay=base_delay),
                              columns + (["condition_z_temperature"] if name == "robust_dyn_bg_cond" else []),
                              reference if name == "robust_dyn_bg_cond" else None)
              for i, name in enumerate(DIRECT_MODELS)}
    return LoadedArtifacts("stub", STACK_SOURCES, models, RotationalPair(StubClassifier(seed=9), columns, StubPair(), reference),
                           StubClassifier(seed=10, delay=meta_delay), type_rms(), bearing_geometry())


def write_stub_bundle(directory: Path) -> Path:
    """A complete, loadable bundle in the real on-disk layout."""
    a = stub_artifacts()
    for name, spec in a.base_models.items():
        folder = directory / "base_models" / name
        folder.mkdir(parents=True)
        joblib.dump(spec.model, folder / "model_full.joblib")
        (folder / "feature_columns.json").write_text(json.dumps(spec.feature_columns))
        if spec.condition_reference is not None:
            joblib.dump(spec.condition_reference, folder / "condition_reference_full.joblib")
    folder = directory / "base_models" / "rotational_pair"
    folder.mkdir()
    joblib.dump(a.rotational_pair.base_model, folder / "base_model_full.joblib")
    (folder / "base_feature_columns.json").write_text(json.dumps(a.rotational_pair.base_feature_columns))
    joblib.dump(a.rotational_pair.specialist_model, folder / "specialist_model.joblib")
    joblib.dump(a.rotational_pair.specialist_reference, folder / "specialist_reference.joblib")
    joblib.dump(a.meta_model, directory / "meta_model.joblib")
    (directory / "type_rms_stats.json").write_text(a.type_rms_stats.to_json())
    a.bearing_geometry.to_csv(directory / "bearing_geometry.csv")
    checksums = {str(p.relative_to(directory)): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in sorted(directory.rglob("*")) if p.is_file()}
    (directory / "manifest.json").write_text(json.dumps({
        "model_version": "stub", "class_order": list(LABELS), "stacking_input_order": list(STACK_SOURCES),
        "file_checksums_sha256": checksums}))
    return directory
