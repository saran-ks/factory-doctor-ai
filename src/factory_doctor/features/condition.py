"""Deviation from the healthy operating reference.

Robust regressions fitted on healthy machines predict temperature and shaft
amplitudes from operating conditions. The features are the scaled residuals.
The fitted regressions are loaded from the model bundle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPES = ("compressor", "conveyor_motor", "fan", "pump")
TARGETS = ("temperature", "shaft_1x", "shaft_2x", "shaft_3x")
EPS = 1e-8


def covariates(meta: pd.DataFrame, tones: pd.DataFrame):
    speed = np.log(meta.rpm.to_numpy() / 1800)
    load = (meta.load_pct.to_numpy() - 60) / 40
    power = np.log1p(meta.power_kw.to_numpy()) / 4
    age = meta.age_years.to_numpy() / 5
    types = (meta.machine_type.to_numpy()[:, None] == TYPES).astype("float32")
    mount = (meta.sensor_mount.to_numpy() == "motor_base").astype("float32")
    env = np.column_stack([types, mount, load, load ** 2, speed, power, age, types * load[:, None],
                            types * speed[:, None], types * mount[:, None]])
    harmonics = np.log(tones[[f"tone_amp_{j}" for j in range(3, 10)]].to_numpy() + 1e-5)
    vib = np.column_stack([env, np.log(tones.tone_high_floor.to_numpy() + EPS), harmonics,
                            (types[:, :, None] * harmonics[:, None, :]).reshape(len(meta), -1)])
    return env, vib


def targets(meta: pd.DataFrame, tones: pd.DataFrame):
    return np.column_stack([meta.temperature_c.to_numpy(),
                             np.log(tones[[f"tone_amp_{j}" for j in range(3)]].to_numpy() + 1e-5)])


def condition_features(meta: pd.DataFrame, tones: pd.DataFrame, reference) -> pd.DataFrame:
    models, scales = reference
    actual = targets(meta, tones)
    env, vib = covariates(meta, tones)
    expected = np.column_stack([model.predict(env if j == 0 else vib) for j, model in enumerate(models)])
    normal = (actual - expected) / scales
    return pd.DataFrame(normal.astype("float32"), columns=[f"condition_z_{c}" for c in TARGETS])
