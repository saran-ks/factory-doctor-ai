"""Healthy/imbalance specialist: input features and probability blending."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import LABELS
from .condition import condition_features

PAIR = np.searchsorted(np.array(LABELS), ["healthy", "imbalance"])
WEIGHT = .33


def specialist_features(meta: pd.DataFrame, raw_cache: pd.DataFrame, reference) -> pd.DataFrame:
    status = pd.DataFrame({
        "temperature": meta.temperature_c.to_numpy(), "load": meta.load_pct.to_numpy(),
        "rpm": meta.rpm.to_numpy(), "motor_base": (meta.sensor_mount == "motor_base").to_numpy(dtype="float32"),
    })
    for name in ("compressor", "conveyor_motor", "fan", "pump"):
        status[name] = (meta.machine_type == name).to_numpy(dtype="float32")
    cond = condition_features(meta, raw_cache, reference)
    return pd.concat([status.reset_index(drop=True), raw_cache.reset_index(drop=True), cond.reset_index(drop=True)], axis=1)


def blend(base_proba: np.ndarray, pair_proba: np.ndarray, weight: float = WEIGHT) -> np.ndarray:
    """Redistribute probability between healthy and imbalance.

    ``base_proba`` has one column per class and ``pair_proba`` has the
    specialist's [healthy, imbalance] columns. Only records whose two most likely
    classes are healthy and imbalance change, and their combined mass is kept.
    """
    valid = (np.sort(np.argsort(base_proba, axis=1)[:, -2:], axis=1) == PAIR).all(1)
    result = base_proba.copy()
    base_pair = base_proba[valid][:, PAIR]
    total = base_pair.sum(1, keepdims=True)
    result[np.ix_(valid, PAIR)] = (1 - weight) * base_pair + weight * total * pair_proba[valid]
    return result
