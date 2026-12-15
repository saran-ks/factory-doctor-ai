"""Compute every feature group once and assemble each model's input from them."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rotational_bearing, signal_models, spectral_base

BASE_MODEL_GROUPS: dict[str, tuple[str, ...]] = {
    "robust_dyn_bg_cond": ("tones", "comb", "cyclic", "robust", "dynamics", "background"),
    "resonance": ("tones", "comb", "resonance"),
    "bearing_only": ("tones", "comb", "impact", "resonance", "joint_fit"),
    "catboost": ("tones", "comb", "modulation", "orbit", "impact", "resonance", "joint_fit"),
    "rotational_pair": ("tones", "comb", "cyclic"),
}
"""Feature groups each base learner uses in addition to the shared 155-column base."""

SPECIALIST_GROUPS = ("tones", "robust", "dynamics", "background")
"""Groups used by the healthy/imbalance specialist, which does not use the shared base."""


class FeatureBundle:
    """All feature groups for one batch of validated records."""

    def __init__(self, signals: np.ndarray, meta: pd.DataFrame, bearing_geometry: pd.DataFrame,
                 type_rms_stats: pd.Series, severity_convention: str = "test"):
        if severity_convention not in rotational_bearing.SEVERITY_CONVENTIONS:
            raise ValueError(f"severity_convention must be one of {rotational_bearing.SEVERITY_CONVENTIONS}, "
                             f"got {severity_convention!r}.")
        meta = meta.reset_index(drop=True)
        self.meta = meta = meta.assign(id=meta.index)
        sm, geometry = signal_models, bearing_geometry

        tones = sm.tone_features(signals, meta)
        comb = sm.comb_features(signals, meta, geometry)
        resonance = sm.resonance_features(signals, meta, tones)
        reconstruction = sm.reconstruction_features(signals, meta, tones)
        self.groups = {
            "tones": tones,
            "comb": comb,
            "cyclic": sm.cyclic_features(signals, meta, geometry),
            "robust": sm.robust_features(signals, meta, tones),
            "dynamics": sm.dynamics_features(signals, meta, tones),
            "background": sm.background_features(signals, meta, tones),
            "resonance": resonance,
            "impact": sm.impact_features(signals, meta, tones, geometry),
            "modulation": sm.modulation_features(signals, meta, reconstruction),
            "orbit": sm.orbit_features(signals, meta, reconstruction),
            "joint_fit": sm.joint_fit_features(signals, meta, reconstruction, comb, geometry, resonance),
        }
        spectral = spectral_base.build_spectral_base(signals, meta, geometry, type_rms_stats)
        rotational = rotational_bearing.build_rotational_bearing_base(
            signals, meta, geometry, severity_convention=severity_convention)
        self.shared_base = pd.concat([spectral.reset_index(drop=True), rotational.reset_index(drop=True)], axis=1)

    def assemble(self, groups: tuple[str, ...], include_base: bool = True) -> pd.DataFrame:
        parts = [self.shared_base] if include_base else []
        return pd.concat(parts + [self.groups[name].reset_index(drop=True) for name in groups], axis=1)
