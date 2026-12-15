"""Spectral and statistical feature base (97 columns).

Waveform statistics, shaft-order energies, bearing-frequency and envelope
features, noise-aware ratios, and RMS relative to the machine type's typical
level. The per-type RMS medians are the only fitted values used here; they are
loaded from the model bundle.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as spstats
from scipy.signal import hilbert

from ..config import FS, N
from ..signal_processing.spectral import (
    FREQS,
    energy_at_freq,
    hann_power_spectrum,
    local_snr,
    magnitude,
    raw_power_spectrum,
    rotational_freq,
)

HARMONICS = list(range(1, 11))
HALF_ORDERS = [0.5, 1.5, 2.5, 3.5, 4.5]
MAINS_FREQS = [50.0, 100.0]
BANDS = [0, 50, 100, 200, 400, 1025]

# Computed but not used by the models: one is constant, one nearly duplicates another column.
DROPPED_COLUMNS = ("coincide_1x_100hz", "clearance_factor")

FAULT_DEFS = [
    ('bpfo', 'bpfo_order', 1.0),
    ('bpfi', 'bpfi_order', 1.0),
    ('bsf', 'bsf_order', 2.0),
    ('ftf', 'ftf_order', 1.0),
]


def baseline_statistics(X: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    S = magnitude(np.fft.rfft(X, axis=1)) ** 2
    f = pd.DataFrame({
        'rms': X.std(1), 'peak': np.abs(X).max(1), 'crest': np.abs(X).max(1) / X.std(1),
        'kurtosis': spstats.kurtosis(X, axis=1), 'skew': spstats.skew(X, axis=1),
        'p01': np.percentile(X, 1, axis=1), 'p99': np.percentile(X, 99, axis=1),
    }, index=df.index)
    for a, b in zip(BANDS[:-1], BANDS[1:]):
        f[f'band_{a}_{b}'] = np.log(S[:, a:b].sum(1) + 1e-9)
    f['rpm'] = df.rpm.values
    f['load_pct'] = df.load_pct.values
    f['power_kw'] = df.power_kw.values
    f['age_years'] = df.age_years.values
    f['temperature_c'] = df.temperature_c.values
    f['motor_base'] = (df.sensor_mount == 'motor_base').astype(int).values
    for ty in ['pump', 'fan', 'compressor', 'conveyor_motor']:
        f[ty] = (df.machine_type == ty).astype(int).values
    return f


def shaft_order_features(X: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    S = hann_power_spectrum(X)
    f1 = rotational_freq(df)
    total_energy = S.sum(axis=1) + 1e-9
    harm_e, feats = {}, {}
    for k in HARMONICS:
        e = energy_at_freq(S, k * f1, radius=2)
        harm_e[k] = e
        feats[f'harm_{k}x_energy'] = np.log1p(e)
    half_e = {}
    for k in HALF_ORDERS:
        e = energy_at_freq(S, k * f1, radius=1)
        half_e[k] = e
        feats[f'harm_{str(k).replace(".", "_")}x_energy'] = np.log1p(e)
    e1 = harm_e[1] + 1e-9
    feats['ratio_2x_1x'] = harm_e[2] / e1
    feats['ratio_3x_1x'] = harm_e[3] / e1
    high_sum = sum(harm_e[k] for k in range(3, 11))
    feats['ratio_highsum_1x'] = high_sum / e1
    sub_sum = sum(half_e.values())
    feats['ratio_subharm_1x'] = sub_sum / e1
    feats['subharmonic_energy'] = np.log1p(sub_sum)
    median_spec = np.median(S, axis=1)
    harmonic_count = np.zeros(len(df))
    for k in HARMONICS:
        harmonic_count += (harm_e[k] > 3 * median_spec).astype(int)
    feats['harmonic_count'] = harmonic_count
    top_sum = sum(harm_e[k] for k in HARMONICS)
    feats['spectral_concentration'] = top_sum / total_energy
    return pd.DataFrame(feats, index=df.index)


def waveform_shape_features(X: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    absX = np.abs(X)
    mean_abs = absX.mean(axis=1)
    rms = X.std(axis=1)
    peak = absX.max(axis=1)
    sqrt_mean = np.sqrt(absX).mean(axis=1)
    feats = {}
    feats['impulse_factor'] = peak / (mean_abs + 1e-9)
    feats['shape_factor'] = rms / (mean_abs + 1e-9)
    feats['clearance_factor'] = peak / (sqrt_mean ** 2 + 1e-9)
    S = raw_power_spectrum(X)
    Ssum = S.sum(axis=1) + 1e-12
    p = S / Ssum[:, None]
    feats['spectral_entropy'] = -(p * np.log(p + 1e-12)).sum(axis=1)
    feats['spectral_centroid'] = (FREQS[None, :] * S).sum(axis=1) / Ssum
    gmean = np.exp(np.log(S + 1e-12).mean(axis=1))
    amean = S.mean(axis=1) + 1e-12
    feats['spectral_flatness'] = gmean / amean
    F = np.fft.rfft(X, axis=1)
    acf = np.fft.irfft(F * np.conj(F), n=N, axis=1).real
    acf0 = acf[:, 0:1] + 1e-12
    acf_norm = acf / acf0
    f1 = rotational_freq(df)
    lag = np.clip(np.round(FS / np.maximum(f1, 1e-6)).astype(int), 1, N - 1)
    feats['autocorr_rotational_period'] = np.take_along_axis(acf_norm, lag[:, None], axis=1)[:, 0]
    feats['pulse_fraction_3sigma'] = (absX > 3 * rms[:, None]).mean(axis=1)
    return pd.DataFrame(feats, index=df.index)


def _fault_frequencies(df: pd.DataFrame, bearings_df: pd.DataFrame) -> dict[str, np.ndarray]:
    bmap = bearings_df.set_index('bearing_model') if 'bearing_model' in bearings_df.columns else bearings_df
    f1 = rotational_freq(df)
    freqs = {}
    for name, col, mult in FAULT_DEFS:
        order = df.bearing_model.map(bmap[col]).to_numpy(dtype=np.float64)
        freqs[name] = mult * order * f1
    return freqs


def bearing_envelope_features(X: np.ndarray, df: pd.DataFrame, bearings_df: pd.DataFrame) -> pd.DataFrame:
    freqs = _fault_frequencies(df, bearings_df)
    S = hann_power_spectrum(X)
    feats = {}
    for name, freq in freqs.items():
        feats[f'{name}_1x_energy'] = np.log1p(energy_at_freq(S, freq, radius=2))
        feats[f'{name}_2x_energy'] = np.log1p(energy_at_freq(S, 2 * freq, radius=2))
        feats[f'{name}_snr'] = local_snr(S, freq)
    band_lo, band_hi = 400.0, 1000.0
    mask = ((FREQS >= band_lo) & (FREQS <= band_hi)).astype(np.float32)
    Xf = np.fft.rfft(X, axis=1)
    x_bp = np.fft.irfft(Xf * mask[None, :], n=N, axis=1)
    env = magnitude(hilbert(x_bp, axis=1))
    env_c = env - env.mean(axis=1, keepdims=True)
    Senv = magnitude(np.fft.rfft(env_c, axis=1)) ** 2
    for name, freq in freqs.items():
        feats[f'env_{name}_1x_energy'] = np.log1p(energy_at_freq(Senv, freq, radius=2))
        feats[f'env_{name}_2x_energy'] = np.log1p(energy_at_freq(Senv, 2 * freq, radius=2))
        feats[f'env_{name}_snr'] = local_snr(Senv, freq)
    feats['env_total_energy'] = np.log1p(Senv.sum(axis=1))
    return pd.DataFrame(feats, index=df.index)


_MACHINE_MOUNT_COMBINATIONS = tuple(sorted(
    f"{mt}_{sm}" for mt in ("compressor", "conveyor_motor", "fan", "pump")
    for sm in ("bearing_housing", "motor_base")
))
# Fixed, not inferred from the batch: one-hot encoding a single record must still
# produce all eight columns the models were trained on.


def noise_aware_features(X: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    S = hann_power_spectrum(X)
    f1 = rotational_freq(df)
    feats = {}
    for hz in MAINS_FREQS:
        idx = np.full(len(df), int(round(hz)))
        feats[f'mains_{int(hz)}hz_energy'] = np.log1p(S[np.arange(len(df))[:, None],
                                                         np.clip(idx[:, None] + np.arange(-1, 2), 0, S.shape[1] - 1)].sum(axis=1))
    for k in [1, 2, 3]:
        target = k * f1
        for hz in MAINS_FREQS:
            feats[f'coincide_{k}x_{int(hz)}hz'] = (np.abs(target - hz) <= 2).astype(int)
    for k in [1, 2, 3, 4, 5]:
        feats[f'snr_{k}x'] = local_snr(S, k * f1)
    out = pd.DataFrame(feats, index=df.index)
    combo = df.machine_type.astype(str) + '_' + df.sensor_mount.astype(str)
    dummies = pd.DataFrame({f'combo_{cat}': (combo == cat).astype(int) for cat in _MACHINE_MOUNT_COMBINATIONS}, index=df.index)
    out = pd.concat([out, dummies], axis=1)
    return out


def relative_rms_feature(X: np.ndarray, df: pd.DataFrame, stats_series: pd.Series) -> pd.DataFrame:
    rms = X.std(axis=1)
    denom = df.machine_type.map(stats_series).to_numpy(dtype=np.float64)
    return pd.DataFrame({'rms_rel_machine_type': rms / (denom + 1e-9)}, index=df.index)


def build_spectral_base(X: np.ndarray, df: pd.DataFrame, bearings_df: pd.DataFrame,
                       type_rms_stats: pd.Series) -> pd.DataFrame:
    """Assemble the 97 columns in training order."""
    parts = [baseline_statistics(X, df), shaft_order_features(X, df), waveform_shape_features(X, df),
             bearing_envelope_features(X, df, bearings_df), noise_aware_features(X, df),
             relative_rms_feature(X, df, type_rms_stats)]
    full = pd.concat([p.reset_index(drop=True) for p in parts], axis=1)
    kept = [c for c in full.columns if c not in DROPPED_COLUMNS]
    return full[kept]
