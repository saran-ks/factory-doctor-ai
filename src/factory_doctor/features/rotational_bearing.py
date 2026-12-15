"""Rotational and bearing feature base (58 columns).

Least-squares shaft-order amplitudes, matched-filter bearing evidence, residual
severity, a joint multi-harmonic fit and an impulse-train fit to the envelope.
Every column is a deterministic function of one record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import hilbert

from ..config import N
from ..signal_processing.decomposition import (
    T,
    amp_phase,
    damped_oscillation_template,
    explained_energy_fraction,
    fit_joint_multiharmonic,
    fit_joint_two_frequency,
    fit_single_frequency,
    matched_filter_reduce,
    reconstruct,
    refine_frequency_grid,
)
from ..signal_processing.spectral import FREQS, energy_at_freq, local_snr, magnitude, rotational_freq

HARMONICS = list(range(1, 11))
HALF_ORDERS = [0.5, 1.5, 2.5, 3.5, 4.5]
ALL_ORDERS = HARMONICS + HALF_ORDERS
FAULT_COLS = {'bpfo': ('bpfo_order', 1.0), 'bpfi': ('bpfi_order', 1.0), 'bsf': ('bsf_order', 2.0), 'ftf': ('ftf_order', 1.0)}
F_R_GRID = [500.0, 600.0, 700.0, 800.0, 900.0]
TAU_GRID = [0.005, 0.01, 0.02]
F_R_FINE = [450.0, 550.0, 650.0, 750.0, 850.0, 950.0]
TAU_FINE = [0.004, 0.0075, 0.0125, 0.02, 0.03]


def _fault_freqs(meta: pd.DataFrame, bearings_df: pd.DataFrame, f1_all: np.ndarray) -> dict[str, np.ndarray]:
    bmap = bearings_df.set_index('bearing_model') if 'bearing_model' in bearings_df.columns else bearings_df
    freqs = {}
    for name, (col, mult) in FAULT_COLS.items():
        order = meta.bearing_model.map(bmap[col]).to_numpy(dtype=np.float64)
        freqs[name] = mult * order * f1_all
    return freqs


def rotational_fit_features(X: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    f1_all = rotational_freq(meta)
    amps, phases, ab_store = {}, {}, {}
    for k in ALL_ORDERS:
        a, b = fit_single_frequency(X, k * f1_all)
        amp, phase = amp_phase(a, b)
        amps[k], phases[k], ab_store[k] = amp, phase, (a, b)
    refined_f1, refined_amp1, nominal_amp1 = refine_frequency_grid(X, f1_all, pct=0.5, n_grid=7)
    freq_shift_hz = refined_f1 - f1_all
    amp_gain = refined_amp1 - nominal_amp1
    freqs_list = [k * f1_all for k in ALL_ORDERS]
    ab_list = [ab_store[k] for k in ALL_ORDERS]
    recon = reconstruct(X.shape, freqs_list, ab_list)
    explained_frac, resid = explained_energy_fraction(X, recon)
    feat = {}
    for k in HARMONICS:
        feat[f'lsq_amp_{k}x'] = np.log1p(amps[k])
    for k in HALF_ORDERS:
        feat[f'lsq_amp_{str(k).replace(".", "_")}x'] = np.log1p(amps[k])
    feat['lsq_ratio_2x_1x'] = amps[2] / (amps[1] + 1e-9)
    feat['lsq_ratio_3x_1x'] = amps[3] / (amps[1] + 1e-9)
    feat['lsq_phase_diff_2x_1x'] = np.mod(phases[2] - 2 * phases[1] + np.pi, 2 * np.pi) - np.pi
    feat['lsq_phase_diff_3x_1x'] = np.mod(phases[3] - 3 * phases[1] + np.pi, 2 * np.pi) - np.pi
    feat['lsq_explained_energy_frac'] = explained_frac
    feat['lsq_residual_rms'] = resid.std(axis=1)
    feat['lsq_refined_f1_shift_hz'] = freq_shift_hz
    feat['lsq_refined_amp1_gain'] = amp_gain
    feat['lsq_refined_amp1'] = np.log1p(refined_amp1)
    return pd.DataFrame(feat, index=meta.index)


def matched_filter_features(X: np.ndarray, meta: pd.DataFrame, bearings_df: pd.DataFrame) -> pd.DataFrame:
    f1_all = rotational_freq(meta)
    fault_freqs = _fault_freqs(meta, bearings_df, f1_all)
    band_lo, band_hi = 400.0, 1000.0
    mask = ((FREQS >= band_lo) & (FREQS <= band_hi)).astype(np.float32)
    Xf_full = np.fft.rfft(X, axis=1)
    X_bp = np.fft.irfft(Xf_full * mask[None, :], n=N, axis=1).astype(np.float32)

    templates = [damped_oscillation_template(fr, tau, length=256) for fr in F_R_GRID for tau in TAU_GRID]
    max_match_strength = np.zeros((len(templates), len(meta)), dtype=np.float32)

    def reducer(ti, out):
        max_match_strength[ti] = np.abs(out).max(axis=1)

    matched_filter_reduce(X_bp, templates, reducer)
    best_template_idx = max_match_strength.argmax(axis=0)
    best_match_strength = max_match_strength.max(axis=0)

    mf_output_best = np.zeros_like(X_bp)
    Xf_bp = np.fft.rfft(X_bp, axis=1)
    for ti, tmpl in enumerate(templates):
        rows = np.where(best_template_idx == ti)[0]
        if len(rows) == 0:
            continue
        tp = np.zeros(N, dtype=np.float32)
        tp[:len(tmpl)] = tmpl[::-1]
        Tf = np.fft.rfft(tp)
        out = np.fft.irfft(Xf_bp[rows] * Tf[None, :], n=N, axis=1).astype(np.float32)
        mf_output_best[rows] = out
        del out
    mf_env = magnitude(hilbert(mf_output_best, axis=1))
    mf_env_c = mf_env - mf_env.mean(axis=1, keepdims=True)
    Senv_mf = magnitude(np.fft.rfft(mf_env_c, axis=1)) ** 2
    del mf_output_best, mf_env, mf_env_c

    feat = {}
    periodicity_concentration = np.zeros(len(meta))
    for name, freq in fault_freqs.items():
        e1 = energy_at_freq(Senv_mf, freq, radius=2)
        snr = local_snr(Senv_mf, freq)
        feat[f'mf_env_{name}_energy'] = np.log1p(e1)
        feat[f'mf_env_{name}_snr'] = snr
        periodicity_concentration = np.maximum(periodicity_concentration, e1 / (Senv_mf.sum(axis=1) + 1e-9))
    feat['mf_best_match_strength'] = np.log1p(best_match_strength)
    feat['mf_best_template_fr'] = np.array([F_R_GRID[i // 3] for i in best_template_idx], dtype=np.float32)
    feat['mf_best_template_tau'] = np.array([TAU_GRID[i % 3] for i in best_template_idx], dtype=np.float32)
    feat['mf_periodicity_concentration'] = periodicity_concentration
    return pd.DataFrame(feat, index=meta.index)


SEVERITY_CONVENTIONS = ("test", "train")


def severity_features(meta: pd.DataFrame, rotational: pd.DataFrame, matched: pd.DataFrame,
                         severity_convention: str = "test") -> pd.DataFrame:
    """Residual level and bearing evidence relative to it.

    ``severity_convention`` covers a known mismatch in the trained system:
    ``severity_bearing_snr`` was computed from log-compressed match strength
    for training and cross-validation (``"train"``) but from raw match strength
    at deployment (``"test"``, the default). The deployed behaviour is preserved
    deliberately; aligning the two would require revalidating the models.
    """
    if severity_convention not in SEVERITY_CONVENTIONS:
        raise ValueError(f"severity_convention must be one of {SEVERITY_CONVENTIONS}, "
                         f"got {severity_convention!r}")
    residual_rms = rotational['lsq_residual_rms'].to_numpy()
    amp_1x_se = np.sqrt(2.0 / N) * residual_rms
    if severity_convention == "test":
        bearing_snr = np.expm1(matched['mf_best_match_strength'].to_numpy()) / (residual_rms + 1e-6)
    else:
        bearing_snr = matched['mf_best_match_strength'].to_numpy() / (residual_rms + 1e-6)
    feat = {
        'severity_residual_rms': residual_rms,
        'severity_bearing_snr': bearing_snr,
        'severity_amp1x_relative_se': amp_1x_se / (np.expm1(rotational['lsq_refined_amp1'].to_numpy()) + 1e-6),
        'severity_residual_rms_norm_by_load': residual_rms / (meta.load_pct.to_numpy() / 100.0 + 0.2),
    }
    return pd.DataFrame(feat, index=meta.index)


def sinusoid_fit_quality(rotational: pd.DataFrame) -> pd.DataFrame:
    """Adjusted R-squared of the 15-order sinusoidal fit."""
    sinusoid_r2 = rotational['lsq_explained_energy_frac'].to_numpy()
    p_sinusoid = 2 * 15
    adj_r2 = 1 - (1 - sinusoid_r2) * (N - 1) / (N - p_sinusoid - 1)
    return pd.DataFrame({'adj_r2_sinusoid': adj_r2}, index=rotational.index)


def joint_harmonic_features(X: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    f1_all = rotational_freq(meta)
    coeffs, cond = fit_joint_multiharmonic(X, f1_all, ALL_ORDERS, chunk_size=1000)
    joint_amp1 = np.sqrt(coeffs[:, 0] ** 2 + coeffs[:, 1] ** 2)
    joint_amp2 = np.sqrt(coeffs[:, 2] ** 2 + coeffs[:, 3] ** 2)
    T64 = T.astype(np.float64)
    recon = np.zeros_like(X, dtype=np.float64)
    for i, k in enumerate(ALL_ORDERS):
        omega = 2 * np.pi * k * f1_all[:, None] * T64[None, :]
        recon += coeffs[:, 2 * i][:, None] * np.cos(omega) + coeffs[:, 2 * i + 1][:, None] * np.sin(omega)
    resid = X.astype(np.float64) - recon
    explained_joint = 1.0 - resid.var(axis=1) / (X.astype(np.float64).var(axis=1) + 1e-12)
    return pd.DataFrame({
        'joint_amp_1x': np.log1p(joint_amp1).astype(np.float32),
        'joint_amp_2x': np.log1p(joint_amp2).astype(np.float32),
        'joint_explained_energy_frac': explained_joint.astype(np.float32),
        'joint_vs_indep_cond': cond.astype(np.float32),
    }, index=meta.index)


def impulse_train_features(X: np.ndarray, meta: pd.DataFrame, bearings_df: pd.DataFrame) -> pd.DataFrame:
    f1_all = rotational_freq(meta)
    fault_freqs = _fault_freqs(meta, bearings_df, f1_all)
    band_lo, band_hi = 400.0, 1000.0
    mask = ((FREQS >= band_lo) & (FREQS <= band_hi)).astype(np.float32)
    Xf_full = np.fft.rfft(X, axis=1)
    X_bp = np.fft.irfft(Xf_full * mask[None, :], n=N, axis=1).astype(np.float32)
    env = magnitude(hilbert(X_bp, axis=1))
    env_c = (env - env.mean(axis=1, keepdims=True)).astype(np.float32)
    T64 = T.astype(np.float64)
    feat = {}
    for name, freq in fault_freqs.items():
        coeffs, cond = fit_joint_two_frequency(env_c, freq, 2 * freq)
        recon = (coeffs[:, 0][:, None] * np.cos(2 * np.pi * freq[:, None] * T64[None, :]) +
                 coeffs[:, 1][:, None] * np.sin(2 * np.pi * freq[:, None] * T64[None, :]) +
                 coeffs[:, 2][:, None] * np.cos(2 * np.pi * (2 * freq)[:, None] * T64[None, :]) +
                 coeffs[:, 3][:, None] * np.sin(2 * np.pi * (2 * freq)[:, None] * T64[None, :]))
        resid = env_c.astype(np.float64) - recon
        var_env = env_c.astype(np.float64).var(axis=1) + 1e-12
        explained = 1.0 - resid.var(axis=1) / var_env
        amp_fund = np.sqrt(coeffs[:, 0] ** 2 + coeffs[:, 1] ** 2)
        amp_2nd = np.sqrt(coeffs[:, 2] ** 2 + coeffs[:, 3] ** 2)
        feat[f'imptrain_{name}_explained_frac'] = explained.astype(np.float32)
        feat[f'imptrain_{name}_amp_fund'] = np.log1p(amp_fund).astype(np.float32)
        feat[f'imptrain_{name}_amp_ratio_2nd_fund'] = (amp_2nd / (amp_fund + 1e-9)).astype(np.float32)
        del recon, resid
    return pd.DataFrame(feat, index=meta.index)


def fine_matched_filter_features(X: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    band_lo, band_hi = 400.0, 1000.0
    mask = ((FREQS >= band_lo) & (FREQS <= band_hi)).astype(np.float32)
    Xf_full = np.fft.rfft(X, axis=1)
    X_bp = np.fft.irfft(Xf_full * mask[None, :], n=N, axis=1).astype(np.float32)
    templates_fine = [damped_oscillation_template(fr, tau, length=256) for fr in F_R_FINE for tau in TAU_FINE]
    max_match_fine = np.zeros((len(templates_fine), len(meta)), dtype=np.float32)

    def reducer(ti, out):
        max_match_fine[ti] = np.abs(out).max(axis=1)

    matched_filter_reduce(X_bp, templates_fine, reducer)
    best_match_fine = max_match_fine.max(axis=0)
    return pd.DataFrame({'mf_fine_best_match_strength': np.log1p(best_match_fine).astype(np.float32)}, index=meta.index)


def build_rotational_bearing_base(X: np.ndarray, meta: pd.DataFrame, bearings_df: pd.DataFrame,
                               severity_convention: str = "test") -> pd.DataFrame:
    """Assemble the 58 columns in training order. See `severity_features` for ``severity_convention``."""
    rotational = rotational_fit_features(X, meta)
    matched = matched_filter_features(X, meta, bearings_df)
    severity = severity_features(meta, rotational, matched, severity_convention=severity_convention)
    fit_quality = sinusoid_fit_quality(rotational)
    harmonic = joint_harmonic_features(X, meta)
    impulse = impulse_train_features(X, meta, bearings_df)
    fine_match = fine_matched_filter_features(X, meta)
    return pd.concat([rotational.reset_index(drop=True), matched.reset_index(drop=True), severity.reset_index(drop=True),
                       fit_quality.reset_index(drop=True), harmonic.reset_index(drop=True), impulse.reset_index(drop=True),
                       fine_match.reset_index(drop=True)], axis=1)
