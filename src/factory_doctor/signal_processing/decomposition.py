"""Least-squares sinusoid fits and matched filtering.

All functions operate on batches of shape (n_records, N).
"""
from __future__ import annotations

import numpy as np

from ..config import FS, N

T = (np.arange(N, dtype=np.float64) / FS).astype(np.float32)


def fit_single_frequency(X: np.ndarray, freq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact 2-term (cos, sin) least-squares fit at a per-row frequency
    `freq` (Hz, shape (n_rows,)). Returns a, b such that
    x(t) ~= a*cos(2*pi*f*t) + b*sin(2*pi*f*t) minimizes ||x - fit||^2, via
    the exact 2x2 normal equations."""
    omega = (2 * np.pi * freq.astype(np.float64))[:, None] * T[None, :].astype(np.float64)
    C = np.cos(omega).astype(np.float32)
    S = np.sin(omega).astype(np.float32)
    Caa = (C * C).sum(axis=1)
    Cbb = (S * S).sum(axis=1)
    Cab = (C * S).sum(axis=1)
    Cx = (X * C).sum(axis=1)
    Sx = (X * S).sum(axis=1)
    det = Caa * Cbb - Cab ** 2
    det = np.where(np.abs(det) < 1e-9, 1e-9, det)
    a = (Cbb * Cx - Cab * Sx) / det
    b = (Caa * Sx - Cab * Cx) / det
    return a, b


def amp_phase(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.sqrt(a ** 2 + b ** 2), np.arctan2(b, a)


def fit_joint_two_frequency(X: np.ndarray, f1: np.ndarray, f2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Joint 4-term fit [cos(f1),sin(f1),cos(f2),sin(f2)] per row, batched
    via np.linalg.solve on stacked 4x4 systems. Also returns each row's
    normal-equations condition number (identifiability diagnostic when
    f1~=f2)."""
    w1 = (2 * np.pi * f1.astype(np.float64))[:, None] * T[None, :].astype(np.float64)
    w2 = (2 * np.pi * f2.astype(np.float64))[:, None] * T[None, :].astype(np.float64)
    basis = np.stack([np.cos(w1), np.sin(w1), np.cos(w2), np.sin(w2)], axis=1).astype(np.float64)
    X64 = X.astype(np.float64)
    A = np.einsum('nij,nkj->nik', basis, basis)
    rhs = np.einsum('nij,nj->ni', basis, X64)
    cond = np.linalg.cond(A)
    scale = np.trace(A, axis1=1, axis2=2) / 4.0
    A_reg = A + np.eye(4, dtype=np.float64)[None, :, :] * (scale[:, None, None] * 1e-6 + 1e-9)
    coeffs = np.linalg.solve(A_reg, rhs)
    return coeffs, cond


def fit_joint_multiharmonic(X: np.ndarray, f1: np.ndarray, orders: list[float], chunk_size: int = 2000):
    """Joint least-squares fit of ALL `orders` simultaneously per row -- a
    (2K)x(2K) normal-equations system per row, chunked over rows to bound
    peak memory. Returns coeffs of shape (n_rows, 2K): [cos_1,sin_1,...]."""
    n = X.shape[0]
    K = len(orders)
    T64 = T.astype(np.float64)
    coeffs_out = np.zeros((n, 2 * K), dtype=np.float64)
    cond_out = np.zeros(n, dtype=np.float64)
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        Xc = X[start:end].astype(np.float64)
        f1c = f1[start:end]
        basis = np.empty((end - start, 2 * K, N), dtype=np.float64)
        for i, k in enumerate(orders):
            omega = (2 * np.pi * k * f1c)[:, None] * T64[None, :]
            basis[:, 2 * i, :] = np.cos(omega)
            basis[:, 2 * i + 1, :] = np.sin(omega)
        A = np.einsum('nij,nkj->nik', basis, basis)
        rhs = np.einsum('nij,nj->ni', basis, Xc)
        scale = np.trace(A, axis1=1, axis2=2) / (2 * K)
        A_reg = A + np.eye(2 * K, dtype=np.float64)[None, :, :] * (scale[:, None, None] * 1e-6 + 1e-9)
        cond_out[start:end] = np.linalg.cond(A)
        coeffs_out[start:end] = np.linalg.solve(A_reg, rhs)
        del basis, A, rhs
    return coeffs_out, cond_out


def refine_frequency_grid(X: np.ndarray, f_nominal: np.ndarray, pct: float = 0.5, n_grid: int = 7):
    """Bounded frequency refinement: search +-pct% of f_nominal (the
    documented RPM tachometer uncertainty) on a small grid, per row picking
    the grid frequency maximizing fit energy (a^2+b^2)."""
    grid_frac = np.linspace(-pct / 100, pct / 100, n_grid)
    best_amp2 = None
    best_freq = f_nominal.copy()
    nominal_a, nominal_b = fit_single_frequency(X, f_nominal)
    nominal_amp = np.sqrt(nominal_a ** 2 + nominal_b ** 2)
    for frac in grid_frac:
        f_try = f_nominal * (1 + frac)
        a, b = fit_single_frequency(X, f_try)
        amp2 = a ** 2 + b ** 2
        if best_amp2 is None:
            best_amp2 = amp2
            best_freq = f_try.copy()
        else:
            better = amp2 > best_amp2
            best_amp2 = np.where(better, amp2, best_amp2)
            best_freq = np.where(better, f_try, best_freq)
    return best_freq, np.sqrt(best_amp2), nominal_amp


def reconstruct(X_shape: tuple, freqs_list: list[np.ndarray], ab_list: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    recon = np.zeros(X_shape, dtype=np.float32)
    for freq, (a, b) in zip(freqs_list, ab_list):
        omega = (2 * np.pi * freq.astype(np.float64))[:, None] * T[None, :].astype(np.float64)
        recon += (a[:, None] * np.cos(omega) + b[:, None] * np.sin(omega)).astype(np.float32)
    return recon


def explained_energy_fraction(X: np.ndarray, recon: np.ndarray):
    resid = X - recon
    var_x = X.var(axis=1) + 1e-12
    var_r = resid.var(axis=1)
    return 1.0 - var_r / var_x, resid


def damped_oscillation_template(f_r: float, tau: float, length: int = 256, fs: int = FS) -> np.ndarray:
    t = np.arange(length) / fs
    return (np.exp(-t / tau) * np.sin(2 * np.pi * f_r * t)).astype(np.float32)


def matched_filter_reduce(X_bandpassed: np.ndarray, templates: list[np.ndarray], reducer) -> None:
    """FFT-based matched filtering, memory-bounded: one template's full
    (n_rows, N) matched-filter output at a time, immediately reduced via
    `reducer(template_idx, output)` and discarded."""
    n, N_ = X_bandpassed.shape
    Xf = np.fft.rfft(X_bandpassed, axis=1)
    for ti, tmpl in enumerate(templates):
        tmpl_padded = np.zeros(N_, dtype=np.float32)
        tmpl_padded[:len(tmpl)] = tmpl[::-1]
        Tf = np.fft.rfft(tmpl_padded)
        out = np.fft.irfft(Xf * Tf[None, :], n=N_, axis=1).astype(np.float32)
        reducer(ti, out)
        del out
