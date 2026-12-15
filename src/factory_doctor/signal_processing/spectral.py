"""Spectral helpers shared by the feature modules."""
from __future__ import annotations

import numpy as np

from ..config import FS, N

FREQS = np.fft.rfftfreq(N, d=1 / FS)
NYQUIST = FS / 2
HANN = np.hanning(N).astype(np.float32)
HANN_POWER = float((HANN ** 2).sum())


def magnitude(z: np.ndarray) -> np.ndarray:
    """``np.abs`` for complex arrays, with repeatable rounding.

    NumPy rounds the last bit of a complex magnitude differently when the
    output buffer is allocated directly next to the input, so identical inputs
    could give slightly different results from call to call. Writing into a
    padded buffer keeps the two apart and always selects the same code path.
    """
    pad = 64
    buffer = np.empty(z.size + 2 * pad, dtype=z.real.dtype)
    return np.abs(z, out=buffer[pad:pad + z.size].reshape(z.shape))


def hann_power_spectrum(X: np.ndarray) -> np.ndarray:
    Xw = X * HANN[None, :]
    return (magnitude(np.fft.rfft(Xw, axis=1)) ** 2) / HANN_POWER


def raw_power_spectrum(X: np.ndarray) -> np.ndarray:
    return magnitude(np.fft.rfft(X, axis=1)) ** 2


def gather_window(S: np.ndarray, center_idx: np.ndarray, radius: int) -> np.ndarray:
    n, nbins = S.shape
    offsets = np.arange(-radius, radius + 1)
    idxs = np.clip(center_idx[:, None] + offsets[None, :], 0, nbins - 1)
    return np.take_along_axis(S, idxs, axis=1)


def energy_at_freq(S: np.ndarray, freq: np.ndarray, radius: int = 2, nyquist: float = NYQUIST) -> np.ndarray:
    idx = np.clip(np.round(freq).astype(int), 0, S.shape[1] - 1)
    vals = gather_window(S, idx, radius).sum(axis=1)
    return np.where(freq > nyquist, 0.0, vals)


def local_snr(S: np.ndarray, freq: np.ndarray, peak_radius: int = 2, floor_radius: int = 12,
              eps: float = 1e-12, nyquist: float = NYQUIST) -> np.ndarray:
    idx = np.clip(np.round(freq).astype(int), 0, S.shape[1] - 1)
    offsets = np.arange(-floor_radius, floor_radius + 1)
    idxs = np.clip(idx[:, None] + offsets[None, :], 0, S.shape[1] - 1)
    vals = np.take_along_axis(S, idxs, axis=1)
    peak_mask = np.abs(offsets) <= peak_radius
    floor = np.median(vals[:, ~peak_mask], axis=1)
    peak = vals[:, peak_mask].sum(axis=1)
    snr = peak / (floor + eps)
    return np.where(freq > nyquist, 0.0, snr)


def rotational_freq(df) -> np.ndarray:
    return df.rpm.to_numpy(dtype=np.float64) / 60.0
