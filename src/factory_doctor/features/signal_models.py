"""Signal-model features: joint tone fits, bearing combs, cyclic modulation,
resonance, impact timing and shaft reconstruction.

Dependency order::

    tones -> robust, dynamics, background, resonance, impact, reconstruction
    reconstruction -> modulation, orbit
    reconstruction + comb + resonance -> joint fit

Each ``*_features`` function maps a batch of signals and metadata to a float32
frame indexed by record, working in chunks of 64 or 96 records.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import fft
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal.windows import dpss

from ..config import N
from ..signal_processing.spectral import magnitude

TIME = (np.arange(N, dtype="float32") - (N - 1) / 2) * (2 * np.pi / N)
ORDER = np.array([*range(1, 11), .5, 1.5, 2.5, 3.5, 4.5], dtype="float32")
TOTAL = len(ORDER) + 2
TONES_PENALTY = np.eye(2 * TOTAL, dtype="float32") * 0.6
TONES_GRID = np.linspace(-.006, .006, 9, dtype="float32")


# =========================================================================
# Tones: joint fit of shaft orders and mains hum, with a searched speed offset
# =========================================================================
def _tones_project(raw, speed):
    freq = np.column_stack([speed[:, None] * ORDER, np.full(len(raw), 50, dtype="float32"),
                             np.full(len(raw), 100, dtype="float32")])
    phase = freq[:, :, None] * TIME
    basis = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
    basis -= basis.mean(2, keepdims=True)
    coef = np.linalg.solve(basis @ basis.transpose(0, 2, 1) + TONES_PENALTY, basis @ raw[:, :, None])
    residual = raw - (basis.transpose(0, 2, 1) @ coef).squeeze(2)
    return coef.squeeze(2), residual


def tone_features(signal: np.ndarray, meta: pd.DataFrame) -> pd.DataFrame:
    results = []
    for start in range(0, len(meta), 96):
        rows = slice(start, start + 96)
        raw = signal[rows].astype("float32")
        raw = raw - raw.mean(1, keepdims=True)
        rpm = meta.rpm.iloc[rows].to_numpy(dtype="float32") / 60
        losses = np.column_stack([np.mean(_tones_project(raw, rpm * (1 + frac))[1] ** 2, axis=1) for frac in TONES_GRID])
        idx = losses.argmin(axis=1)
        mid_idx = idx.clip(1, len(TONES_GRID) - 2)
        row = np.arange(len(raw))
        left, mid, right = losses[row, mid_idx - 1], losses[row, mid_idx], losses[row, mid_idx + 1]
        delta = np.clip(.5 * (left - right) / (left + right - 2 * mid + 1e-12), -1, 1)
        offset = np.where(mid_idx == idx, TONES_GRID[idx] + delta * (TONES_GRID[1] - TONES_GRID[0]), TONES_GRID[idx])
        speed = rpm * (1 + offset)
        coef, residual = _tones_project(raw, speed)
        amp = np.hypot(coef[:, :TOTAL], coef[:, TOTAL:])
        phase = np.angle(coef[:, :TOTAL] + 1j * coef[:, TOTAL:])
        spectrum = magnitude(fft.rfft(residual, axis=1)) ** 2 / N
        high_noise = np.sqrt(np.median(spectrum[:, 500:950], axis=1) / np.log(2))
        lower_noise = np.sqrt(np.median(spectrum[:, 12:320], axis=1) / np.log(2))
        load = meta.load_pct.iloc[rows].to_numpy(dtype="float32") / 100
        feats = {
            "tone_speed_offset": offset, "tone_resid": residual.std(1), "tone_high_floor": high_noise,
            "tone_low_floor": lower_noise, "tone_1x_load": amp[:, 0] / (.5 + load),
            "tone_1x_floor": amp[:, 0] / (lower_noise + 1e-8), "tone_1x_high_floor": amp[:, 0] / (high_noise + 1e-8),
            "tone_1x_frac": amp[:, 0] / (raw.std(1) + 1e-8), "tone_2_to_1": amp[:, 1] / (amp[:, 0] + 1e-8),
            "tone_3_to_1": amp[:, 2] / (amp[:, 0] + 1e-8),
            "tone_high_ratio": np.linalg.norm(amp[:, 3:10], axis=1) / (amp[:, 0] + 1e-8),
            "tone_half_ratio": np.linalg.norm(amp[:, 10:15], axis=1) / (amp[:, 0] + 1e-8),
        }
        for j in range(TOTAL):
            feats[f"tone_amp_{j}"] = amp[:, j]
        for j in range(1, 6):
            invariant = phase[:, j] - ORDER[j] * phase[:, 0]
            feats[f"tone_phase_cos_{j}"] = np.cos(invariant)
            feats[f"tone_phase_sin_{j}"] = np.sin(invariant)
        results.append(pd.DataFrame(feats, dtype="float32"))
    return pd.concat(results, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Comb: bearing-rate harmonics across the resonance range
# =========================================================================
_COMB_PAD = 8192
_COMB_WINDOW = np.hanning(N).astype("float32")
_COMB_OFFSETS = np.linspace(-.025, .025, 51, dtype="float32")
_COMB_HARMONICS = np.arange(2, 65, dtype="float32")


def comb_features(signal: np.ndarray, meta: pd.DataFrame, bearings: pd.DataFrame) -> pd.DataFrame:
    orders = bearings.loc[meta.bearing_model].to_numpy(dtype="float32")
    freq = meta.rpm.to_numpy(dtype="float32")[:, None] / 60 * orders[:, :3]
    freq[:, 2] *= 2
    results = []
    for start in range(0, len(meta), 96):
        rows = slice(start, start + 96)
        raw = signal[rows].astype("float32")
        spectrum = magnitude(fft.rfft(raw * _COMB_WINDOW, n=_COMB_PAD, axis=1)) ** 2
        floor = uniform_filter1d(spectrum, 121, axis=1)
        ratio = spectrum / (floor + 1e-10)
        indices = np.arange(len(raw))
        features = {}
        for j, name in enumerate(("outer", "inner", "ball")):
            cadence = freq[rows, j, None] * (1 + _COMB_OFFSETS)
            harmonic_hz = cadence[:, :, None] * _COMB_HARMONICS
            bins = np.rint(harmonic_hz * (_COMB_PAD / N)).astype(int).clip(1, _COMB_PAD // 2)
            signal_score = ratio[indices[:, None, None], bins]
            for lo, hi in [(380, 990), (410, 650), (610, 840), (800, 990)]:
                valid = (harmonic_hz >= lo) & (harmonic_hz <= hi)
                count = valid.sum(2).clip(1)
                evidence = ((np.log1p(signal_score) - .55) * valid).sum(2) / np.sqrt(count)
                peak = evidence.argmax(1)
                key = f"comb_{name}_{lo}"
                features[key + "_max"] = evidence[indices, peak]
                features[key + "_nominal"] = evidence[:, len(_COMB_OFFSETS) // 2]
                features[key + "_fraction"] = ((signal_score[indices, peak] > 4)
                                                & valid[indices, peak]).sum(1) / count[indices, peak]
                if lo == 380:
                    features[key + "_offset"] = _COMB_OFFSETS[peak]
                    features[key + "_contrast"] = evidence[indices, peak] - np.median(evidence, axis=1)
        results.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(results, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Cyclic: envelope modulation at bearing rates in five resonance bands.
# Harmonics above a band's width fall where the envelope has no energy, so those
# values are ratios of rounding noise. They are kept because the models use them.
# =========================================================================
_CYC_PAD = 8192
_CYC_WINDOW = np.hanning(N).astype("float32")
_CYC_BANDS = [(400, 1000), (430, 620), (550, 750), (680, 880), (810, 1000)]
_CYC_FREQ = fft.fftfreq(N, 1 / N)


def cyclic_features(signal: np.ndarray, meta: pd.DataFrame, bearings: pd.DataFrame) -> pd.DataFrame:
    geometry = bearings.loc[meta.bearing_model].to_numpy(dtype="float32")
    shaft = meta.rpm.to_numpy(dtype="float32") / 60
    names = ["outer", "inner", "ball"]
    freq = shaft[:, None] * geometry[:, :3] * np.array([1, 1, 2], dtype="float32")
    modulation = shaft[:, None] * np.column_stack([np.ones(len(shaft)), np.ones(len(shaft)), geometry[:, 3]])
    result = []
    for start in range(0, len(meta), 96):
        rows = slice(start, start + 96)
        raw = signal[rows].astype("float32")
        spectrum = fft.fft(raw, axis=1)
        features = {}
        for lo, hi in _CYC_BANDS:
            band = (_CYC_FREQ >= lo) & (_CYC_FREQ <= hi)
            analytic = 2 * fft.ifft(spectrum * band, axis=1)
            energy = magnitude(analytic) ** 2
            mean = energy.mean(1)
            centered = energy - mean[:, None]
            power = magnitude(fft.rfft(centered * _CYC_WINDOW, n=_CYC_PAD, axis=1)) ** 2
            floor = uniform_filter1d(power, 145, axis=1)
            ix = np.arange(len(raw))[:, None, None]
            offsets = np.linspace(-.012, .012, 9, dtype="float32")
            for j, name in enumerate(names):
                base = freq[rows, j, None] * (1 + offsets)
                h = base[:, :, None] * np.arange(1, 5)
                bins = np.rint(h * _CYC_PAD / N).astype(int).clip(1, _CYC_PAD // 2)
                snr = power[ix, bins] / (floor[ix, bins] + 1e-12)
                score = np.log1p(snr) @ np.array([1, .7, .45, .25])
                best = score.argmax(1)
                row = np.arange(len(raw))
                side_freq = base[row, best, None] + modulation[rows, j, None] * np.array([-1, 1])
                side = np.rint(side_freq * _CYC_PAD / N).astype(int).clip(1, _CYC_PAD // 2)
                side_snr = power[row[:, None], side] / (floor[row[:, None], side] + 1e-12)
                key = f"cyc_{lo}_{name}"
                features[key + "_comb"] = score[row, best]
                features[key + "_line"] = snr[row, best, 0]
                features[key + "_strength"] = power[row, bins[row, best, 0]] / ((mean * _CYC_WINDOW.sum()) ** 2 + 1e-12)
                features[key + "_side"] = np.sqrt(side_snr.prod(1))
            features[f"cyc_{lo}_power"] = np.log(mean + 1e-12)
            features[f"cyc_{lo}_burst"] = np.quantile(energy, .99, axis=1) / (np.median(energy, axis=1) + 1e-12)
        result.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(result, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Robust: outlier-resistant shaft fit and phase-locked waveform shape
# =========================================================================
_ROB_EVAL = np.arange(256, dtype="float32") * (4 * np.pi / 256)
_ROB_PHASE = ORDER[:, None] * _ROB_EVAL[None, :]
_ROB_SHAFT_BASIS = np.concatenate([np.cos(_ROB_PHASE), np.sin(_ROB_PHASE)])


def robust_features(signal: np.ndarray, meta: pd.DataFrame, tones: pd.DataFrame) -> pd.DataFrame:
    output = []
    for start in range(0, len(meta), 96):
        rows = slice(start, start + 96)
        raw = signal[rows].astype("float32")
        raw = raw - raw.mean(1, keepdims=True)
        rpm = meta.rpm.iloc[rows].to_numpy(dtype="float32") / 60
        refined = rpm * (1 + tones.tone_speed_offset.iloc[rows].to_numpy())
        freqs = np.column_stack([refined[:, None] * ORDER, np.full(len(raw), 50, "float32"),
                                  np.full(len(raw), 100, "float32")])
        phase = freqs[:, :, None] * TIME[None, None, :]
        design = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
        design -= design.mean(2, keepdims=True)
        transposed = design.transpose(0, 2, 1)
        residual = raw
        w_design = design
        for iteration in range(4):
            coef = np.linalg.solve(w_design @ transposed + TONES_PENALTY, w_design @ raw[:, :, None]).squeeze(2)
            residual = raw - (transposed @ coef[:, :, None]).squeeze(2)
            if iteration < 3:
                sigma = np.median(abs(residual - np.median(residual, axis=1, keepdims=True)), axis=1) * 1.4826
                weight = np.minimum(1, 2.5 * sigma[:, None] / (abs(residual) + 1e-8))
                w_design = design * weight[:, None, :]
        amp = np.hypot(coef[:, :TOTAL], coef[:, TOTAL:])
        order_coef = np.column_stack([coef[:, :len(ORDER)], coef[:, TOTAL:TOTAL + len(ORDER)]])
        cycle = order_coef @ _ROB_SHAFT_BASIS
        deviation = abs(residual)
        plus, minus = cycle.max(1), -cycle.min(1)
        rms = np.sqrt(np.mean(cycle ** 2, axis=1))
        asymmetry = np.abs(plus - minus) / (plus + minus + 1e-8)
        features = {"rob_shape_asymmetry": asymmetry, "rob_shape_crest": abs(cycle).max(1) / (rms + 1e-8),
                    "rob_shape_flat": (abs(cycle) > .95 * abs(cycle).max(1, keepdims=True)).mean(1),
                    "rob_shape_odd": abs(cycle[:, :128] - cycle[:, 128:]).mean(1) / (rms + 1e-8),
                    "rob_shape_grad": abs(np.diff(cycle, axis=1)).max(1) / (rms + 1e-8),
                    "rob_resid_rms": residual.std(1),
                    "rob_resid_tail": np.quantile(deviation, .995, axis=1) / (np.median(deviation, axis=1) + 1e-8)}
        for j in range(len(ORDER)):
            features[f"rob_amp_{j}"] = amp[:, j]
            features[f"rob_amp_change_{j}"] = amp[:, j] / (tones[f"tone_amp_{j}"].iloc[rows].to_numpy() + 1e-6)
        angle = np.angle(coef[:, :TOTAL] + 1j * coef[:, TOTAL:])
        for j in range(1, 10):
            delta = angle[:, j] - ORDER[j] * angle[:, 0]
            features[f"rob_phase_cos_{j+1}"] = np.cos(delta)
            features[f"rob_phase_sin_{j+1}"] = np.sin(delta)
        for j in range(2, 10):
            delta = angle[:, j] - angle[:, j - 1] - angle[:, 0]
            features[f"rob_phase_triplet_cos_{j+1}"] = np.cos(delta)
            features[f"rob_phase_triplet_sin_{j+1}"] = np.sin(delta)
        output.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(output, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Dynamics: short-window stability of the first five shaft orders
# =========================================================================
_DYN_WINDOW = 512
_DYN_STARTS = np.arange(0, N - _DYN_WINDOW + 1, 256)
_DYN_T = (np.arange(N, dtype="float32") - (N - 1) / 2) * (2 * np.pi / N)
_DYN_TAPER = np.sqrt(np.hanning(_DYN_WINDOW).astype("float32"))


def dynamics_features(signal: np.ndarray, meta: pd.DataFrame, tones: pd.DataFrame) -> pd.DataFrame:
    outputs = []
    for start in range(0, len(meta), 96):
        rows = slice(start, start + 96)
        raw = signal[rows].astype("float32")
        raw = raw - raw.mean(1, keepdims=True)
        rpm = meta.rpm.iloc[rows].to_numpy(dtype="float32") / 60
        speed = rpm * (1 + tones.tone_speed_offset.iloc[rows].to_numpy())
        coef, residual = _tones_project(raw, speed)
        phase = speed[:, None, None] * ORDER[None, :5, None] * _DYN_T
        waves = np.cos(phase) + 1j * np.sin(phase)
        local = np.stack([np.sum(residual[:, None, s:s + _DYN_WINDOW] *
                                  waves[:, :, s:s + _DYN_WINDOW] * _DYN_TAPER ** 2, axis=2)
                           * (2 / np.sum(_DYN_TAPER ** 2)) for s in _DYN_STARTS], axis=2)
        global_amp = coef[:, :5] + 1j * coef[:, TOTAL:TOTAL + 5]
        track = local + global_amp[:, :, None]
        features = {}
        for j in range(5):
            amp = magnitude(track[:, j])
            matched = track[:, j] * np.conj(global_amp[:, j, None])
            rotation = np.angle(track[:, j, 1:] * np.conj(track[:, j, :-1]))
            key = f"dyn_{j+1}"
            features[key + "_amp_cv"] = amp.std(1) / (amp.mean(1) + 1e-8)
            features[key + "_phase_spread"] = (matched.imag / (magnitude(matched) + 1e-8)).std(1)
            features[key + "_phase_drift"] = rotation.mean(1)
            features[key + "_step_variation"] = rotation.std(1)
            features[key + "_min_ratio"] = amp.min(1) / (amp.max(1) + 1e-8)
            features[key + "_mod_abs"] = magnitude(local[:, j]).mean(1)
        block_rms = np.sqrt(np.mean(residual.reshape(-1, 16, 128) ** 2, axis=2))
        features["dyn_resid_peak_median"] = block_rms.max(1) / (np.median(block_rms, axis=1) + 1e-8)
        features["dyn_resid_cv"] = block_rms.std(1) / (block_rms.mean(1) + 1e-8)
        outputs.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(outputs, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Background: noise floor after removing the fitted tones
# =========================================================================
_BG_WINDOW = np.hanning(N).astype("float32")
_BG_BANDS = [(8, 24), (24, 50), (50, 90), (90, 150), (150, 260), (260, 400),
             (400, 520), (520, 670), (670, 820), (820, 980)]


def background_features(signal: np.ndarray, meta: pd.DataFrame, tones: pd.DataFrame) -> pd.DataFrame:
    output = []
    for start in range(0, len(meta), 96):
        rows = slice(start, start + 96)
        raw = signal[rows].astype("float32")
        raw = raw - raw.mean(1, keepdims=True)
        rpm = meta.rpm.iloc[rows].to_numpy(dtype="float32") / 60
        refined = rpm * (1 + tones.tone_speed_offset.iloc[rows].to_numpy())
        _, residual = _tones_project(raw, refined)
        psd = magnitude(fft.rfft(residual * _BG_WINDOW, axis=1)) ** 2 / np.sum(_BG_WINDOW ** 2)
        floor = median_filter(psd, size=(1, 21), mode="reflect") / np.log(2)
        energy = np.column_stack([np.median(floor[:, a:b], axis=1) for a, b in _BG_BANDS])
        feats = {f"bg_floor_{a}": np.log(energy[:, i] + 1e-10) for i, (a, b) in enumerate(_BG_BANDS)}
        feats["bg_low_slope"] = np.log(energy[:, 0] + 1e-10) - np.log(energy[:, 4] + 1e-10)
        feats["bg_high_slope"] = np.log(energy[:, 6] + 1e-10) - np.log(energy[:, 9] + 1e-10)
        whitened = fft.irfft(fft.rfft(residual, axis=1) / np.sqrt(floor + 1e-10), n=N, axis=1)
        w2 = whitened ** 2
        feats["bg_white_kurtosis"] = (w2 ** 2).mean(1) / (w2.mean(1) ** 2 + 1e-10)
        feats["bg_white_max"] = abs(whitened).max(1) / (np.sqrt(w2.mean(1)) + 1e-10)
        for j in range(5):
            nearest = np.rint(refined * ORDER[j]).astype(int).clip(1, N // 2)
            signal_amp = tones[f"tone_amp_{j}"].iloc[rows].to_numpy()
            feats[f"bg_tone_snr_{j+1}"] = np.log(signal_amp ** 2 + 1e-10) - np.log(floor[np.arange(len(raw)), nearest] + 1e-10)
        output.append(pd.DataFrame(feats, dtype="float32"))
    return pd.concat(output, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Resonance: Lorentzian peak fit in the 365-1000 Hz range
# =========================================================================
_RES_F = np.arange(N // 2 + 1, dtype="float32")
_RES_TAPERS = dpss(N, NW=2.5, Kmax=4).astype("float32")
_RES_CENTERS = np.arange(465, 951, 15, dtype="float32")
_RES_WIDTHS = np.array([9, 17, 30, 52, 80], dtype="float32")
_RES_GRID = np.array(np.meshgrid(_RES_CENTERS, _RES_WIDTHS)).reshape(2, -1)
_RES_TEMPLATES = 1 / (1 + ((_RES_F[:, None] - _RES_GRID[0]) / _RES_GRID[1]) ** 2)
_RES_SUPPORT = (_RES_F >= 365) & (_RES_F <= 1000)
_RES_BASE = np.column_stack([np.ones(len(_RES_F)), np.log((_RES_F + 100) / 100),
                              np.log((_RES_F + 100) / 100) ** 2, np.log((_RES_F + 100) / 100) ** 3]).astype("float32")


def _resonance_spectrum_features(raw, shaft):
    _, r = _tones_project(raw - raw.mean(1, keepdims=True), shaft)
    spec = fft.rfft(r[:, None, :] * _RES_TAPERS[None, :, :], axis=2)
    power = (magnitude(spec) ** 2).mean(1)
    smooth = uniform_filter1d(power, 11, axis=1)
    distance = abs(_RES_F[None, :] - np.rint(_RES_F[None, :] / shaft[:, None]) * shaft[:, None])
    weights = np.where(distance < 1.6, .25, 1).astype("float32")
    outside = (_RES_F < 390) | (_RES_F > 990)
    weights *= np.where((_RES_F >= 230) & (_RES_F < 1020), np.where(outside, 1, .28), 0)
    design_mat = _RES_BASE
    logp = np.log(smooth + 1e-10)
    coef = None
    for _ in range(3):
        wdesign = design_mat.T[None, :, :] * weights[:, None, :]
        coef = np.linalg.solve(wdesign @ design_mat + .0005 * np.eye(4, dtype="float32"), wdesign @ logp[:, :, None]).squeeze(2)
        residual = logp - coef @ design_mat.T
        weights = weights * np.where(residual > .85, .45, 1)
    bg = np.exp(coef @ design_mat.T)
    normalized = (smooth / (bg + 1e-10)).clip(0, 40)
    v = _RES_TEMPLATES[_RES_SUPPORT].astype("float32")
    v = v - v.mean(0)
    norm = np.linalg.norm(v, axis=0)
    contrast = (normalized[:, _RES_SUPPORT] - 1) @ (v / (norm + 1e-10))
    best = contrast.argmax(1)
    rows = np.arange(len(raw))
    top = contrast[rows, best]
    fitted = v[:, best].T
    fitted_norm = (fitted ** 2).sum(1)
    amp = np.sum(fitted * (normalized[:, _RES_SUPPORT] - 1), axis=1) / (fitted_norm + 1e-10)
    shape = np.maximum(_RES_TEMPLATES[:, best].T, 0)
    excess = np.maximum(normalized - 1, 0)
    concentration = (excess * shape).sum(1) / (excess.sum(1) + 1e-10)
    inside = abs(_RES_F[None, :] - _RES_GRID[0, best, None]) < _RES_GRID[1, best, None]
    consistency = np.median((magnitude(spec) ** 2 / (bg[:, None, :] + 1e-10)) * inside[:, None, :], axis=1).sum(1) / (
        inside.sum(1) + 1)
    return {"res_shape_strength": top, "res_fr": _RES_GRID[0, best], "res_width": _RES_GRID[1, best],
            "res_amplitude_excess": amp, "res_concentration": concentration, "res_stability": consistency,
            "res_bg_slope": coef[:, 1], "res_bg_700": bg[:, 700], "res_excess_400_950": excess[:, 400:950].mean(1),
            "res_high_vs_baseline": normalized[:, 400:1000].mean(1), "res_low_vs_baseline": normalized[:, 250:380].mean(1)}


def resonance_features(signal: np.ndarray, meta: pd.DataFrame, tones: pd.DataFrame) -> pd.DataFrame:
    shaft = meta.rpm.to_numpy(dtype="float32") / 60 * (1 + tones.tone_speed_offset.to_numpy())
    chunks = []
    for i in range(0, len(meta), 96):
        s = slice(i, i + 96)
        chunks.append(pd.DataFrame(_resonance_spectrum_features(signal[s].astype("float32"), shaft[s]), dtype="float32"))
    return pd.concat(chunks, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Impact: timing and repeatability of periodic bearing impacts
# =========================================================================
_IMP_FREQ = fft.fftfreq(N, 1 / N)
_IMP_WINDOW = np.hanning(N).astype("float32")
_IMP_T = np.arange(N, dtype="float32") / N
_IMP_BANDS = ((390, 1000), (410, 615), (530, 745), (650, 865), (780, 1005))
_IMP_OFF = np.r_[np.linspace(-.036, .036, 17), 0].astype("float32")
_IMP_N_PHASE = 32
_IMP_PAD = 8192


def _imp_band_weights(lo, hi):
    return (2 * np.minimum(np.clip((_IMP_FREQ - lo) / 35, 0, 1), np.clip((hi - _IMP_FREQ) / 35, 0, 1))).astype("float32")


_IMP_FILTERS = np.stack([_imp_band_weights(*band) for band in _IMP_BANDS])


def _imp_gather(values, frequency):
    bins = np.clip(np.rint(frequency * _IMP_PAD / N).astype("int32"), 0, _IMP_PAD // 2)
    return values[np.arange(len(values))[:, None, None], bins]


def _imp_innovation(raw):
    spec = fft.fft(raw, axis=1)
    p = magnitude(fft.rfft(raw * _IMP_WINDOW, axis=1)) ** 2
    floor = median_filter(p, size=(1, 35), mode="reflect")
    scale = np.median(floor[:, 400:1000], axis=1, keepdims=True)
    whitener = np.sqrt((scale + 1e-8) / (floor + .30 * scale + 1e-8)).clip(.15, 2.0)
    full = np.concatenate((whitener, whitener[:, -2:0:-1]), axis=1)
    analytic = fft.ifft((spec * full)[:, None, :] * _IMP_FILTERS[None, :, :], axis=2)
    strength = magnitude(analytic) ** 2
    central = strength[:, :, 32:-32]
    scale = np.median(central, axis=2, keepdims=True) + 1e-8
    norm = np.log1p(strength / scale)
    norm[:, :, :32] = 0
    norm[:, :, -32:] = 0
    return norm


def _imp_hypothesis(e, rate, modulation):
    score = magnitude(fft.rfft((e - e.mean(1, keepdims=True)) * _IMP_WINDOW, n=_IMP_PAD, axis=1)) ** 2
    cadence = rate[:, None] * (1 + _IMP_OFF)
    harmonics = cadence[:, :, None] * np.arange(1, 5, dtype="float32")
    center = _imp_gather(score, harmonics)
    flank = (_imp_gather(score, harmonics - 3) + _imp_gather(score, harmonics + 3)) / 2
    observable = (harmonics < .49 * N)
    contrast = (np.log1p(center / (flank + np.median(score, axis=1)[:, None, None] + 1e-8)) * observable)
    evidence = contrast @ np.array([1, .65, .40, .25], dtype="float32")
    ix = evidence.argmax(1)
    row = np.arange(len(e))
    chosen = cadence[row, ix]
    sides = np.maximum(chosen[:, None, None] + modulation[:, None, None] * np.array([[[-1, 1]]]), 0)
    side_power = _imp_gather(score, sides)[:, 0]
    side_support = np.sqrt(side_power.prod(1)) / (center[row, ix, 0] + np.median(score, axis=1) + 1e-8)
    return evidence[row, ix], chosen, side_support


def _imp_phase_profile(values, phase, mask):
    row = (np.arange(len(values)) * _IMP_N_PHASE)[:, None]
    bins = (phase * _IMP_N_PHASE).astype("int32").clip(0, _IMP_N_PHASE - 1) + row
    numerator = np.bincount(bins.ravel(), weights=(values * mask).ravel(), minlength=len(values) * _IMP_N_PHASE)
    counts = np.bincount(bins.ravel(), weights=mask.ravel(), minlength=len(values) * _IMP_N_PHASE)
    return (numerator / np.maximum(counts, 1)).reshape(-1, _IMP_N_PHASE)


def _imp_validate_phase(e, rates):
    phase = np.mod(rates[:, None] * _IMP_T, 1)
    half = (np.arange(N) < N // 2)
    segments = []
    for mask in (half, ~half):
        mask = np.broadcast_to(mask, (len(e), N))
        p = _imp_phase_profile(e, phase, mask)
        smooth = .5 * p + .25 * (np.roll(p, 1, 1) + np.roll(p, -1, 1))
        z = (smooth - smooth.mean(1, keepdims=True)) / (smooth.std(1, keepdims=True) + 1e-8)
        segments.append(z)
    a, b = segments
    row = np.arange(len(e))
    repeat = (a[row, b.argmax(1)] + b[row, a.argmax(1)]) / 2
    consistency = (a * b).mean(1)
    return repeat, consistency


def _imp_recurrence(values, rates):
    derivative = np.diff(values, axis=1, prepend=values[:, :1])
    derivative = derivative * _IMP_WINDOW
    power = magnitude(fft.rfft(derivative, n=2 * N, axis=1)) ** 2
    ac = fft.irfft(power, n=2 * N, axis=1)
    ac = ac / (ac[:, :1] + 1e-8)
    row = np.arange(len(values))[:, None, None]
    lag = (N / rates[:, None]) * np.array([1, 2, 3], dtype="float32")
    center = np.rint(lag).astype(int)[:, :, None]
    window = np.clip(center + np.arange(-1, 2), 1, N // 2)
    flank = np.clip(center + np.array([-4, -3, 3, 4]), 1, N // 2)
    direct = ac[row, window].max(2)
    null = ac[row, flank].mean(2)
    return (direct - null) @ np.array([1, .65, .45], dtype="float32"), direct.min(1)


def impact_features(signal: np.ndarray, meta: pd.DataFrame, tones: pd.DataFrame, geometry_df: pd.DataFrame) -> pd.DataFrame:
    bases = geometry_df.loc[meta.bearing_model].to_numpy(dtype="float32")
    out = []
    for start in range(0, len(meta), 64):
        sl = slice(start, start + 64)
        raw = signal[sl].astype("float32")
        shaft = meta.rpm.iloc[sl].to_numpy(dtype="float32") / 60 * (1 + tones.tone_speed_offset.iloc[sl].to_numpy())
        e = _imp_innovation(raw)
        features = {}
        for j, kind in enumerate(("outer", "inner", "ball")):
            rate = shaft * bases[sl, j] * (2 if j == 2 else 1)
            modulation = shaft * (bases[sl, 3] if j == 2 else 1)
            results = [_imp_hypothesis(e[:, k], rate, modulation) for k in range(e.shape[1])]
            evidence, cadence, sides = [np.column_stack([r[i] for r in results]) for i in range(3)]
            winner = evidence[:, 1:].argmax(1) + 1
            ix = np.arange(len(raw))
            chosen = cadence[ix, winner]
            adaptive = e[ix, winner]
            repeat, phase_agreement = _imp_validate_phase(adaptive, chosen)
            wide_repeat, wide_agreement = _imp_validate_phase(e[:, 0], chosen)
            repeat_lags, repeat_min = _imp_recurrence(adaptive, chosen)
            wide_lags, _ = _imp_recurrence(e[:, 0], chosen)
            features.update({
                f"imp_{kind}_score_max": evidence[ix, winner], f"imp_{kind}_score_wide": evidence[:, 0],
                f"imp_{kind}_score_second": np.sort(evidence[:, 1:], axis=1)[:, -2],
                f"imp_{kind}_cadence_offset": chosen / rate - 1,
                f"imp_{kind}_agreement": (abs(cadence[:, 1:] - chosen[:, None]) < .9).sum(1),
                f"imp_{kind}_band_sideband": sides[ix, winner], f"imp_{kind}_ring_band": winner,
                f"imp_{kind}_repeat": repeat, f"imp_{kind}_phase_agreement": phase_agreement,
                f"imp_{kind}_wide_repeat": wide_repeat, f"imp_{kind}_wide_agreement": wide_agreement,
                f"imp_{kind}_repeat_lags": repeat_lags, f"imp_{kind}_repeat_min": repeat_min,
                f"imp_{kind}_wide_lags": wide_lags,
            })
        out.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(out, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Reconstruction: robust shaft and mains fit that also estimates speed drift
# =========================================================================
_REC_T = (np.arange(N, dtype="float32") - (N - 1) / 2) / N
_REC_ORDER = np.r_[np.arange(1, 11), np.arange(.5, 5, 1)].astype("float32")
_REC_MAINS = np.array([50, 100], dtype="float32")
K = len(_REC_ORDER) + len(_REC_MAINS)
_REC_WINDOW = np.hanning(N).astype("float32")
_REC_RIDGE = np.eye(2 * K, dtype="float32") * .35


def design(f, drift):
    rotational_phase = (f[:, None] * _REC_T + .5 * drift[:, None] * _REC_T * _REC_T)[:, None, :] * _REC_ORDER[:, None]
    mains_phase = np.broadcast_to(_REC_MAINS[:, None] * _REC_T, (len(f), len(_REC_MAINS), N))
    phase = (2 * np.pi) * np.concatenate((rotational_phase, mains_phase), axis=1)
    cos, sin = np.cos(phase), np.sin(phase)
    basis = np.concatenate((cos, sin), axis=1)
    basis = basis - basis.mean(2, keepdims=True)
    return basis, cos[:, :len(_REC_ORDER)], sin[:, :len(_REC_ORDER)]


def _rec_whitening(values, weight):
    return fft.irfft(fft.rfft(values, axis=-1) * weight, n=N, axis=-1)


def _rec_solve(y, f, drift, whitening_weight, weights, jac=False):
    a, cos, sin = design(f, drift)
    aw = _rec_whitening(a, whitening_weight[:, None, :])
    weighted = aw * weights[:, None, :]
    coef = np.linalg.solve(weighted @ aw.transpose(0, 2, 1) + _REC_RIDGE, weighted @ y[:, :, None])
    residual = y - (aw.transpose(0, 2, 1) @ coef).squeeze(2)
    if not jac:
        return coef.squeeze(2), (a.transpose(0, 2, 1) @ coef).squeeze(2), residual
    c = coef[:, :len(_REC_ORDER), 0, None]
    s = coef[:, K:K + len(_REC_ORDER), 0, None]
    d = (2 * np.pi) * ((s * cos - c * sin) * _REC_ORDER[:, None]).sum(1)
    d = np.stack((d * _REC_T, .5 * d * _REC_T * _REC_T), axis=1)
    d = d - d.mean(2, keepdims=True)
    d = _rec_whitening(d, whitening_weight[:, None, :])
    adjustment = np.linalg.solve(weighted @ aw.transpose(0, 2, 1) + _REC_RIDGE, weighted @ d.transpose(0, 2, 1))
    d = d - (aw.transpose(0, 2, 1) @ adjustment).transpose(0, 2, 1)
    dw = d * weights[:, None, :]
    gram = dw @ d.transpose(0, 2, 1)
    rhs = dw @ residual[:, :, None]
    step = np.linalg.solve(gram + np.eye(2, dtype="float32") * .005, rhs).squeeze(2)
    return step, gram, residual


def _rec_energy(x, weights):
    return np.mean(weights * x * x, axis=1)


def _reconstruct_fit(raw, rpm, initial):
    x = raw.astype("float32")
    x = x - x.mean(1, keepdims=True)
    f = initial.copy()
    drift = np.zeros_like(f)
    one = np.ones((len(x), 1025), dtype="float32")
    flat = np.ones_like(x)
    _, original, _ = _rec_solve(x, f, drift, one, flat)
    residual = x - original
    power = magnitude(fft.rfft(residual * _REC_WINDOW, axis=1)) ** 2
    floor = median_filter(power, size=(1, 31), mode="reflect")
    scale = np.median(floor[:, 10:800], axis=1, keepdims=True)
    whitening_weight = np.sqrt((scale + 1e-10) / (floor + .2 * scale + 1e-10)).clip(.30, 2.2)
    white = _rec_whitening(x, whitening_weight)
    weights = flat
    _, _, initial_res = _rec_solve(white, f, drift, whitening_weight, weights)
    low, high = rpm * (1 - .008), rpm * (1 + .008)
    for iteration in range(5):
        step, _, residual = _rec_solve(white, f, drift, whitening_weight, weights, jac=True)
        loss = _rec_energy(residual, weights)
        df = step[:, 0].clip(-.18, .18)
        dd = step[:, 1].clip(-.55, .55)
        improved = np.zeros(len(x), dtype=bool)
        for rate in (1, .4):
            candidate_f = (f + rate * df).clip(low, high)
            candidate_d = (drift + rate * dd).clip(-1.1, 1.1)
            _, _, trial = _rec_solve(white, candidate_f, candidate_d, whitening_weight, weights)
            accept = (_rec_energy(trial, weights) < loss) & ~improved
            f = np.where(accept, candidate_f, f)
            drift = np.where(accept, candidate_d, drift)
            improved |= accept
        if iteration in (1, 3):
            _, _, res = _rec_solve(white, f, drift, whitening_weight, weights)
            sigma = np.median(abs(res), axis=1, keepdims=True) * 1.4826
            weights = np.minimum(1, 2.4 * sigma / (abs(res) + 1e-10))
    coef, reconstruction, residual_w = _rec_solve(white, f, drift, whitening_weight, weights)
    _, gram, _ = _rec_solve(white, f, drift, whitening_weight, weights, jac=True)
    uncertainty = np.sqrt(_rec_energy(residual_w, weights) / (gram[:, 0, 0] + 1e-10))
    return coef, reconstruction, f, drift, uncertainty, initial_res, residual_w


def reconstruction_features(signal: np.ndarray, meta: pd.DataFrame, seed_tones: pd.DataFrame) -> pd.DataFrame:
    chunks = []
    BATCH = 64
    for i in range(0, len(meta), BATCH):
        sl = slice(i, i + BATCH)
        raw = signal[sl].astype("float32")
        raw = raw - raw.mean(1, keepdims=True)
        rpm = meta.rpm.iloc[sl].to_numpy(dtype="float32") / 60
        initial = rpm * (1 + seed_tones.tone_speed_offset.iloc[sl].to_numpy())
        coef, reconstruction, f, drift, unc, initial_res, res_w = _reconstruct_fit(raw, rpm, initial)
        r = raw - reconstruction
        amp = np.hypot(coef[:, :K], coef[:, K:])
        phase = np.angle(coef[:, :K] + 1j * coef[:, K:])
        spectrum = magnitude(fft.rfft(r * _REC_WINDOW, axis=1)) ** 2 / np.sum(_REC_WINDOW ** 2)
        floor = np.median(spectrum[:, 15:300], axis=1)
        features = {"jr_f_shift": f - rpm, "jr_f_delta": f - initial, "jr_drift": drift, "jr_f_se": unc,
                    "jr_residual": r.std(1), "jr_white_gain": 1 - np.mean(res_w ** 2, 1) / (np.mean(initial_res ** 2, 1) + 1e-10),
                    "jr_1x_floor": amp[:, 0] / np.sqrt(floor + 1e-10), "jr_1x_fraction": amp[:, 0] / (raw.std(1) + 1e-10),
                    "jr_1x_factor": amp[:, 0] / (seed_tones.tone_amp_0.iloc[sl].to_numpy() + 1e-6)}
        for j in range(K):
            features[f"jr_amp_{j}"] = amp[:, j]
        for j in range(1, 10):
            delta = phase[:, j] - _REC_ORDER[j] * phase[:, 0]
            features[f"jr_cos_{j}"] = np.cos(delta)
            features[f"jr_sin_{j}"] = np.sin(delta)
        for j, (a, b) in enumerate(((15, 45), (45, 120), (120, 300), (300, 495), (495, 750), (750, 1000))):
            features[f"jr_bg_{j}"] = np.log(np.median(spectrum[:, a:b], 1) + 1e-10)
        chunks.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(chunks, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Modulation: amplitude and phase modulation of individual harmonics
# =========================================================================
_MOD_J = 5
# Smaller than the 1e-8 used for the ratios below; both values match training.
_MOD_EPS = 1e-10


def modulation_features(signal: np.ndarray, meta: pd.DataFrame, tone: pd.DataFrame) -> pd.DataFrame:
    chunks = []
    for i in range(0, len(meta), 96):
        rows = slice(i, i + 96)
        raw = signal[rows].astype("float32")
        raw = raw - raw.mean(1, keepdims=True)
        rpm = meta.rpm.iloc[rows].to_numpy(dtype="float32") / 60
        f = rpm + tone.jr_f_shift.iloc[rows].to_numpy()
        d = tone.jr_drift.iloc[rows].to_numpy()
        base, cos, sin = design(f, d)
        harmonics = np.concatenate([cos[:, :_MOD_J], sin[:, :_MOD_J]], axis=1)
        first = harmonics * _REC_T * 3.46
        second = harmonics * (_REC_T * _REC_T - 1 / 12) * 13.4
        basis = np.concatenate([base, first, second], axis=1)
        basis = basis - basis.mean(2, keepdims=True)
        penalty = np.diag(np.r_[np.full(2 * K, .45), np.full(2 * _MOD_J, 3.0), np.full(2 * _MOD_J, 5.0)]).astype("float32")
        bb = basis @ basis.transpose(0, 2, 1) + penalty
        ordinary = np.linalg.solve(bb[:, :2 * K, :2 * K], base @ raw[:, :, None])
        original = base.transpose(0, 2, 1) @ ordinary
        coef = np.linalg.solve(bb, basis @ raw[:, :, None]).squeeze(2)
        reconstruction = (basis.transpose(0, 2, 1) @ coef[:, :, None]).squeeze(2)
        residual = raw - reconstruction
        noise = np.sqrt(np.median(magnitude(fft.rfft(residual * _REC_WINDOW, axis=1))[:, 15:280] ** 2, axis=1) /
                         (np.sum(_REC_WINDOW ** 2) * np.log(2)) + _MOD_EPS)
        base_coef = coef[:, :_MOD_J] + 1j * coef[:, K:K + _MOD_J]
        amplitude = magnitude(base_coef)
        linear = coef[:, 2 * K:2 * K + _MOD_J] + 1j * coef[:, 2 * K + _MOD_J:2 * K + 2 * _MOD_J]
        curved = coef[:, 2 * K + 2 * _MOD_J:2 * K + 3 * _MOD_J] + 1j * coef[:, 2 * K + 3 * _MOD_J:2 * K + 4 * _MOD_J]
        rlin = (linear * np.conj(base_coef)) / (amplitude ** 2 + 1e-8)
        rcurve = (curved * np.conj(base_coef)) / (amplitude ** 2 + 1e-8)
        features = {"beat_gain": 1 - residual.var(1) / ((raw - original.squeeze(2)).var(1) + _MOD_EPS),
                    "beat_residual_floor": noise}
        ordinary_amp = np.hypot(ordinary[:, :_MOD_J, 0], ordinary[:, K:K + _MOD_J, 0])
        for j in range(_MOD_J):
            robust = tone[f"jr_amp_{j}"].iloc[rows].to_numpy()
            features.update({
                f"beat_ordinary_amp_{j}": ordinary_amp[:, j],
                f"beat_robust_change_{j}": (robust - ordinary_amp[:, j]) / (ordinary_amp[:, j] + .001),
                f"beat_amp_{j}_linear": np.clip(rlin[:, j].real, -10, 10),
                f"beat_phase_{j}_linear": np.clip(rlin[:, j].imag, -10, 10),
                f"beat_amp_{j}_curve": np.clip(rcurve[:, j].real, -10, 10),
                f"beat_phase_{j}_curve": np.clip(rcurve[:, j].imag, -10, 10),
                f"beat_snr_{j}_linear": magnitude(linear[:, j]) / (noise + _MOD_EPS),
                f"beat_snr_{j}_curve": magnitude(curved[:, j]) / (noise + _MOD_EPS),
            })
        chunks.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(chunks, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Orbit: median waveform shape over two shaft revolutions
# =========================================================================
_ORB_WIDTH = 128
_ORB_ANGLE = np.arange(_ORB_WIDTH, dtype="float32") * 2 / _ORB_WIDTH
_ORB_OLD_BASIS = np.eye(2 * K, dtype="float32") * .6


def orbit_features(signal: np.ndarray, meta: pd.DataFrame, tone: pd.DataFrame) -> pd.DataFrame:
    chunks = []
    for i in range(0, len(meta), 96):
        sl = slice(i, i + 96)
        raw = signal[sl].astype("float32")
        raw = raw - raw.mean(1, keepdims=True)
        rpm = meta.rpm.iloc[sl].to_numpy(dtype="float32") / 60
        f = rpm + tone.jr_f_shift.iloc[sl].to_numpy()
        d = tone.jr_drift.iloc[sl].to_numpy()
        basis, _, _ = design(f, d)
        coef = np.linalg.solve(basis @ basis.transpose(0, 2, 1) + _ORB_OLD_BASIS, basis @ raw[:, :, None]).squeeze(2)
        mains = np.array([K - 2, K - 1, 2 * K - 2, 2 * K - 1])
        clean = raw - (basis[:, mains, :].transpose(0, 2, 1) @ coef[:, mains, None]).squeeze(2)
        phase = np.arctan2(coef[:, K], coef[:, 0]) / (2 * np.pi)
        phase_curve = f[:, None] * _REC_T + .5 * d[:, None] * _REC_T * _REC_T - phase[:, None]
        out = np.zeros((len(raw), _ORB_WIDTH), dtype="float32")
        for r in range(len(raw)):
            beginning = int(np.ceil(phase_curve[r, 0] / 2)) * 2
            ending = int(np.floor(phase_curve[r, -1] / 2)) * 2
            complete = np.arange(beginning, ending, 2)
            query = complete[:, None] + _ORB_ANGLE
            out[r] = np.median(np.interp(query.ravel(), phase_curve[r], clean[r]).reshape(-1, _ORB_WIDTH), axis=0)
        out = out - out.mean(1, keepdims=True)
        rms = out.std(1)
        z = out / (rms[:, None] + 1e-8)
        derivative = np.diff(z, axis=1, append=z[:, :1]) * _ORB_WIDTH
        harmonic = magnitude(fft.rfft(z, axis=1) / _ORB_WIDTH)
        features = {"orbit_rms": rms, "orbit_crest": abs(z).max(1), "orbit_asymmetry": abs(z.max(1) + z.min(1)),
                    "orbit_alternating": np.mean((z[:, :_ORB_WIDTH // 2] - z[:, _ORB_WIDTH // 2:]) ** 2, axis=1),
                    "orbit_plateau": np.mean(abs(z) > .92 * abs(z).max(1, keepdims=True), axis=1),
                    "orbit_sharpness": np.quantile(abs(derivative), .99, axis=1), "orbit_skew": np.mean(z ** 3, axis=1)}
        for j in (1, 2, 3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 24, 28, 32):
            features[f"orbit_order_{j}"] = harmonic[:, j]
        for j in range(16):
            features[f"orbit_sector_{j}"] = z[:, j * 8:(j + 1) * 8].mean(1)
        chunks.append(pd.DataFrame(features, dtype="float32"))
    return pd.concat(chunks, ignore_index=True).set_axis(meta.id, axis=0)


# =========================================================================
# Joint fit: shaft, mains and bearing carrier lines together
# =========================================================================
_JOINT_N_LINES = 10
_JOINT_ORDER = np.arange(1, 85, dtype="float32")
_JOINT_NAMES = ("outer", "inner", "ball")


def _joint_ridge_fit(a, y, ridge):
    gram = a @ a.transpose(0, 2, 1) + ridge
    return np.linalg.solve(gram, a @ y[:, :, None]).squeeze(2)


def _joint_fn(raw, rpm, tone_row, comb_row, geom, resonance_row):
    raw = raw.astype("float32")
    raw = raw - raw.mean(1, keepdims=True)
    shaft = rpm + tone_row.jr_f_shift.to_numpy()
    base, _, _ = design(shaft, tone_row.jr_drift.to_numpy())
    ridge = np.eye(2 * K, dtype="float32") * .6
    init = _joint_ridge_fit(base, raw, ridge)
    residual = raw - (base.transpose(0, 2, 1) @ init[:, :, None]).squeeze(2)
    energy = residual.var(1)
    old_amp = np.hypot(init[:, :K], init[:, K:])
    result = {}
    row = np.arange(len(raw))
    for j, key in enumerate(_JOINT_NAMES):
        cadence = rpm * geom[:, j] * (2 if j == 2 else 1) * (1 + comb_row[f"comb_{key}_380_offset"].to_numpy())
        lines = cadence[:, None] * _JOINT_ORDER
        center = resonance_row.res_fr.to_numpy()
        width = resonance_row.res_width.to_numpy().clip(20, 80)
        valid = (lines >= 365) & (lines <= 990)
        response = 1 / (1 + ((lines - center[:, None]) / width[:, None]) ** 2)
        pick = np.argpartition(np.where(valid, response, -1), -_JOINT_N_LINES, axis=1)[:, -_JOINT_N_LINES:]
        selected = lines[row[:, None], pick]
        use = valid[row[:, None], pick]
        w = (response[row[:, None], pick] ** .3) * use
        phi = (2 * np.pi) * selected[:, :, None] * _REC_T
        carrier = np.concatenate([np.cos(phi), np.sin(phi)], axis=1) * np.tile(w, (1, 2))[:, :, None]
        carrier = carrier - carrier.mean(2, keepdims=True)
        a = np.concatenate([base, carrier], axis=1)
        penalty = np.eye(a.shape[1], dtype="float32") * 2
        penalty[:2 * K, :2 * K] = ridge
        c = _joint_ridge_fit(a, raw, penalty)
        bearing = (carrier.transpose(0, 2, 1) @ c[:, 2 * K:, None]).squeeze(2)
        r = raw - (a.transpose(0, 2, 1) @ c[:, :, None]).squeeze(2)
        amp = np.hypot(c[:, :K], c[:, K:2 * K])
        direct = []
        for start, end in ((slice(0, N // 2), slice(N // 2, None)), (slice(N // 2, None), slice(0, N // 2))):
            coeff = _joint_ridge_fit(a[:, :, start], raw[:, start], penalty)
            b = (carrier[:, :, end].transpose(0, 2, 1) @ coeff[:, 2 * K:, None]).squeeze(2)
            cut = residual[:, end]
            direct.append(1 - ((cut - b) ** 2).mean(1) / ((cut ** 2).mean(1) + 1e-8))
        result.update({
            f"joint_{key}_partial_energy": 1 - r.var(1) / (energy + 1e-8),
            f"joint_{key}_carrier_amplitude": bearing.std(1),
            f"joint_{key}_half_gain_mean": (direct[0] + direct[1]) / 2,
            f"joint_{key}_half_gain_min": np.minimum(*direct),
            f"joint_{key}_amp1_change": (amp[:, 0] - old_amp[:, 0]) / (old_amp[:, 0] + .001),
            f"joint_{key}_amp2_change": (amp[:, 1] - old_amp[:, 1]) / (old_amp[:, 1] + .001),
        })
    return result


def joint_fit_features(signal: np.ndarray, meta: pd.DataFrame, tone: pd.DataFrame, comb: pd.DataFrame,
                     bearings: pd.DataFrame, resonance: pd.DataFrame) -> pd.DataFrame:
    rpm = meta.rpm.to_numpy(dtype="float32") / 60
    geometry = bearings.loc[meta.bearing_model].to_numpy(dtype="float32")
    blocks = []
    for i in range(0, len(meta), 64):
        s = slice(i, i + 64)
        blocks.append(pd.DataFrame(
            _joint_fn(signal[s], rpm[s], tone.iloc[s], comb.iloc[s], geometry[s], resonance.iloc[s]), dtype="float32"))
    return pd.concat(blocks, ignore_index=True).set_axis(meta.id, axis=0)
