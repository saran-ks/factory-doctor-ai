import numpy as np
import pytest
from synthetic import noise, tone

from factory_doctor.signal_processing import decomposition as dec
from factory_doctor.signal_processing import spectral as sp


def batch_of(*signals):
    return np.stack(signals).astype("float32")


@pytest.mark.parametrize("freq", [30, 100, 733])
def test_spectrum_peaks_at_the_signal_frequency(freq):
    spectrum = sp.hann_power_spectrum(batch_of(tone(freq)))[0]
    assert sp.FREQS[spectrum.argmax()] == freq


def test_spectral_energy_scales_with_amplitude_squared():
    energy = sp.energy_at_freq(sp.hann_power_spectrum(batch_of(tone(50, 1), tone(50, 3))), np.array([50., 50.]))
    assert energy[1] / energy[0] == pytest.approx(9, rel=1e-4)


def test_frequencies_above_nyquist_have_no_energy_or_snr():
    spectrum = sp.hann_power_spectrum(batch_of(noise(1)))
    assert sp.energy_at_freq(spectrum, np.array([1500.]))[0] == 0
    assert sp.local_snr(spectrum, np.array([1500.]))[0] == 0


def test_local_snr_separates_a_tone_from_noise():
    spectrum = sp.hann_power_spectrum(batch_of(tone(200, .2) + noise(.05), noise(.05)))
    with_tone, without = sp.local_snr(spectrum, np.array([200., 200.]))
    assert with_tone > 50 * without


def test_magnitude_is_accurate_and_repeatable():
    z = (noise(1, 1) + 1j * noise(1, 2)).astype("complex64").reshape(2, -1)
    first = sp.magnitude(z)
    np.testing.assert_allclose(first, np.hypot(z.real.astype("float64"), z.imag), rtol=3e-7)
    for size in (1, 10, 1000, 8192, 100_000):  # shift later allocations
        keep = np.ones(size)
        assert np.array_equal(sp.magnitude(z), first), keep.size


def test_least_squares_fit_recovers_amplitude_and_phase_between_bins():
    a, b = dec.fit_single_frequency(batch_of(tone(47.3, .8, phase=.6)), np.array([47.3]))
    amplitude, _ = dec.amp_phase(a, b)
    assert amplitude[0] == pytest.approx(.8, abs=1e-4)
    assert np.arctan2(a[0], b[0]) == pytest.approx(.6, abs=1e-4)  # x = a cos + b sin


def test_joint_fit_separates_close_frequencies():
    signal = tone(50, .5) + tone(51.5, .2)
    coeffs, _ = dec.fit_joint_two_frequency(batch_of(signal), np.array([50.]), np.array([51.5]))
    assert np.hypot(*coeffs[0, :2]) == pytest.approx(.5, abs=1e-3)
    assert np.hypot(*coeffs[0, 2:]) == pytest.approx(.2, abs=1e-3)


def test_frequency_refinement_moves_toward_the_true_speed():
    nominal, true = 50.0, 50.0 * (1 + .005 * 2 / 3)  # on the search grid
    refined, amplitude, nominal_amplitude = dec.refine_frequency_grid(batch_of(tone(true)), np.array([nominal]))
    assert refined[0] == pytest.approx(true, abs=1e-6)
    assert amplitude[0] >= nominal_amplitude[0]


def test_reconstruction_explains_a_pure_tone():
    x, f = batch_of(tone(33.3, .4)), np.array([33.3])
    explained, residual = dec.explained_energy_fraction(x, dec.reconstruct(x.shape, [f], [dec.fit_single_frequency(x, f)]))
    assert explained[0] == pytest.approx(1, abs=1e-5)
    assert abs(residual).max() < 1e-3


def test_damped_template_decays_at_its_time_constant():
    template = dec.damped_oscillation_template(700, .01)
    early, late = abs(template[:20]).max(), abs(template[82:102]).max()  # 82 samples = 40 ms = 4 time constants
    assert late / early == pytest.approx(np.exp(-4), rel=.15)
