import numpy as np
import pandas as pd
import pytest
from synthetic import TIME, bearing_geometry, noise, record, tone, type_rms, varied_batch

from factory_doctor.config import MACHINE_TYPES, SENSOR_MOUNTS
from factory_doctor.features.pipeline import BASE_MODEL_GROUPS, SPECIALIST_GROUPS, FeatureBundle

GROUP_WIDTHS = {"tones": 39, "comb": 42, "cyclic": 70, "robust": 71, "dynamics": 32, "background": 19, "resonance": 11,
                "impact": 42, "modulation": 42, "orbit": 39, "joint_fit": 18}


def bundle(signals, meta, **kwargs):
    return FeatureBundle(np.asarray(signals, dtype="float32"), pd.DataFrame(meta), bearing_geometry(), type_rms(), **kwargs)


def one(signal, **changes):
    return bundle([signal], [record(**changes)])


@pytest.fixture(scope="module")
def batch_features():
    return bundle(*varied_batch(24))


def test_group_dimensions_and_unique_names(batch_features):
    assert batch_features.shared_base.shape == (24, 155)
    assert {name: frame.shape[1] for name, frame in batch_features.groups.items()} == GROUP_WIDTHS
    everything = batch_features.assemble(tuple(GROUP_WIDTHS))
    assert everything.columns.is_unique


def test_assembled_inputs_follow_the_declared_group_order(batch_features):
    for groups in BASE_MODEL_GROUPS.values():
        expected = list(batch_features.shared_base.columns)
        for name in groups:
            expected += list(batch_features.groups[name].columns)
        assert list(batch_features.assemble(groups).columns) == expected
    assert batch_features.assemble(SPECIALIST_GROUPS, include_base=False).shape[1] == 161


def test_values_are_finite_for_every_supported_category(batch_features):
    assert set(batch_features.meta.machine_type) == set(MACHINE_TYPES)
    assert set(batch_features.meta.sensor_mount) == set(SENSOR_MOUNTS)
    assert np.isfinite(batch_features.assemble(tuple(GROUP_WIDTHS)).to_numpy(dtype="float64")).all()


def test_features_do_not_depend_on_batch_neighbours(batch_features):
    signals, meta = varied_batch(24)
    order = np.random.default_rng(0).permutation(24)[:7]
    subset = bundle(signals[order], meta.iloc[order]).assemble(("tones", "comb", "robust", "orbit"))
    full = batch_features.assemble(("tones", "comb", "robust", "orbit")).iloc[order].reset_index(drop=True)
    np.testing.assert_allclose(subset.to_numpy(float), full.to_numpy(float), rtol=1e-4, atol=1e-6)


def test_single_record_keeps_all_category_columns():
    base = one(tone(30) + noise(), machine_type="fan", sensor_mount="motor_base").shared_base
    combos = base.filter(regex="^combo_")
    assert combos.shape[1] == 8
    assert list(combos.columns[combos.iloc[0] == 1]) == ["combo_fan_motor_base"]


def test_tone_fit_recovers_shaft_amplitudes_and_speed_error():
    shaft = 30 * 1.004  # tachometer reads 1800 rpm, the shaft turns 0.4% faster
    tones = one(tone(shaft, .5) + tone(2 * shaft, .2, 1.0) + noise(.01)).groups["tones"].iloc[0]
    assert tones.tone_speed_offset == pytest.approx(.004, abs=3e-4)
    assert tones.tone_amp_0 == pytest.approx(.5, rel=.01)
    assert tones.tone_amp_1 == pytest.approx(.2, rel=.02)
    assert tones.tone_2_to_1 == pytest.approx(.4, rel=.03)


def test_mains_hum_is_not_attributed_to_the_shaft():
    tones = one(tone(30, .3) + tone(50, .4) + noise(.01)).groups["tones"].iloc[0]
    assert tones.tone_amp_0 == pytest.approx(.3, rel=.02)
    assert tones.tone_amp_15 == pytest.approx(.4, rel=.02)  # 50 Hz component


def test_power_ratio_matches_amplitudes():
    base = one(tone(30, .5) + tone(60, .25)).shared_base.iloc[0]
    assert base.ratio_2x_1x == pytest.approx(.25, rel=.01)  # energy ratio is amplitude ratio squared


def test_periodic_resonant_impacts_raise_outer_race_evidence():
    rate = 30 * bearing_geometry().loc["6205", "bpfo_order"]
    since_impact = np.mod(TIME, 1 / rate)
    impacts = .5 * np.exp(-since_impact / .003) * np.sin(2 * np.pi * 700 * since_impact)
    faulty, clean = one(impacts + noise()), one(noise())
    for column in ("env_bpfo_snr", "mf_env_bpfo_snr"):
        assert faulty.shared_base[column][0] > 5 * clean.shared_base[column][0]
    assert faulty.groups["comb"]["comb_outer_380_max"].iloc[0] > 2 * clean.groups["comb"]["comb_outer_380_max"].iloc[0]


@pytest.mark.parametrize("fault, column, strikes_per_turn", [
    ("bpfo", "bpfo_order", 1), ("bpfi", "bpfi_order", 1), ("bsf", "bsf_order", 2), ("ftf", "ftf_order", 1)])
def test_bearing_features_look_at_the_defect_frequency(fault, column, strikes_per_turn):
    # A rolling-element defect meets both races once per spin, so it shows at twice the spin rate.
    rate = strikes_per_turn * 60 * bearing_geometry().loc["6205", column]
    snr = [one(signal, rpm=3600.0).shared_base[f"{fault}_snr"][0] for signal in (tone(rate, .3) + noise(), noise())]
    assert snr[0] > 100 * snr[1]


def test_severity_convention_changes_only_one_column():
    signal = [tone(30) + noise()]
    deployed, training = (bundle(signal, [record()], severity_convention=c).shared_base for c in ("test", "train"))
    changed = [c for c in deployed if not np.allclose(deployed[c], training[c], rtol=1e-6)]
    assert changed == ["severity_bearing_snr"]
    with pytest.raises(ValueError, match="severity_convention"):
        bundle(signal, [record()], severity_convention="other")
