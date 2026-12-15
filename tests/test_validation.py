import numpy as np
import pandas as pd
import pytest
from synthetic import GOOD_SIGNAL as GOOD
from synthetic import record

from factory_doctor import MachineMetadata, UnsupportedCategoryError, ValidationError
from factory_doctor.inference import engine as engine_module


def with_value(value):
    signal = GOOD.copy()
    signal[7] = value
    return signal


BAD_METADATA = {
    "machine type": (dict(machine_type="turbine"), UnsupportedCategoryError, "turbine"),
    "sensor mount": (dict(sensor_mount="roof"), UnsupportedCategoryError, "roof"),
    "bearing": (dict(bearing_model="9999"), UnsupportedCategoryError, "9999"),
    "category case": (dict(machine_type="Pump"), UnsupportedCategoryError, "Pump"),
    "missing category": (dict(bearing_model=None), ValidationError, "Missing.*bearing_model"),
    "NaN category": (dict(machine_type=float("nan")), ValidationError, "Missing.*machine_type"),
    "missing number": (dict(rpm=None), ValidationError, "rpm"),
    "NaN rpm": (dict(rpm=float("nan")), ValidationError, "rpm must be a finite"),
    "infinite rpm": (dict(rpm=float("inf")), ValidationError, "rpm must be a finite"),
    "zero rpm": (dict(rpm=0), ValidationError, "rpm must be positive"),
    "negative rpm": (dict(rpm=-5.0), ValidationError, "rpm must be positive"),
    "text number": (dict(rpm="1800"), ValidationError, "rpm must be a finite number"),
    "boolean number": (dict(load_pct=True), ValidationError, "load_pct must be a finite number"),
    "negative power": (dict(power_kw=-2.0), ValidationError, "power_kw must be positive"),
    "negative load": (dict(load_pct=-20.0), ValidationError, "load_pct must not be negative"),
    "negative age": (dict(age_years=-1.0), ValidationError, "age_years must not be negative"),
}
BAD_SIGNALS = {
    "NaN": (with_value(np.nan), "NaN"), "infinite": (with_value(np.inf), "infinite"),
    "float32 overflow": (np.where(np.arange(2048) == 7, 1e300, GOOD.astype("float64")), "too large"),
    "all zero": (np.zeros(2048), "constant"), "stuck sensor": (np.full(2048, .3), "constant"),
}


@pytest.fixture
def no_features(monkeypatch):
    """Fail if any feature is computed: invalid input must be rejected first."""
    def unexpected(*args, **kwargs):
        raise AssertionError("feature extraction started on invalid input")
    monkeypatch.setattr(engine_module, "FeatureBundle", unexpected)


@pytest.mark.parametrize("changes, error, message", BAD_METADATA.values(), ids=BAD_METADATA)
def test_bad_metadata_is_rejected_the_same_way_in_both_modes(stub_engine, no_features, changes, error, message):
    bad = record(**changes)
    with pytest.raises(error, match=message) as single:
        stub_engine.predict(GOOD, bad)
    frame = pd.DataFrame([record(), bad]).astype(object)
    for metadata in ([record(), bad], frame.where(frame.notna(), None) if None in changes.values() else frame):
        with pytest.raises(error, match=message) as batch:
            stub_engine.predict_batch(np.stack([GOOD, GOOD]), metadata)
        assert type(batch.value) is type(single.value)
        assert batch.value.row_errors == {1: str(single.value)}


@pytest.mark.parametrize("signal, message", BAD_SIGNALS.values(), ids=BAD_SIGNALS)
def test_bad_signals_are_rejected_the_same_way_in_both_modes(stub_engine, no_features, signal, message):
    with pytest.raises(ValidationError, match=message) as single:
        stub_engine.predict(signal, record())
    with pytest.raises(ValidationError, match=message) as batch:
        stub_engine.predict_batch(np.stack([GOOD, signal]), [record(), record()])
    assert batch.value.row_errors == {1: str(single.value)}


def test_missing_fields(stub_engine, no_features):
    incomplete = {k: v for k, v in record().items() if k not in ("rpm", "age_years")}
    for call in (lambda: stub_engine.predict(GOOD, incomplete),
                 lambda: stub_engine.predict_batch(GOOD[None], [incomplete]),
                 lambda: stub_engine.predict_batch(GOOD[None], pd.DataFrame([incomplete]))):
        with pytest.raises(ValidationError, match="rpm, age_years"):
            call()


@pytest.mark.parametrize("signal", [GOOD[:1000], np.tile(GOOD, 2), GOOD[None], GOOD.astype(complex), GOOD.astype(str),
                                    np.ones(2048, dtype=bool), np.float32(1), [[1, 2], [3]]],
                         ids=["short", "long", "2-D", "complex", "text", "bool", "scalar", "ragged"])
def test_bad_single_signal_shapes_and_types(stub_engine, no_features, signal):
    with pytest.raises(ValidationError):
        stub_engine.predict(signal, record())


@pytest.mark.parametrize("signals, metadata, message", [
    (GOOD, [record()], "shape"), (GOOD[None, None], [record()], "shape"), (GOOD[None, :1000], [record()], "2048 samples"),
    (GOOD[None], [record(), record()], "1 signals but 2"), (np.empty((0, 2048)), [], "no records"),
    (GOOD[None], record(), "one entry per record"), (GOOD[None], None, "one entry per record"),
    (GOOD[None], ["pump"], "mapping"),
], ids=["1-D", "3-D", "short", "count", "empty", "single mapping", "none", "not a mapping"])
def test_bad_batch_structure(stub_engine, no_features, signals, metadata, message):
    with pytest.raises(ValidationError, match=message):
        stub_engine.predict_batch(signals, metadata)


@pytest.mark.parametrize("batch_size", [0, -1, 2.5, True, None])
def test_bad_batch_size(stub_engine, no_features, batch_size):
    with pytest.raises(ValidationError, match="batch_size"):
        stub_engine.predict_batch(GOOD[None], [record()], batch_size=batch_size)


def test_id_count_must_match(stub_engine, no_features):
    with pytest.raises(ValidationError, match="2 ids but 1 records"):
        stub_engine.predict_batch(GOOD[None], [record()], ids=["a", "b"])


def test_all_invalid_rows_are_reported(stub_engine, no_features):
    metadata = [record(), record(machine_type="turbine"), record(), record(rpm=-1.0), record(bearing_model="x")]
    signals = np.stack([GOOD, GOOD, with_value(np.nan), with_value(np.nan), GOOD])
    with pytest.raises(ValidationError, match="4 of 5 records") as caught:
        stub_engine.predict_batch(signals, metadata)
    assert list(caught.value.row_errors) == [1, 2, 3, 4]
    assert "rpm" in caught.value.row_errors[3] and "NaN" in caught.value.row_errors[3]
    assert not isinstance(caught.value, UnsupportedCategoryError)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_extreme_amplitude_is_reported_with_its_row(stub_engine):
    with pytest.raises(ValidationError, match="amplitude") as caught:
        stub_engine.predict_batch(np.stack([GOOD, GOOD, GOOD * 1e25]), [record()] * 3, batch_size=2)
    assert list(caught.value.row_errors) == [2]


@pytest.mark.parametrize("changes, fields", [
    ({}, []), (dict(rpm=9000.0), ["rpm"]), (dict(load_pct=130.0, temperature_c=-5.0), ["load_pct", "temperature_c"]),
    (dict(power_kw=500.0, age_years=60.0), ["power_kw", "age_years"]), (dict(rpm=696, load_pct=100), [])])
def test_unusual_conditions_warn_identically_in_both_modes(stub_engine, changes, fields):
    single = stub_engine.predict(GOOD, record(**changes))
    first, second = stub_engine.predict_batch(np.stack([GOOD, GOOD]), [record(), record(**changes)], batch_size=1)
    assert [w.field for w in single.warnings] == fields
    assert second.warnings == single.warnings
    assert first.warnings == ()


def test_accepted_metadata_forms_agree(stub_engine):
    plain = record()
    typed = MachineMetadata(**plain)
    expected = stub_engine.predict(GOOD, plain).probabilities
    assert stub_engine.predict(GOOD, typed).probabilities == expected
    # CSV readers turn bearing names into integers.
    from_csv = pd.DataFrame([{**plain, "bearing_model": 6205, "rpm": 1800, "unrelated": "ignored"}])
    for metadata in ([plain], [typed], from_csv):
        assert stub_engine.predict_batch(GOOD[None], metadata)[0].probabilities == expected
