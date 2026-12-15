"""Checks on the real model bundle with synthetic signals.

No test expects a particular diagnosis: synthetic signals are not validated
examples of any fault. Agreement with recorded reference predictions is
verified separately, because those records cannot be distributed.
"""
import numpy as np
import pytest
from synthetic import record, varied_batch

from factory_doctor.config import LABELS
from factory_doctor.features.pipeline import BASE_MODEL_GROUPS, SPECIALIST_GROUPS, FeatureBundle

pytestmark = pytest.mark.model


def matrix(results):
    return np.array([[r.probabilities[label] for label in LABELS] for r in results])


@pytest.fixture(scope="module")
def trained_batch(trained_engine):
    signals, meta = varied_batch(24)
    return signals, meta, trained_engine.predict_batch(signals, meta)


def test_feature_names_and_order_match_the_trained_models(trained_engine):
    a = trained_engine._artifacts
    features = FeatureBundle(*varied_batch(2), a.bearing_geometry, a.type_rms_stats)
    condition = [f"condition_z_{name}" for name in ("temperature", "shaft_1x", "shaft_2x", "shaft_3x")]
    for name, spec in a.base_models.items():
        produced = list(features.assemble(BASE_MODEL_GROUPS[name]).columns)
        assert produced + (condition if spec.condition_reference else []) == spec.feature_columns, name
    pair = a.rotational_pair
    assert list(features.assemble(BASE_MODEL_GROUPS["rotational_pair"]).columns) == pair.base_feature_columns
    specialist = features.assemble(SPECIALIST_GROUPS, include_base=False)
    assert pair.specialist_model.n_features_in_ == 8 + specialist.shape[1] + 4
    assert list(pair.specialist_model.classes_) == ["healthy", "imbalance"]


def test_probabilities(trained_batch):
    p = matrix(trained_batch[2])
    assert p.shape == (24, 5) and np.isfinite(p).all() and (p >= 0).all()
    assert np.allclose(p.sum(1), 1)


def test_single_and_batch_agree(trained_engine, trained_batch):
    signals, meta, results = trained_batch
    single = [trained_engine.predict(s, m) for s, m in zip(signals, meta.to_dict("records"))]
    assert [r.predicted_label for r in single] == [r.predicted_label for r in results]
    np.testing.assert_allclose(matrix(single), matrix(results), rtol=1e-4, atol=1e-5)
    chunked = trained_engine.predict_batch(signals, meta, batch_size=7)
    np.testing.assert_allclose(matrix(chunked), matrix(results), rtol=1e-4, atol=1e-5)


def test_repeated_predictions_are_identical(trained_engine, trained_batch):
    signals, meta, results = trained_batch
    for size in (10, 100_000):
        keep = np.ones(size)  # shift later allocations
        assert np.array_equal(matrix(trained_engine.predict_batch(signals, meta)), matrix(results)), keep.size


def test_diagnostics_cover_every_base_learner(trained_engine):
    signals, _ = varied_batch(1)
    result = trained_engine.predict(signals[0], record(), diagnostic=True)
    assert len(result.base_model_probabilities) == 5
    for p in result.base_model_probabilities.values():
        assert sum(p.values()) == pytest.approx(1)
    assert result.timings.base_model_seconds > result.timings.stacking_seconds > 0
