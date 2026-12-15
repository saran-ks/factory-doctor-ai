from dataclasses import replace

import numpy as np
import pytest
from synthetic import StubClassifier, stub_artifacts, varied_batch

from factory_doctor import DiagnosticResult, FactoryDoctor
from factory_doctor.config import LABELS
from factory_doctor.features.rotational_pair import blend
from factory_doctor.inference.engine import _class_probabilities
from factory_doctor.models.loader import STACK_SOURCES


def matrix(results):
    return np.array([[r.probabilities[label] for label in LABELS] for r in results])


def test_probabilities_are_reordered_to_package_labels_and_normalized():
    model, x = StubClassifier(), np.random.default_rng(0).normal(size=(4, 3))
    raw = model.predict_proba(x)
    p = _class_probabilities(model, x)
    assert np.allclose(p.sum(1), 1)
    for j, label in enumerate(LABELS):
        assert np.allclose(p[:, j] * 2, raw[:, list(model.classes_).index(label)])


def test_results_are_well_formed(stub_engine, batch):
    results = stub_engine.predict_batch(*batch)
    p = matrix(results)
    assert p.shape == (12, 5) and np.allclose(p.sum(1), 1) and (p >= 0).all()
    for r in results:
        assert list(r.probabilities) == list(LABELS)
        assert r.predicted_label == max(r.probabilities, key=r.probabilities.get)
        assert r.model_version == "stub"


def test_ids_and_order_are_preserved_across_chunks(stub_engine, batch):
    signals, meta = batch
    shuffled = meta.sample(frac=1, random_state=0)  # non-sequential index
    expected = {r.id: r.probabilities for r in stub_engine.predict_batch(signals, meta)}
    results = stub_engine.predict_batch(signals[shuffled.index], shuffled, batch_size=5)
    assert [r.id for r in results] == shuffled.id.tolist()
    np.testing.assert_allclose(matrix(results), [list(expected[i].values()) for i in shuffled.id], rtol=1e-4, atol=1e-5)


def test_id_sources(stub_engine, batch):
    signals, meta = batch[0][:2], batch[1].iloc[:2]
    assert [r.id for r in stub_engine.predict_batch(signals, meta, ids=["x", "y"])] == ["x", "y"]
    assert [r.id for r in stub_engine.predict_batch(signals, meta.drop(columns="id"))] == [None, None]
    assert [r.id for r in stub_engine.predict_batch(signals, meta.assign(id="same"))] == ["same", "same"]
    assert stub_engine.predict(signals[0], meta.iloc[0].to_dict()).id == "m-0"


def test_inputs_are_not_modified(stub_engine, batch):
    signals, meta = batch[0].copy(), batch[1].copy()
    stub_engine.predict_batch(signals, meta)
    assert np.array_equal(signals, batch[0]) and meta.equals(batch[1])


def test_timings_attribute_time_to_the_right_stage():
    signals, meta = varied_batch(4)
    slow_base = FactoryDoctor(stub_artifacts(base_delay=.05)).predict_batch(signals, meta)[0].timings
    slow_meta = FactoryDoctor(stub_artifacts(meta_delay=.2)).predict_batch(signals, meta)[0].timings
    assert slow_base.base_model_seconds >= 4 * .05 / 4  # four direct models, shared by four records
    assert slow_base.stacking_seconds < .02
    assert slow_meta.stacking_seconds >= .2 / 4
    assert slow_meta.base_model_seconds < slow_meta.feature_extraction_seconds / 2  # stubs are nearly instant
    for t in (slow_base, slow_meta):
        assert t.feature_extraction_seconds > 0
        assert t.model_inference_seconds == t.base_model_seconds + t.stacking_seconds
        assert t.total_seconds == t.feature_extraction_seconds + t.model_inference_seconds


def test_meta_model_input_follows_the_manifest_order(batch):
    received = []

    class Recorder(StubClassifier):
        def predict_proba(self, x):
            received.append(np.asarray(x))
            return super().predict_proba(x)

    order = ("catboost", "rotational_pair", "bearing_only", "robust_dyn_bg_cond", "resonance")
    engine = FactoryDoctor(replace(stub_artifacts(), stacking_order=order, meta_model=Recorder()))
    result = engine.predict(batch[0][0], batch[1].iloc[0].to_dict(), diagnostic=True)
    expected = [result.base_model_probabilities[name][label] for name in order for label in LABELS]
    assert received[0][0] == pytest.approx(expected)


def test_diagnostic_output(stub_engine, batch):
    signal, meta = batch[0][0], batch[1].iloc[0].to_dict()
    plain, detailed = stub_engine.predict(signal, meta), stub_engine.predict(signal, meta, diagnostic=True)
    assert isinstance(detailed, DiagnosticResult) and not isinstance(plain, DiagnosticResult)
    assert detailed.probabilities == plain.probabilities
    assert set(detailed.base_model_probabilities) == set(STACK_SOURCES)
    assert detailed.rotational_pair_stages["specialist"] == {"healthy": .9, "imbalance": .1}
    assert detailed.as_dict()["rotational_pair_stages"] == detailed.rotational_pair_stages
    assert detailed.model_inference_seconds == detailed.timings.model_inference_seconds


def test_specialist_changes_only_healthy_versus_imbalance_records():
    base = np.array([[.05, .50, .40, .03, .02],    # healthy and imbalance lead: blended
                     [.45, .50, .03, .01, .01],    # bearing fault is second: untouched
                     [.02, .30, .60, .04, .04]])   # order of the two does not matter
    blended = blend(base, np.array([[.2, .8]] * 3))
    assert np.array_equal(blended[1], base[1])
    assert np.array_equal(np.delete(blended, [1, 2], axis=1), np.delete(base, [1, 2], axis=1))
    assert blended.sum(1) == pytest.approx(base.sum(1))
    assert blended[0, 1] == pytest.approx(.67 * .50 + .33 * .90 * .2)
    assert blended[2, 2] == pytest.approx(.67 * .60 + .33 * .90 * .8)
