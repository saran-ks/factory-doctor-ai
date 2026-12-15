import json
import shutil

import pytest
from synthetic import GOOD_SIGNAL, record, write_stub_bundle

from factory_doctor import ArtifactError, FactoryDoctor
from factory_doctor.models import loader


@pytest.fixture(scope="module")
def complete_bundle(tmp_path_factory):
    return write_stub_bundle(tmp_path_factory.mktemp("bundle") / "v1")


@pytest.fixture
def bundle(complete_bundle, tmp_path):
    return shutil.copytree(complete_bundle, tmp_path / "copy")


@pytest.fixture
def never_unpickle(monkeypatch):
    def unexpected(path):
        raise AssertionError(f"unpickled {path} from an unverified bundle")
    monkeypatch.setattr(loader.joblib, "load", unexpected)


@pytest.fixture
def no_default(monkeypatch, tmp_path):
    monkeypatch.delenv("FACTORY_DOCTOR_MODEL_DIR", raising=False)
    monkeypatch.setattr(loader, "SOURCE_CHECKOUT_MODEL_DIR", tmp_path / "absent")


def edit_manifest(bundle, **changes):
    path = bundle / "manifest.json"
    manifest = {**json.loads(path.read_text()), **changes}
    path.write_text(json.dumps({k: v for k, v in manifest.items() if v is not ...}))


def test_explicit_directory(bundle, no_default):
    engine = FactoryDoctor.load(bundle)
    assert engine.model_version == "stub"
    assert engine.predict(GOOD_SIGNAL, record()).id == "m-1"
    assert FactoryDoctor.load(str(bundle)).model_version == "stub"


def test_environment_variable_and_precedence(bundle, no_default, monkeypatch, tmp_path):
    monkeypatch.setenv("FACTORY_DOCTOR_MODEL_DIR", str(bundle))
    assert FactoryDoctor.load().model_version == "stub"
    with pytest.raises(ArtifactError, match="model_directory argument"):
        FactoryDoctor.load(tmp_path / "elsewhere")
    monkeypatch.setenv("FACTORY_DOCTOR_MODEL_DIR", str(tmp_path / "elsewhere"))
    with pytest.raises(ArtifactError, match="FACTORY_DOCTOR_MODEL_DIR variable"):
        FactoryDoctor.load()


def test_source_checkout_default(bundle, no_default, monkeypatch):
    monkeypatch.setattr(loader, "SOURCE_CHECKOUT_MODEL_DIR", bundle)
    assert FactoryDoctor.load().model_version == "stub"


def test_no_bundle_explains_what_to_do(no_default):
    with pytest.raises(ArtifactError, match=r"distributed separately.*FactoryDoctor\.load.*FACTORY_DOCTOR_MODEL_DIR"):
        FactoryDoctor.load()


@pytest.mark.parametrize("name", loader.REQUIRED_FILES)
def test_every_required_file_is_checked(bundle, never_unpickle, name):
    (bundle / name).unlink()
    for verify in (True, False):
        with pytest.raises(ArtifactError, match=f"{name}: missing"):
            FactoryDoctor.load(bundle, verify_checksums=verify)


def test_damaged_file(bundle, never_unpickle):
    with open(bundle / "meta_model.joblib", "ab") as f:
        f.write(b"x")
    with pytest.raises(ArtifactError, match="meta_model.joblib: checksum mismatch"):
        FactoryDoctor.load(bundle)


def test_file_without_a_checksum(bundle, never_unpickle):
    checksums = json.loads((bundle / "manifest.json").read_text())["file_checksums_sha256"]
    del checksums["meta_model.joblib"]
    edit_manifest(bundle, file_checksums_sha256=checksums)
    with pytest.raises(ArtifactError, match="meta_model.joblib: no checksum"):
        FactoryDoctor.load(bundle)


@pytest.mark.parametrize("changes, message", [
    (dict(class_order=["healthy", "bearing_fault", "imbalance", "looseness", "misalignment"]), "class_order"),
    (dict(stacking_input_order=["resonance"]), "stacking_input_order"), (dict(stacking_input_order=3), "stacking_input_order"),
    (dict(file_checksums_sha256=[]), "file_checksums_sha256"), (dict(file_checksums_sha256=...), "Required keys"),
    (dict(model_version=...), "Required keys")])
def test_invalid_manifest(bundle, never_unpickle, changes, message):
    edit_manifest(bundle, **changes)
    with pytest.raises(ArtifactError, match=message):
        FactoryDoctor.load(bundle)


def test_missing_or_unreadable_manifest(bundle, never_unpickle):
    (bundle / "manifest.json").write_text("{not json")
    with pytest.raises(ArtifactError, match="Could not read"):
        FactoryDoctor.load(bundle)
    (bundle / "manifest.json").unlink()
    with pytest.raises(ArtifactError, match="manifest.json is missing"):
        FactoryDoctor.load(bundle)


def test_unloadable_model_is_reported_by_name(bundle):
    (bundle / "meta_model.joblib").write_bytes(b"not a pickle")
    with pytest.raises(ArtifactError, match="Could not load meta_model.joblib"):
        FactoryDoctor.load(bundle, verify_checksums=False)
