import pytest
from synthetic import stub_artifacts, varied_batch

from factory_doctor import ArtifactError, FactoryDoctor
from factory_doctor.models.loader import resolve_model_directory


def pytest_addoption(parser):
    parser.addoption("--require-model", action="store_true", help="fail, rather than skip, if the trained model bundle is absent")


@pytest.fixture(scope="session")
def stub_engine():
    return FactoryDoctor(stub_artifacts())


@pytest.fixture(scope="session")
def batch():
    return varied_batch(12)


@pytest.fixture(scope="session")
def trained_engine(request):
    """The real models. Only a missing bundle may be skipped; a broken one always fails."""
    try:
        directory = resolve_model_directory()
    except ArtifactError as exc:
        if request.config.getoption("--require-model"):
            pytest.fail(f"Trained models are required but unavailable: {exc}")
        pytest.skip("trained model bundle not available")
    return FactoryDoctor.load(directory)
