from importlib.metadata import requires

from packaging.requirements import Requirement


def test_audioread_is_a_direct_runtime_dependency():
    # Newer librosa versions no longer supply this import transitively.
    metadata_requirements = requires("audio-separator") or []
    dependencies = [Requirement(value) for value in metadata_requirements]
    assert any(requirement.name == "audioread" and requirement.marker is None for requirement in dependencies)
