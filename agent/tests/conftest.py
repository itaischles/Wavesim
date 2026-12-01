import pytest

from wavesim_agent_mcp.paths import Project


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Never touch the real %APPDATA%\\wavesim-agent during tests."""
    home = tmp_path / "agent_home"
    monkeypatch.setenv("WAVESIM_AGENT_HOME", str(home))
    monkeypatch.setenv("WAVESIM_AGENT_CONFIG", str(home / "config.json"))
    return home


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path / "projects" / "demo").ensure_layout()
