"""Unit tests for portable path resolution (`sl_vision.paths`)."""
from __future__ import annotations

from pathlib import Path

from sl_vision import paths


def test_default_repo_root_points_to_project():
    root = paths.get_repo_root()
    assert (root / "pyproject.toml").exists()
    assert (root / "src" / "sl_vision" / "paths.py").exists()


def test_env_overrides_resolve_cleanly(monkeypatch, tmp_path: Path):
    fake_repo = tmp_path / "repo"
    fake_data = tmp_path / "euclid_data"
    fake_env = tmp_path / "custom.env"
    fake_repo.mkdir()
    fake_data.mkdir()
    fake_env.write_text("OPENAI_API_KEY=test\n", encoding="utf-8")

    monkeypatch.setenv("SL_AGENT_ROOT", str(fake_repo))
    monkeypatch.setenv("SL_DATA_DIR", str(fake_data))
    monkeypatch.setenv("SL_ENV_FILE", str(fake_env))

    assert paths.get_repo_root() == fake_repo.resolve()
    assert paths.get_data_root() == fake_data.resolve()
    assert paths.get_env_path() == fake_env.resolve()
