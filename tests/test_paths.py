from pathlib import Path

import pytest

from medml.core.paths import REPO_ROOT, ProjectPaths


def test_roots_follow_environment(tmp_path: Path) -> None:
    """conftest points every root at tmp_path, so tests can never overwrite real outputs."""
    paths = ProjectPaths("ecg")
    for p in (paths.raw, paths.interim, paths.processed, paths.artifacts, paths.reports):
        assert p.is_relative_to(tmp_path)
        assert not p.is_relative_to(REPO_ROOT)


def test_defaults_live_in_the_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("MEDML_DATA_DIR", "MEDML_ARTIFACTS_DIR", "MEDML_REPORTS_DIR"):
        monkeypatch.delenv(var)
    paths = ProjectPaths("mri")
    assert paths.raw == REPO_ROOT / "data" / "mri" / "raw"
    assert paths.artifacts == REPO_ROOT / "artifacts" / "mri"
    assert paths.reports == REPO_ROOT / "reports" / "mri"
