"""Shared fixtures. Tests run on small synthetic data, with no downloads and no GPU.

The one exception is ``test_readme.py``, which checks the README against the committed
``reports/``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _isolate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Point data, artifact and report roots at a temp dir so tests never touch real files."""
    monkeypatch.setenv("MEDML_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEDML_ARTIFACTS_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("MEDML_REPORTS_DIR", str(tmp_path / "reports"))
    torch.manual_seed(0)
    torch.set_num_threads(1)
    yield


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)
