from pathlib import Path

import pytest
from pydantic import ValidationError

from medml.core.config import deep_merge, dump_config, load_config, parse_overrides
from medml.ecg.config import ECGConfig
from medml.eeg.config import EEGConfig
from medml.mri.config import MRIConfig


def test_overrides_are_parsed_as_yaml() -> None:
    tree = parse_overrides(["train.epochs=5", "data.subjects=[0, 1]", "data.l_freq=null"])
    assert tree == {"train": {"epochs": 5}, "data": {"subjects": [0, 1], "l_freq": None}}


def test_override_without_equals_is_rejected() -> None:
    with pytest.raises(ValueError, match=r"key\.path=value"):
        parse_overrides(["train.epochs"])


def test_deep_merge_keeps_siblings() -> None:
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}


def test_file_then_overrides(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("train:\n  epochs: 7\n  lr: 0.01\n")
    cfg = load_config(ECGConfig, path, ["train.epochs=2"])
    assert cfg.train.epochs == 2
    assert cfg.train.lr == 0.01
    assert cfg.data.task == "superdiagnostic"  # default kept


def test_unknown_keys_fail_loudly() -> None:
    with pytest.raises(ValidationError):
        load_config(EEGConfig, None, ["model.hiden=64"])


def test_invalid_values_fail() -> None:
    with pytest.raises(ValidationError):
        load_config(MRIConfig, None, ["data.val_fraction=0.9"])


def test_round_trip(tmp_path: Path) -> None:
    cfg = load_config(MRIConfig, None, ["model.base_channels=8"])
    dump_config(cfg, tmp_path / "out.yaml")
    assert load_config(MRIConfig, tmp_path / "out.yaml") == cfg


@pytest.mark.parametrize("name", ["ecg", "eeg", "eeg_cnn_only", "mri"])
def test_shipped_configs_are_valid(name: str) -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    model = {"ecg": ECGConfig, "mri": MRIConfig}.get(name, EEGConfig)
    load_config(model, root / f"{name}.yaml")
