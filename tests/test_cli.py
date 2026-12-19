import json

from typer.testing import CliRunner

from medml.cli import PROJECTS, STAGES, app

runner = CliRunner()


def test_help_lists_projects() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for name in ("ecg", "eeg", "mri"):
        assert name in result.output


def test_show_config_applies_overrides() -> None:
    result = runner.invoke(app, ["eeg", "show-config", "--set", "train.epochs=3"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["train"]["epochs"] == 3


def test_every_stage_resolves() -> None:
    for project in PROJECTS.values():
        assert set(project.stages) == set(STAGES)
        for stage in STAGES:
            assert callable(project.stage(stage))
        project.config_class()()
