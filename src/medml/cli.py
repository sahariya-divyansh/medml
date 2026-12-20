"""Command-line interface.

Every project exposes the same stages, run in this order by ``medml <project> all``::

    download -> clean -> preprocess -> eda -> baseline -> train -> evaluate -> report

Each stage reads only what earlier stages wrote to disk, so any stage can be re-run on
its own (e.g. ``medml ecg train --set train.lr=0.001``) without repeating the others.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

import typer
from pydantic import BaseModel

from medml.core.config import load_config
from medml.core.logging import configure_logging
from medml.core.paths import REPO_ROOT

app = typer.Typer(
    help="Medical ML pipelines on real data: ECG (PTB-XL), EEG (Sleep-EDF), MRI (MSD/BraTS).",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)

STAGES = ("download", "clean", "preprocess", "eda", "baseline", "train", "evaluate", "report")


@dataclass(frozen=True)
class Project:
    name: str
    config: str  # "module:Class"
    stages: dict[str, str]  # stage -> "module:function"
    summary: str

    def config_class(self) -> type[BaseModel]:
        return _resolve(self.config)

    def stage(self, name: str) -> Callable[[Any], Any]:
        return _resolve(self.stages[name])


def _resolve(target: str) -> Any:
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


PROJECTS = {
    "ecg": Project(
        "ecg",
        "medml.ecg.config:ECGConfig",
        {
            "download": "medml.ecg.download:download",
            "clean": "medml.ecg.clean:clean",
            "eda": "medml.ecg.eda:run_eda",
            "preprocess": "medml.ecg.preprocess:preprocess",
            "baseline": "medml.ecg.baseline:run_baseline",
            "train": "medml.ecg.train:train",
            "evaluate": "medml.ecg.train:evaluate",
            "report": "medml.ecg.report:report",
        },
        "12-lead ECG diagnosis on PTB-XL (multi-label, 1D ResNet).",
    ),
    "eeg": Project(
        "eeg",
        "medml.eeg.config:EEGConfig",
        {
            "download": "medml.eeg.download:download",
            "clean": "medml.eeg.clean:clean",
            "eda": "medml.eeg.eda:run_eda",
            "preprocess": "medml.eeg.preprocess:preprocess",
            "baseline": "medml.eeg.baseline:run_baseline",
            "train": "medml.eeg.train:train",
            "evaluate": "medml.eeg.train:evaluate",
            "report": "medml.eeg.report:report",
        },
        "Sleep staging on Sleep-EDF (CNN + bidirectional LSTM).",
    ),
    "mri": Project(
        "mri",
        "medml.mri.config:MRIConfig",
        {
            "download": "medml.mri.download:download",
            "clean": "medml.mri.clean:clean",
            "eda": "medml.mri.eda:run_eda",
            "preprocess": "medml.mri.preprocess:preprocess",
            "baseline": "medml.mri.baseline:run_baseline",
            "train": "medml.mri.train:train",
            "evaluate": "medml.mri.train:evaluate",
            "report": "medml.mri.report:report",
        },
        "Brain tumour segmentation on MSD Task01 / BraTS (2D U-Net).",
    ),
}

ConfigOpt = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="YAML config (default: configs/<project>.yaml)."),
]
SetOpt = Annotated[
    list[str] | None,
    typer.Option("--set", "-s", help="Override a config value, e.g. --set train.epochs=5."),
]
VerboseOpt = Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")]


def _load(project: Project, config: Path | None, overrides: list[str] | None) -> BaseModel:
    path = config or REPO_ROOT / "configs" / f"{project.name}.yaml"
    return load_config(project.config_class(), path if path.exists() else None, overrides)


def _register(project: Project) -> None:
    sub = typer.Typer(help=project.summary, no_args_is_help=True)

    def make(stage: str) -> Callable[..., None]:
        def command(
            config: ConfigOpt = None, set_: SetOpt = None, verbose: VerboseOpt = False
        ) -> None:
            configure_logging("DEBUG" if verbose else "INFO")
            project.stage(stage)(_load(project, config, set_))

        command.__doc__ = f"Run the '{stage}' stage."
        return command

    for stage in STAGES:
        sub.command(stage)(make(stage))

    @sub.command("all")
    def run_all(
        config: ConfigOpt = None,
        set_: SetOpt = None,
        verbose: VerboseOpt = False,
        skip_download: bool = False,
    ) -> None:
        """Run every stage in order."""
        configure_logging("DEBUG" if verbose else "INFO")
        cfg = _load(project, config, set_)
        for stage in STAGES:
            if stage == "download" and skip_download:
                continue
            typer.secho(f"== {project.name}: {stage}", bold=True)
            project.stage(stage)(cfg)

    @sub.command("show-config")
    def show_config(config: ConfigOpt = None, set_: SetOpt = None) -> None:
        """Print the fully resolved configuration."""
        typer.echo(json.dumps(_load(project, config, set_).model_dump(mode="json"), indent=2))

    if project.name == "ecg":

        @sub.command("predict")
        def predict(
            record: Annotated[Path, typer.Argument(help="WFDB record (.hea / .dat pair).")],
            checkpoint: Annotated[Path | None, typer.Option(help="Model checkpoint.")] = None,
            config: ConfigOpt = None,
            set_: SetOpt = None,
        ) -> None:
            """Predict diagnostic super-classes for one ECG record."""
            from medml.ecg.config import ECGConfig
            from medml.ecg.train import predict_record, run_dir

            cfg = _load(project, config, set_)
            assert isinstance(cfg, ECGConfig)
            probs = predict_record(record, checkpoint or run_dir(cfg) / "best.pt", cfg)
            typer.echo(json.dumps(probs, indent=2))

    if project.name == "eeg":

        @sub.command("predict")
        def predict_night(
            psg: Annotated[Path, typer.Argument(help="Polysomnography EDF file.")],
            checkpoint: Annotated[Path | None, typer.Option(help="Model checkpoint.")] = None,
            config: ConfigOpt = None,
            set_: SetOpt = None,
        ) -> None:
            """Print a hypnogram (one stage per 30 s epoch) for a whole night."""
            from medml.eeg.config import EEGConfig
            from medml.eeg.inference import stage_recording

            cfg = _load(project, config, set_)
            assert isinstance(cfg, EEGConfig)
            typer.echo(json.dumps(stage_recording(psg, cfg, checkpoint), indent=2))

    if project.name == "mri":

        @sub.command("predict")
        def predict_scan(
            image: Annotated[Path, typer.Argument(help="4D NIfTI: FLAIR, T1w, T1gd, T2w.")],
            output: Annotated[Path, typer.Option("--out", help="Output label NIfTI.")] = Path(
                "segmentation.nii.gz"
            ),
            checkpoint: Annotated[Path | None, typer.Option(help="Model checkpoint.")] = None,
            config: ConfigOpt = None,
            set_: SetOpt = None,
        ) -> None:
            """Segment one scan and report tumour volumes."""
            from medml.mri.config import MRIConfig
            from medml.mri.inference import segment_scan

            cfg = _load(project, config, set_)
            assert isinstance(cfg, MRIConfig)
            typer.echo(json.dumps(segment_scan(image, output, cfg, checkpoint), indent=2))

    app.add_typer(sub, name=project.name)


for _project in PROJECTS.values():
    _register(_project)


@app.command("readme")
def readme(
    check: Annotated[
        bool, typer.Option("--check", help="Exit with status 1 if README.md is out of date.")
    ] = False,
) -> None:
    """Regenerate the README results section (tables and figures) from reports/."""
    from medml.readme import update_readme

    changed = update_readme(REPO_ROOT, write=not check)
    if check and changed:
        typer.secho("README.md results are out of date: run `medml readme`.", fg="red", err=True)
        raise typer.Exit(1)
    typer.echo("README.md updated." if changed else "README.md is up to date.")


if __name__ == "__main__":
    app()
