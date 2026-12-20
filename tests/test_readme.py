import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from medml.cli import app
from medml.core.paths import REPO_ROOT
from medml.readme import END, START, figure, replace_section, update_readme


def test_readme_results_match_committed_reports() -> None:
    assert not update_readme(REPO_ROOT, write=False), "README is stale: run `medml readme`"


def test_every_image_in_readme_exists() -> None:
    text = (REPO_ROOT / "README.md").read_text()
    sources = re.findall(r'<img src="([^"]+)"', text) + re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert sources
    for source in sources:
        assert (REPO_ROOT / source).is_file(), source


def test_check_flag_reports_up_to_date() -> None:
    result = CliRunner().invoke(app, ["readme", "--check"])
    assert result.exit_code == 0, result.output


def test_replace_section_only_touches_the_marked_block() -> None:
    text = f"intro\n{START}\nold\n{END}\noutro\n"
    assert replace_section(text, "new") == f"intro\n{START}\nnew\n{END}\noutro\n"
    with pytest.raises(ValueError, match="markers"):
        replace_section("no markers here", "new")


def test_figure_needs_the_file(tmp_path: Path) -> None:
    (tmp_path / "fig.png").write_bytes(b"png")
    html = "\n".join(figure(tmp_path, "fig.png", "alt", "cap", width=60))
    assert '<img src="fig.png" alt="alt" width="60%">' in html
    assert "*cap*" in html
    with pytest.raises(FileNotFoundError, match="report stage"):
        figure(tmp_path, "missing.png", "alt", "cap")
