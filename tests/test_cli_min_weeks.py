"""`--min-weeks` must reach the SNF step, not only the temporal view step."""

import ast
from pathlib import Path

import pytest
from typer.testing import CliRunner

import vir.cli as cli_module
from vir.cli import app

runner = CliRunner()

SNF_NOTEBOOK = cli_module.PROJ_ROOT / "notebooks" / "model_similarity_network_fusion.py"


@pytest.fixture
def notebook_calls(monkeypatch) -> dict[str, list[str]]:
    """Arguments each notebook was launched with, keyed by notebook file name."""
    calls: dict[str, list[str]] = {}

    def record(notebook_path: Path, args: list[str]) -> int:
        calls[Path(notebook_path).name] = args
        return 0

    monkeypatch.setattr(cli_module, "run_marimo_notebook", record)
    return calls


def _option_value(args: list[str], option: str) -> str | None:
    if option not in args:
        return None
    return args[args.index(option) + 1]


def test_model_snf_forwards_min_weeks(notebook_calls):
    runner.invoke(
        app, ["model", "snf", "--dataset", "anápolis", "--adapter", "datasus", "--min-weeks", "8"]
    )

    snf_args = notebook_calls[SNF_NOTEBOOK.name]
    assert _option_value(snf_args, "--min-weeks") == "8"


def test_pipeline_run_forwards_min_weeks_to_snf(notebook_calls, monkeypatch, tmp_path):
    (tmp_path / "cleaned_datasus_anápolis.parquet").touch()
    monkeypatch.setattr(cli_module, "INTERIM_DATA_DIR", tmp_path)

    result = runner.invoke(
        app, ["pipeline", "run", "Anápolis", "--skip-clean", "--min-weeks", "8"]
    )

    assert result.exit_code == 0
    snf_args = notebook_calls[SNF_NOTEBOOK.name]
    assert _option_value(snf_args, "--min-weeks") == "8"


def _temporal_view_param_keys(notebook: Path) -> set[str]:
    """Keys of the ``params`` dict the notebook passes to ``TemporalView(...)``."""
    tree = ast.parse(notebook.read_text())
    keys: set[str] = set()
    for node in ast.walk(tree):
        is_temporal_view_call = (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "TemporalView"
        )
        if not is_temporal_view_call:
            continue
        for keyword in node.keywords:
            if keyword.arg == "params" and isinstance(keyword.value, ast.Dict):
                keys |= {key.value for key in keyword.value.keys if isinstance(key, ast.Constant)}
    return keys


def test_snf_notebook_reads_min_weeks_and_passes_it_to_the_temporal_view():
    source = SNF_NOTEBOOK.read_text()

    assert 'args.get("min-weeks"' in source
    assert "min_weeks" in _temporal_view_param_keys(SNF_NOTEBOOK)
