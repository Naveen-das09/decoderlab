"""End-to-end CLI tests for `decoderlab code inspect`, `run`, and `compare`."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from decoderlab.cli import app

runner = CliRunner()
REPO_ROOT = Path(__file__).resolve().parent.parent


def test_cli_code_inspect_bb72_shows_g0_pass_and_orbits() -> None:
    res = runner.invoke(app, ["code", "inspect", "--code", "bb72"])
    assert res.exit_code == 0, res.stdout
    assert "72" in res.stdout and "12" in res.stdout
    assert "G0" in res.stdout and "PASS" in res.stdout
    assert "6 / 6" in res.stdout


def test_cli_code_list_runs() -> None:
    res = runner.invoke(app, ["code", "list"])
    assert res.exit_code == 0, res.stdout
    assert "bb72" in res.stdout and "hgp25" in res.stdout


def test_cli_run_and_compare_json_and_latex(tmp_path: Path) -> None:
    db_path = tmp_path / "catalog.db"
    recipe_path = REPO_ROOT / "recipes" / "bb18_code_capacity.yaml"
    res_run = runner.invoke(app, ["run", "--config", str(recipe_path), "--db", str(db_path)])
    assert res_run.exit_code == 0, res_run.stdout

    res_json = runner.invoke(
        app, ["compare", "--db", str(db_path), "--suite", "bb18_quickstart", "--format", "json"]
    )
    assert res_json.exit_code == 0, res_json.stdout
    payload = json.loads(res_json.stdout)
    assert len(payload["runs"]) == 4
    assert payload["gate_g2"]["passed"] is True

    res_latex = runner.invoke(
        app, ["compare", "--db", str(db_path), "--suite", "bb18_quickstart", "--format", "latex"]
    )
    assert res_latex.exit_code == 0, res_latex.stdout
    assert r"\begin{tabular}" in res_latex.stdout


def test_cli_train_bench_and_hpc_emit(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    db_path = tmp_path / "catalog.db"
    res_train = runner.invoke(
        app,
        [
            "train",
            "--code",
            "bb18",
            "--hidden-dim",
            "16",
            "--num-iters",
            "2",
            "--epochs",
            "2",
            "--train-shots",
            "200",
            "--out-dir",
            str(models_dir),
            "--no-qat",
            "--db",
            str(db_path),
        ],
    )
    assert res_train.exit_code == 0, res_train.stdout
    assert "Gate G5=PASS" in res_train.stdout

    res_bench = runner.invoke(
        app,
        [
            "bench-latency",
            "--models-dir",
            str(models_dir),
            "--db",
            str(db_path),
            "--iters",
            "15",
        ],
    )
    assert res_bench.exit_code == 0, res_bench.stdout

    res_hpc = runner.invoke(app, ["hpc-emit", "--out-dir", str(tmp_path / "hpc")])
    assert res_hpc.exit_code == 0, res_hpc.stdout
    assert (tmp_path / "hpc" / "03_bench_gpu_triton.sbatch").exists()
