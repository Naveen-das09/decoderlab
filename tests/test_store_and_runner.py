"""Tests for SQLite+Parquet RunStore and multi-basis experiment recipe runner."""

from __future__ import annotations

from pathlib import Path

from decoderlab.runner.sweep import run_experiment_recipe
from decoderlab.schemas import CodeConfig, DecoderConfig, ExperimentRecipe, NoiseConfig
from decoderlab.store.catalog import RunStore


def test_run_recipe_persists_runs_and_shot_reservoir_idempotently(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "catalog.db")
    recipe = ExperimentRecipe(
        suite_id="test_suite",
        code=CodeConfig(family="bb", preset="bb18"),
        simulation_mode="code_capacity",
        basis="Z",
        rounds=1,
        noise_sweep=[
            NoiseConfig(noise_type="depolarizing", p=0.01),
            NoiseConfig(noise_type="depolarizing", p=0.05),
        ],
        decoders=[DecoderConfig(name="bposd", params={"max_iter": 15, "osd_order": 0})],
        shots_per_point=100,
        seed=42,
    )
    runs = run_experiment_recipe(recipe, store)
    assert len(runs) == 2
    assert all(r.validated for r in runs)
    assert len(store.list_runs(suite_id="test_suite")) == 2

    runs_again = run_experiment_recipe(recipe, store)
    assert len(store.list_runs(suite_id="test_suite")) == 4
    first_shots = store.load_shots(runs[1].run_id)
    assert 0 < len(first_shots) <= 200
    assert first_shots[0]["mode"] == "code_capacity"
    assert runs[0].circuit_hash == runs_again[0].circuit_hash


def test_z_biased_recipe_auto_expands_both_bases_and_css_record(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "catalog.db")
    recipe = ExperimentRecipe(
        suite_id="bias_suite",
        code=CodeConfig(family="surface", distance=3),
        simulation_mode="code_capacity",
        basis="Z",
        rounds=1,
        noise_sweep=[NoiseConfig(noise_type="z_biased", p=0.04, eta=10.0)],
        decoders=[DecoderConfig(name="bposd", params={"max_iter": 15, "osd_order": 0})],
        shots_per_point=80,
        seed=11,
    )
    runs = run_experiment_recipe(recipe, store)
    bases = {r.basis for r in runs}
    assert bases == {"X", "Z", "CSS"}
