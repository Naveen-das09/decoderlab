"""Tests for latency/backlog profiling, extended RunStore tables, and Slurm HPC emit/merge."""

from __future__ import annotations

from pathlib import Path

from decoderlab.bench.latency import (
    benchmark_classical_latency,
    benchmark_onnx_latency,
    compute_backlog_ratios,
)
from decoderlab.codes.registry import build_code
from decoderlab.hpc.slurm import SlurmEmitConfig, emit_slurm_scripts, merge_hpc_bundle
from decoderlab.models.graph import extract_tanner_orbit_graph
from decoderlab.models.mpnn import EquivariantMPNN
from decoderlab.quantization.onnx_export import export_model_to_onnx
from decoderlab.schemas import CodeConfig, DecoderConfig, NoiseConfig
from decoderlab.store.catalog import RunStore


def test_backlog_ratios_and_onnx_classical_latency_profiling(tmp_path: Path) -> None:
    ratios = compute_backlog_ratios(50.0, rounds=1)
    assert ratios["superconducting"] == 50.0
    assert ratios["trapped_ion"] == 0.5
    assert ratios["neutral_atom"] == 0.05

    bb18_cfg = CodeConfig(family="bb", preset="bb18")
    bb18 = build_code(bb18_cfg)
    model = EquivariantMPNN(extract_tanner_orbit_graph(bb18), hidden_dim=16, num_iters=2)
    onnx_path = export_model_to_onnx(model, tmp_path / "bb18_fp32.onnx")

    prof_onnx = benchmark_onnx_latency(
        suite_id="lat_test",
        code_config=bb18_cfg,
        onnx_path=onnx_path,
        precision="fp32",
        num_checks=int(bb18.hz.shape[0]),
        num_data=bb18.n,
        batch_size=1,
        warmup_iters=5,
        measure_iters=25,
    )
    assert prof_onnx.latency.p99_us > 0.0
    assert prof_onnx.model_size_kb > 0.0
    assert set(prof_onnx.backlog_ratios) == {"superconducting", "trapped_ion", "neutral_atom"}

    prof_cls = benchmark_classical_latency(
        suite_id="lat_test",
        code_config=bb18_cfg,
        noise_config=NoiseConfig(noise_type="depolarizing", p=0.02),
        decoder_config=DecoderConfig(name="bposd", params={"max_iter": 15}),
        warmup_iters=3,
        measure_iters=15,
    )
    assert prof_cls.runtime == "classical_cpu"
    assert prof_cls.latency.p50_us > 0.0


def test_slurm_emit_credential_free_and_hpc_merge(tmp_path: Path) -> None:
    scripts = emit_slurm_scripts(
        SlurmEmitConfig(suite_name="test_hpc", output_dir=tmp_path / "scripts", env_mode="uv")
    )
    assert len(scripts) == 4
    for p in scripts:
        assert p.exists()
        txt = p.read_text(encoding="utf-8")
        assert "password" not in txt.lower()
        assert "ssh" not in txt.lower()

    # Simulate an HPC output directory and merge into target RunStore
    hpc_dir = tmp_path / "hpc_out"
    hpc_store = RunStore(hpc_dir / "catalog.db")
    bb18_cfg = CodeConfig(family="bb", preset="bb18")
    prof = benchmark_classical_latency(
        suite_id="hpc_s",
        code_config=bb18_cfg,
        noise_config=NoiseConfig(noise_type="depolarizing", p=0.02),
        decoder_config=DecoderConfig(name="bposd", params={"max_iter": 10}),
        warmup_iters=2,
        measure_iters=10,
    )
    hpc_store.save_latency_profile(prof)

    target_store = RunStore(tmp_path / "local" / "catalog.db")
    merged = merge_hpc_bundle(hpc_dir, target_store)
    assert merged["latency_profiles"] == 1
    assert len(target_store.list_latency_profiles(suite_id="hpc_s")) == 1
