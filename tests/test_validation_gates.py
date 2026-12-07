"""Tests for Wilson intervals, zero-failure upper bounds, and G0-G3 validation gates."""

from __future__ import annotations

import numpy as np

from decoderlab.codes.registry import build_code
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.schemas import CodeConfig, DecoderConfig, LatencySummary, NoiseConfig, RunRecord
from decoderlab.validation.gates import run_gate_g0, run_gate_g1, run_gate_g2, run_gate_g3
from decoderlab.validation.stats import combined_css_ler, wilson_ci, zero_failure_upper_bound


def test_wilson_ci_and_zero_failure_upper_bound_edge_cases() -> None:
    lo0, hi0 = wilson_ci(0, 10_000)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.001
    ub = zero_failure_upper_bound(10_000)
    assert np.isclose(ub, -np.log(0.05) / 10_000, rtol=1e-3)

    lo_all, hi_all = wilson_ci(100, 100)
    assert 0.95 < lo_all < 1.0 and hi_all == 1.0

    g3_zero = run_gate_g3(0, 1000)
    assert g3_zero["is_upper_bound"] is True
    assert g3_zero["upper_bound"] > 0.0
    assert np.isfinite(np.log10(g3_zero["upper_bound"]))


def test_combined_css_ler_formula() -> None:
    assert np.isclose(combined_css_ler(0.1, 0.2), 1.0 - 0.9 * 0.8)


def test_gates_g0_and_g1_pass_on_valid_bb18() -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    g0 = run_gate_g0(bb18)
    assert g0.gate == "G0" and g0.passed is True

    built = build_stim_circuit(bb18, NoiseConfig(noise_type="depolarizing", p=0.0))
    g1 = run_gate_g1(bb18, built)
    assert g1.gate == "G1" and g1.passed is True


def test_gate_g2_flags_mismatched_protocols() -> None:
    r1 = RunRecord(
        run_id="r1",
        suite_id="s1",
        git_sha="abc",
        stim_version="1.0",
        hardware_spec="cpu",
        simulation_mode="code_capacity",
        basis="Z",
        rounds=1,
        code_config=CodeConfig(family="bb", preset="bb18"),
        noise_config=NoiseConfig(noise_type="depolarizing", p=0.02),
        decoder_config=DecoderConfig(name="bposd"),
        circuit_hash="h1",
        dem_hash="d1",
        rng_seed=42,
        num_shots=100,
        num_logical_errors=5,
        logical_error_rate=0.05,
        ci_low=0.02,
        ci_high=0.11,
        is_upper_bound=False,
        latency=LatencySummary(mean_us=10.0, p50_us=9.0, p95_us=14.0, p99_us=18.0),
    )
    r2 = r1.model_copy(update={"run_id": "r2", "rounds": 3})
    g2_ok = run_gate_g2([r1, r1])
    g2_mismatch = run_gate_g2([r1, r2])
    assert g2_ok.passed is True
    assert g2_mismatch.passed is False
    assert "rounds" in g2_mismatch.detail
