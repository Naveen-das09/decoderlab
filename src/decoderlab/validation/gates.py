"""Deterministic scientific validation gates (G0-G3) for QEC codes, circuits, and runs."""

from __future__ import annotations

from typing import Any

import numpy as np

from decoderlab.codes.base import CodeInstance
from decoderlab.codes.gf2 import verify_css_commutation
from decoderlab.noise.circuits import BuiltCircuit
from decoderlab.schemas import GateResult, RunRecord
from decoderlab.validation.stats import wilson_ci, zero_failure_upper_bound


def run_gate_g0(code: CodeInstance) -> GateResult:
    """G0: Verify CSS commutation H_x H_z^T = 0, logical commutation, and L_x L_z^T = I."""
    css_ok = verify_css_commutation(code.hx, code.hz)
    lx_comm = bool(np.all((code.lx.astype(np.int64) @ code.hz.astype(np.int64).T) % 2 == 0))
    lz_comm = bool(np.all((code.lz.astype(np.int64) @ code.hx.astype(np.int64).T) % 2 == 0))
    eye_k = np.eye(code.k, dtype=np.uint8)
    pair_ok = bool(
        np.array_equal((code.lx.astype(np.int64) @ code.lz.astype(np.int64).T) % 2, eye_k)
    )
    passed = css_ok and lx_comm and lz_comm and pair_ok and code.k >= 1
    detail = (
        f"PASS: [[{code.n}, {code.k}, {code.d_nominal}]] CSS algebra and "
        f"{code.k} logical pairs verified"
        if passed
        else (
            f"FAIL: css={css_ok}, lx_comm={lx_comm}, lz_comm={lz_comm}, "
            f"symplectic_pair={pair_ok}, k={code.k}"
        )
    )
    return GateResult(
        gate="G0",
        passed=passed,
        detail=detail,
        metrics={
            "n": code.n,
            "k": code.k,
            "css_commutes": css_ok,
            "logical_pairs_valid": pair_ok,
        },
    )


def run_gate_g1(code: CodeInstance, built: BuiltCircuit, shots: int = 64) -> GateResult:
    """G1: Verify a noiseless circuit produces zero detector events and zero logical flips."""
    sampler = built.circuit.compile_detector_sampler(seed=0)
    det_events, obs_flips = sampler.sample(shots=shots, separate_observables=True)
    det_count = int(np.sum(det_events))
    obs_count = int(np.sum(obs_flips))
    passed = det_count == 0 and obs_count == 0
    detail = (
        f"PASS: 0 detector events and 0 logical flips across {shots} noiseless shots"
        if passed
        else f"FAIL: observed {det_count} detector events and {obs_count} logical flips at p=0"
    )
    return GateResult(
        gate="G1",
        passed=passed,
        detail=detail,
        metrics={"shots": shots, "detector_events": det_count, "logical_flips": obs_count},
    )


def run_gate_g2(runs: list[RunRecord]) -> GateResult:
    """G2: Audit protocol consistency across compared runs (mode, basis, rounds, code, noise)."""
    if len(runs) <= 1:
        return GateResult(
            gate="G2",
            passed=True,
            detail="PASS: single run or empty set — protocol matched",
            metrics={"mismatched_fields": []},
        )

    mismatches: list[str] = []
    if len({r.simulation_mode for r in runs}) > 1:
        mismatches.append("simulation_mode")
    if len({r.basis for r in runs}) > 1:
        mismatches.append("basis")
    if len({r.rounds for r in runs}) > 1:
        mismatches.append("rounds")
    if len({r.code_config.model_dump_json() for r in runs}) > 1:
        mismatches.append("code_config")
    if len({r.noise_config.noise_type for r in runs}) > 1:
        mismatches.append("noise_type")

    passed = len(mismatches) == 0
    detail = (
        f"PASS: all {len(runs)} runs share matched protocol"
        if passed
        else f"UNMATCHED PROTOCOL WARNING: compared runs differ on {', '.join(mismatches)}"
    )
    return GateResult(
        gate="G2",
        passed=passed,
        detail=detail,
        metrics={"num_runs": len(runs), "mismatched_fields": mismatches},
    )


def run_gate_g3(failures: int, shots: int, confidence: float = 0.95) -> dict[str, Any]:
    """G3: Compute block logical error rate, Wilson CI, and zero-failure upper-bound marker."""
    ler = failures / shots
    ci_low, ci_high = wilson_ci(failures, shots, confidence=confidence)
    is_ub = failures == 0
    ub = zero_failure_upper_bound(shots, confidence=confidence) if is_ub else None
    gate = GateResult(
        gate="G3",
        passed=True,
        detail=(
            f"PASS: 0/{shots} failures -> upper bound {ub:.3e} (95%)"
            if is_ub and ub is not None
            else (
                f"PASS: {failures}/{shots} block LER={ler:.4e} "
                f"(95% CI [{ci_low:.4e}, {ci_high:.4e}])"
            )
        ),
        metrics={"failures": failures, "shots": shots, "is_upper_bound": is_ub},
    )
    return {
        "logical_error_rate": ler,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "is_upper_bound": is_ub,
        "upper_bound": ub,
        "gate": gate,
    }
