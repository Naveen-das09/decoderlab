"""Stim circuit construction and SHA-256 provenance hashing across 4 physical noise channels."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Literal

import numpy as np
import stim

from decoderlab.codes.base import CodeInstance
from decoderlab.schemas import Basis, NoiseConfig, SimulationMode


@dataclass(frozen=True)
class BuiltCircuit:
    """Compiled Stim circuit together with deterministic SHA-256 circuit and DEM hashes."""

    circuit: stim.Circuit
    circuit_hash: str
    dem_hash: str
    simulation_mode: SimulationMode
    basis: Literal["X", "Z"]
    rounds: int


def expand_bases_for_noise(
    noise: NoiseConfig,
    requested_basis: Basis,
    allow_single_basis: bool = False,
) -> list[Literal["X", "Z"]]:
    """Expand measurement bases, enforcing dual X/Z evaluation for Z-biased noise."""
    if requested_basis == "CSS":
        return ["X", "Z"]
    if noise.noise_type == "z_biased" and not np.isclose(noise.eta, 0.5) and not allow_single_basis:
        return ["X", "Z"]
    return [requested_basis]


def pauli_channel_probs(noise: NoiseConfig) -> tuple[float, float, float]:
    """Return (px, py, pz) single-qubit Pauli probabilities for the configured noise model."""
    p = noise.p
    if p <= 0.0:
        return 0.0, 0.0, 0.0
    if noise.noise_type == "z_biased":
        eta = noise.eta
        pz = p * (eta / (eta + 1.0))
        px = p / (2.0 * (eta + 1.0))
        return px, px, pz
    # Depolarizing, erasure background, and crosstalk base channel
    return p / 3.0, p / 3.0, p / 3.0


def effective_flip_probability(noise: NoiseConfig, basis: Literal["X", "Z"]) -> float:
    """Effective single-qubit flip probability seen by Z-checks (basis='Z') or X-checks ('X')."""
    px, py, pz = pauli_channel_probs(noise)
    base = (px + py) if basis == "Z" else (pz + py)
    if noise.noise_type == "crosstalk" and noise.p_crosstalk > 0.0:
        # Pairwise correlated error flips each participating qubit roughly proportionally
        base = min(0.5, base + 0.5 * noise.p_crosstalk)
    return float(np.clip(base, 0.0, 0.5))


def _append_data_noise(circuit: stim.Circuit, n: int, noise: NoiseConfig) -> None:
    targets = list(range(n))
    if noise.noise_type == "depolarizing":
        if noise.p > 0.0:
            circuit.append("DEPOLARIZE1", targets, noise.p)
    elif noise.noise_type == "z_biased":
        px, py, pz = pauli_channel_probs(noise)
        if px + py + pz > 0.0:
            circuit.append("PAULI_CHANNEL_1", targets, [px, py, pz])
    elif noise.noise_type == "erasure":
        if noise.p_erasure > 0.0:
            circuit.append("HERALDED_ERASE", targets, noise.p_erasure)
        if noise.p > 0.0:
            circuit.append("DEPOLARIZE1", targets, noise.p)
    elif noise.noise_type == "crosstalk":
        if noise.p > 0.0:
            circuit.append("DEPOLARIZE1", targets, noise.p)
        if noise.p_crosstalk > 0.0 and n >= 2:
            for q in range(0, n - 1, 2):
                circuit.append(
                    "CORRELATED_ERROR",
                    [stim.target_x(q), stim.target_x(q + 1)],
                    noise.p_crosstalk / 2.0,
                )
                circuit.append(
                    "CORRELATED_ERROR",
                    [stim.target_z(q), stim.target_z(q + 1)],
                    noise.p_crosstalk / 2.0,
                )


def _build_css_mpp_circuit(
    code: CodeInstance,
    noise: NoiseConfig,
    simulation_mode: SimulationMode,
    basis: Literal["X", "Z"],
    rounds: int,
) -> stim.Circuit:
    """Build a code-capacity or phenomenological Stim circuit for any CSS CodeInstance."""
    circuit = stim.Circuit()
    n = code.n
    h_mat = code.hz if basis == "Z" else code.hx
    l_mat = code.lz if basis == "Z" else code.lx
    num_checks = int(h_mat.shape[0])

    # Coordinate annotations for spacetime inspection
    for q, (x, y) in enumerate(code.data_coords):
        circuit.append("QUBIT_COORDS", [q], [x, y])

    # Prepare eigenstate of the protected basis (+1 for all checks & logicals of this basis)
    circuit.append("R" if basis == "Z" else "RX", list(range(n)))

    p_meas = 0.0
    if simulation_mode == "phenomenological":
        p_meas = noise.p if noise.p_meas is None else noise.p_meas

    num_rounds = 1 if simulation_mode == "code_capacity" else rounds
    check_coords = code.check_z_coords if basis == "Z" else code.check_x_coords
    pauli_target = stim.target_z if basis == "Z" else stim.target_x

    # Track total measurement count to emit exact rec[] indices cleanly (even with HERALDED_ERASE)
    meas_count = 0
    round_check_meas_indices: list[list[int]] = []

    for r_idx in range(num_rounds):
        _append_data_noise(circuit, n, noise)
        if noise.noise_type == "erasure" and noise.p_erasure > 0.0:
            meas_count += n  # HERALDED_ERASE appends n herald measurement bits

        current_indices: list[int] = []
        for c_idx in range(num_checks):
            support = np.flatnonzero(h_mat[c_idx])
            targets: list[stim.GateTarget] = []
            for pos, q_idx in enumerate(support):
                if pos > 0:
                    targets.append(stim.target_combiner())
                targets.append(pauli_target(int(q_idx)))
            if p_meas > 0.0:
                circuit.append("MPP", targets, p_meas)
            else:
                circuit.append("MPP", targets)
            current_indices.append(meas_count)
            meas_count += 1

        # Emit detectors for this round
        for c_idx in range(num_checks):
            cx, cy = check_coords[c_idx]
            cur_offset = current_indices[c_idx] - meas_count
            if r_idx == 0:
                circuit.append("DETECTOR", [stim.target_rec(cur_offset)], [cx, cy, float(r_idx)])
            else:
                prev_offset = round_check_meas_indices[r_idx - 1][c_idx] - meas_count
                circuit.append(
                    "DETECTOR",
                    [stim.target_rec(cur_offset), stim.target_rec(prev_offset)],
                    [cx, cy, float(r_idx)],
                )
        round_check_meas_indices.append(current_indices)
        circuit.append("TICK")

    # Final noiseless data-qubit readout in the protected basis
    circuit.append("M" if basis == "Z" else "MX", list(range(n)))
    final_data_start = meas_count
    meas_count += n

    if simulation_mode == "phenomenological":
        # Final boundary detectors tying last noisy round to noiseless data readout
        last_round = round_check_meas_indices[-1]
        for c_idx in range(num_checks):
            cx, cy = check_coords[c_idx]
            support = np.flatnonzero(h_mat[c_idx])
            recs = [stim.target_rec(last_round[c_idx] - meas_count)]
            recs.extend(stim.target_rec((final_data_start + int(q)) - meas_count) for q in support)
            circuit.append("DETECTOR", recs, [cx, cy, float(num_rounds)])

    # Logical observable records for all k logical operators
    for l_idx in range(int(l_mat.shape[0])):
        support = np.flatnonzero(l_mat[l_idx])
        recs = [stim.target_rec((final_data_start + int(q)) - meas_count) for q in support]
        circuit.append("OBSERVABLE_INCLUDE", recs, l_idx)

    return circuit


def _build_surface_circuit_level(
    code: CodeInstance,
    noise: NoiseConfig,
    basis: Literal["X", "Z"],
    rounds: int,
) -> stim.Circuit:
    if code.d_nominal is None:
        raise ValueError("Surface code requires nominal distance for circuit-level generation")
    task = "surface_code:rotated_memory_z" if basis == "Z" else "surface_code:rotated_memory_x"
    p = noise.p
    if noise.noise_type == "depolarizing":
        return stim.Circuit.generated(
            task,
            distance=code.d_nominal,
            rounds=rounds,
            after_clifford_depolarization=p,
            after_reset_flip_probability=p,
            before_measure_flip_probability=p,
            before_round_data_depolarization=p,
        )
    # Non-depolarizing channels: build clean base circuit and inject data/idle channel per round
    base = stim.Circuit.generated(
        task,
        distance=code.d_nominal,
        rounds=rounds,
        after_clifford_depolarization=0.0,
        after_reset_flip_probability=0.0,
        before_measure_flip_probability=p if noise.p_meas is None else noise.p_meas,
        before_round_data_depolarization=0.0,
    )
    # Inject configured data noise before each TICK on active qubits
    num_qubits = base.num_qubits
    out = stim.Circuit()
    for inst in base:
        if isinstance(inst, stim.CircuitRepeatBlock):
            body = stim.Circuit()
            _append_data_noise(body, num_qubits, noise)
            body += inst.body_copy()
            out.append(stim.CircuitRepeatBlock(inst.repeat_count, body))
        else:
            out.append(inst)
    return out


def compute_circuit_hashes(circuit: stim.Circuit) -> tuple[str, str]:
    """Compute deterministic SHA-256 hashes of the circuit text and its DEM (if non-empty)."""
    circ_hash = hashlib.sha256(str(circuit).encode("utf-8")).hexdigest()[:16]
    try:
        dem = circuit.detector_error_model(
            decompose_errors=False, ignore_decomposition_failures=True
        )
        dem_hash = hashlib.sha256(str(dem).encode("utf-8")).hexdigest()[:16]
    except Exception:
        dem_hash = hashlib.sha256(b"no_dem:" + circ_hash.encode("utf-8")).hexdigest()[:16]
    return circ_hash, dem_hash


def build_stim_circuit(
    code: CodeInstance,
    noise: NoiseConfig,
    simulation_mode: SimulationMode = "code_capacity",
    basis: Literal["X", "Z"] = "Z",
    rounds: int = 1,
) -> BuiltCircuit:
    """Build a deterministic Stim circuit and compute its circuit & DEM SHA-256 hashes."""
    if simulation_mode == "circuit_level":
        if code.family != "surface":
            raise ValueError(
                f"Circuit-level mode in v1 is supported for 'surface' codes, not '{code.family}'. "
                "Use 'code_capacity' or 'phenomenological' for HGP/BB codes."
            )
        circuit = _build_surface_circuit_level(code, noise, basis, rounds)
    else:
        circuit = _build_css_mpp_circuit(code, noise, simulation_mode, basis, rounds)

    c_hash, d_hash = compute_circuit_hashes(circuit)
    effective_rounds = 1 if simulation_mode == "code_capacity" else rounds
    return BuiltCircuit(
        circuit=circuit,
        circuit_hash=c_hash,
        dem_hash=d_hash,
        simulation_mode=simulation_mode,
        basis=basis,
        rounds=effective_rounds,
    )
