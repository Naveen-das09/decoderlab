"""Deterministic simulated QEC dataset generation and Parquet serialization."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from decoderlab.codes.base import CodeInstance
from decoderlab.noise.circuits import (
    build_stim_circuit,
    effective_flip_probability,
)
from decoderlab.schemas import NoiseConfig, SimulationMode


@dataclass
class SampledDataset:
    """Reproducible sampled QEC dataset for benchmarking or neural decoder training."""

    syndromes: np.ndarray
    observables: np.ndarray
    errors: np.ndarray | None
    channel_llrs: np.ndarray
    erasure_masks: np.ndarray | None
    circuit_hash: str
    dem_hash: str
    seed: int
    split_id: str
    simulation_mode: SimulationMode
    basis: Literal["X", "Z"]


def _prob_to_llr(prob: float) -> float:
    p_clip = float(np.clip(prob, 1e-9, 0.5))
    return float(np.log((1.0 - p_clip) / p_clip))


def _sample_code_capacity_arrays(
    code: CodeInstance,
    noise: NoiseConfig,
    shots: int,
    seed: int,
    basis: Literal["X", "Z"],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Sample exact code-capacity errors, syndromes, observables, LLRs, and erasure masks."""
    rng = np.random.default_rng(seed)
    n = code.n
    h_mat = code.hz if basis == "Z" else code.hx
    l_mat = code.lz if basis == "Z" else code.lx

    erasure_masks: np.ndarray | None = None
    p_flip = effective_flip_probability(noise, basis)

    if noise.noise_type == "erasure":
        erasure_masks = (rng.random((shots, n)) < noise.p_erasure).astype(np.uint8)
        bg_flip = effective_flip_probability(
            NoiseConfig(noise_type="depolarizing", p=noise.p), basis
        )
        bg_err = (rng.random((shots, n)) < bg_flip).astype(np.uint8)
        erased_err = (rng.random((shots, n)) < 0.5).astype(np.uint8)
        errors = np.where(erasure_masks == 1, erased_err, bg_err).astype(np.uint8)
        bg_llr = _prob_to_llr(bg_flip) if bg_flip > 0.0 else 20.0
        channel_llrs = np.where(erasure_masks == 1, 0.0, bg_llr).astype(np.float32)
    elif noise.noise_type == "crosstalk":
        base_flip = effective_flip_probability(
            NoiseConfig(noise_type="depolarizing", p=noise.p), basis
        )
        errors = (rng.random((shots, n)) < base_flip).astype(np.uint8)
        if noise.p_crosstalk > 0.0 and n >= 2:
            for q in range(0, n - 1, 2):
                pair_hit = (rng.random(shots) < (noise.p_crosstalk / 2.0)).astype(np.uint8)
                errors[:, q] ^= pair_hit
                errors[:, q + 1] ^= pair_hit
        eff = effective_flip_probability(noise, basis)
        llr_val = _prob_to_llr(eff) if eff > 0.0 else 20.0
        channel_llrs = np.full((shots, n), llr_val, dtype=np.float32)
    else:
        errors = (rng.random((shots, n)) < p_flip).astype(np.uint8)
        llr_val = _prob_to_llr(p_flip) if p_flip > 0.0 else 20.0
        channel_llrs = np.full((shots, n), llr_val, dtype=np.float32)

    syndromes = ((errors.astype(np.int64) @ h_mat.astype(np.int64).T) % 2).astype(np.uint8)
    observables = ((errors.astype(np.int64) @ l_mat.astype(np.int64).T) % 2).astype(np.uint8)
    return syndromes, observables, errors, channel_llrs, erasure_masks


def sample_dataset(
    code: CodeInstance,
    noise: NoiseConfig,
    shots: int,
    seed: int,
    simulation_mode: SimulationMode = "code_capacity",
    basis: Literal["X", "Z"] = "Z",
    rounds: int = 1,
    split_id: str = "eval",
) -> SampledDataset:
    """Sample a reproducible simulated dataset for benchmarking or neural decoder training."""
    built = build_stim_circuit(
        code, noise, simulation_mode=simulation_mode, basis=basis, rounds=rounds
    )

    if simulation_mode == "code_capacity":
        syndromes, observables, errors, channel_llrs, erasure_masks = _sample_code_capacity_arrays(
            code, noise, shots, seed, basis
        )
        return SampledDataset(
            syndromes=syndromes,
            observables=observables,
            errors=errors,
            channel_llrs=channel_llrs,
            erasure_masks=erasure_masks,
            circuit_hash=built.circuit_hash,
            dem_hash=built.dem_hash,
            seed=seed,
            split_id=split_id,
            simulation_mode=simulation_mode,
            basis=basis,
        )

    sampler = built.circuit.compile_detector_sampler(seed=seed)
    det_events, obs_flips = sampler.sample(shots=shots, separate_observables=True)
    syndromes = det_events.astype(np.uint8)
    observables = obs_flips.astype(np.uint8)
    eff = effective_flip_probability(noise, basis)
    llr_val = _prob_to_llr(eff) if eff > 0.0 else 20.0
    channel_llrs = np.full((shots, syndromes.shape[1]), llr_val, dtype=np.float32)
    return SampledDataset(
        syndromes=syndromes,
        observables=observables,
        errors=None,
        channel_llrs=channel_llrs,
        erasure_masks=None,
        circuit_hash=built.circuit_hash,
        dem_hash=built.dem_hash,
        seed=seed,
        split_id=split_id,
        simulation_mode=simulation_mode,
        basis=basis,
    )


def save_dataset_parquet(dataset: SampledDataset, path: Path) -> Path:
    """Persist a SampledDataset to compressed Parquet with full hash & split metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: dict[str, pa.Array] = {
        "syndromes": pa.array(dataset.syndromes.tolist(), type=pa.list_(pa.uint8())),
        "observables": pa.array(dataset.observables.tolist(), type=pa.list_(pa.uint8())),
        "channel_llrs": pa.array(dataset.channel_llrs.tolist(), type=pa.list_(pa.float32())),
    }
    if dataset.errors is not None:
        columns["errors"] = pa.array(dataset.errors.tolist(), type=pa.list_(pa.uint8()))
    if dataset.erasure_masks is not None:
        columns["erasure_masks"] = pa.array(
            dataset.erasure_masks.tolist(), type=pa.list_(pa.uint8())
        )

    meta = {
        "circuit_hash": dataset.circuit_hash,
        "dem_hash": dataset.dem_hash,
        "seed": dataset.seed,
        "split_id": dataset.split_id,
        "simulation_mode": dataset.simulation_mode,
        "basis": dataset.basis,
    }
    table = pa.table(columns)
    existing_meta = table.schema.metadata or {}
    new_meta = {**existing_meta, b"decoderlab_dataset": json.dumps(meta).encode("utf-8")}
    table = table.replace_schema_metadata(new_meta)
    pq.write_table(table, path, compression="zstd")
    return path


def load_dataset_parquet(path: Path) -> SampledDataset:
    """Reload a SampledDataset and its provenance metadata from Parquet."""
    table = pq.read_table(path)
    raw_meta = (table.schema.metadata or {}).get(b"decoderlab_dataset")
    if raw_meta is None:
        raise ValueError(f"Parquet file {path} missing 'decoderlab_dataset' metadata")
    meta = json.loads(raw_meta.decode("utf-8"))

    syndromes = np.asarray(table["syndromes"].to_pylist(), dtype=np.uint8)
    observables = np.asarray(table["observables"].to_pylist(), dtype=np.uint8)
    channel_llrs = np.asarray(table["channel_llrs"].to_pylist(), dtype=np.float32)
    errors = (
        np.asarray(table["errors"].to_pylist(), dtype=np.uint8)
        if "errors" in table.column_names
        else None
    )
    erasure_masks = (
        np.asarray(table["erasure_masks"].to_pylist(), dtype=np.uint8)
        if "erasure_masks" in table.column_names
        else None
    )
    return SampledDataset(
        syndromes=syndromes,
        observables=observables,
        errors=errors,
        channel_llrs=channel_llrs,
        erasure_masks=erasure_masks,
        circuit_hash=meta["circuit_hash"],
        dem_hash=meta["dem_hash"],
        seed=int(meta["seed"]),
        split_id=meta["split_id"],
        simulation_mode=meta["simulation_mode"],
        basis=meta["basis"],
    )
