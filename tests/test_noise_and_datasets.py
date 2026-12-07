"""Tests for Stim circuit generation, 4 physical noise models, and Parquet datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from decoderlab.codes.registry import build_code
from decoderlab.noise.circuits import build_stim_circuit, expand_bases_for_noise
from decoderlab.noise.dataset import (
    load_dataset_parquet,
    sample_dataset,
    save_dataset_parquet,
)
from decoderlab.schemas import CodeConfig, NoiseConfig


def test_noiseless_circuit_produces_zero_syndromes_and_flips() -> None:
    cases = [
        (CodeConfig(family="surface", distance=3), "circuit_level", 3),
        (CodeConfig(family="bb", preset="bb18"), "code_capacity", 1),
        (CodeConfig(family="bb", preset="bb18"), "phenomenological", 3),
        (CodeConfig(family="hgp", preset="hgp25"), "code_capacity", 1),
    ]
    for cfg, mode, rounds in cases:
        code = build_code(cfg)
        ds = sample_dataset(
            code,
            NoiseConfig(noise_type="depolarizing", p=0.0),
            shots=64,
            seed=42,
            simulation_mode=mode,  # type: ignore[arg-type]
            basis="Z",
            rounds=rounds,
        )
        assert np.all(ds.syndromes == 0)
        assert np.all(ds.observables == 0)


def test_circuit_hash_is_deterministic_and_sensitive_to_noise() -> None:
    code = build_code(CodeConfig(family="bb", preset="bb18"))
    b1 = build_stim_circuit(code, NoiseConfig(noise_type="depolarizing", p=0.02))
    b2 = build_stim_circuit(code, NoiseConfig(noise_type="depolarizing", p=0.02))
    b3 = build_stim_circuit(code, NoiseConfig(noise_type="depolarizing", p=0.03))
    assert b1.circuit_hash == b2.circuit_hash
    assert b1.circuit_hash != b3.circuit_hash


def test_z_biased_noise_enforces_dual_basis_expansion() -> None:
    noise = NoiseConfig(noise_type="z_biased", p=0.05, eta=10.0)
    assert expand_bases_for_noise(noise, "Z", allow_single_basis=False) == ["X", "Z"]
    assert expand_bases_for_noise(noise, "Z", allow_single_basis=True) == ["Z"]
    dep = NoiseConfig(noise_type="depolarizing", p=0.05)
    assert expand_bases_for_noise(dep, "Z") == ["Z"]


def test_heralded_erasure_and_crosstalk_sampling_and_parquet_roundtrip(tmp_path: Path) -> None:
    code = build_code(CodeConfig(family="surface", distance=3))
    ds_erasure = sample_dataset(
        code,
        NoiseConfig(noise_type="erasure", p=0.01, p_erasure=0.15),
        shots=200,
        seed=7,
        simulation_mode="code_capacity",
        basis="Z",
    )
    assert ds_erasure.erasure_masks is not None
    assert ds_erasure.erasure_masks.shape == (200, code.n)
    assert ds_erasure.erasure_masks.sum() > 0
    erased_llrs = ds_erasure.channel_llrs[ds_erasure.erasure_masks.astype(bool)]
    assert np.allclose(erased_llrs, 0.0)

    out = save_dataset_parquet(ds_erasure, tmp_path / "ds.parquet")
    reloaded = load_dataset_parquet(out)
    assert np.array_equal(reloaded.syndromes, ds_erasure.syndromes)
    assert np.array_equal(reloaded.observables, ds_erasure.observables)
    assert np.allclose(reloaded.channel_llrs, ds_erasure.channel_llrs)
    assert reloaded.circuit_hash == ds_erasure.circuit_hash

    ds_xtalk = sample_dataset(
        code,
        NoiseConfig(noise_type="crosstalk", p=0.02, p_crosstalk=0.05),
        shots=100,
        seed=9,
        simulation_mode="code_capacity",
        basis="Z",
    )
    assert ds_xtalk.syndromes.shape[0] == 100
    assert ds_xtalk.errors is not None
    assert np.array_equal((ds_xtalk.errors @ code.hz.T) % 2, ds_xtalk.syndromes)
