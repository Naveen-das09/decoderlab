"""Tests for MWPM, BP+OSD, and BP+LSD decoder adapters and capability boundaries."""

from __future__ import annotations

import numpy as np
import pytest

from decoderlab.codes.registry import build_code
from decoderlab.decoders.base import UnsupportedDecoderError
from decoderlab.decoders.registry import build_decoder
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.schemas import CodeConfig, DecoderConfig, NoiseConfig


def test_mwpm_decodes_surface_and_rejects_bb_qldpc() -> None:
    surface = build_code(CodeConfig(family="surface", distance=3))
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    mwpm = build_decoder(DecoderConfig(name="mwpm", params={"erasure_aware": False}))

    assert mwpm.supports(surface, "circuit_level") is True
    assert mwpm.supports(bb18, "code_capacity") is False

    noise = NoiseConfig(noise_type="depolarizing", p=0.005)
    built = build_stim_circuit(surface, noise, simulation_mode="circuit_level", rounds=3)
    mwpm.prepare(surface, built)
    ds = sample_dataset(
        surface, noise, shots=100, seed=1, simulation_mode="circuit_level", rounds=3
    )
    res = mwpm.decode_batch(ds.syndromes)
    assert res.observable_preds.shape == ds.observables.shape
    assert res.latencies_us.shape == (100,)
    assert np.mean(np.any(res.observable_preds != ds.observables, axis=1)) < 0.2

    built_bb = build_stim_circuit(bb18, noise, simulation_mode="code_capacity")
    with pytest.raises(UnsupportedDecoderError):
        mwpm.prepare(bb18, built_bb)


@pytest.mark.parametrize("decoder_name", ["bposd", "bplsd"])
def test_bposd_and_bplsd_decode_bb18_and_emit_bp_diagnostics(decoder_name: str) -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    noise = NoiseConfig(noise_type="depolarizing", p=0.02)
    built = build_stim_circuit(bb18, noise, simulation_mode="code_capacity", basis="Z")
    ds = sample_dataset(bb18, noise, shots=80, seed=42, simulation_mode="code_capacity", basis="Z")

    dec = build_decoder(DecoderConfig(name=decoder_name, params={"max_iter": 20, "osd_order": 0}))
    assert dec.supports(bb18, "code_capacity") is True
    dec.prepare(bb18, built)
    res = dec.decode_batch(ds.syndromes, channel_llrs=ds.channel_llrs)
    assert res.observable_preds.shape == ds.observables.shape
    assert res.corrections is not None and res.corrections.shape == (80, bb18.n)
    assert "bp_converged" in res.diagnostics
    assert len(res.diagnostics["bp_converged"]) == 80
    block_ler = float(np.mean(np.any(res.observable_preds != ds.observables, axis=1)))
    assert block_ler < 0.25


def test_mwpm_erasure_aware_toggle_runs_cleanly() -> None:
    surface = build_code(CodeConfig(family="surface", distance=3))
    noise = NoiseConfig(noise_type="erasure", p=0.005, p_erasure=0.12)
    built = build_stim_circuit(surface, noise, simulation_mode="code_capacity", basis="Z")
    ds = sample_dataset(
        surface, noise, shots=60, seed=5, simulation_mode="code_capacity", basis="Z"
    )

    dec = build_decoder(DecoderConfig(name="mwpm", params={"erasure_aware": True}))
    dec.prepare(surface, built)
    res = dec.decode_batch(
        ds.syndromes, channel_llrs=ds.channel_llrs, erasure_masks=ds.erasure_masks
    )
    assert res.observable_preds.shape == ds.observables.shape
    assert res.diagnostics["erasure_aware"] is True
