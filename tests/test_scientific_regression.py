"""Automated scientific regression tests verifying QEC physics, losses, and SDK invariants."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

import decoderlab as dl
from decoderlab.decoders.neural_onnx import ONNXNeuralDecoder
from decoderlab.models.train import TrainConfig, compute_qec_loss, train_mpnn
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.quantization.onnx_export import export_model_to_onnx


def test_exact_weight1_error_correction_across_surface_hgp_and_bb() -> None:
    """Published QEC invariant: d>=3 codes correct every single-qubit error with 0% LER."""
    cases = [
        (
            dl.build_code(dl.CodeConfig(family="surface", distance=3)),
            dl.DecoderConfig(name="mwpm"),
        ),
        (
            dl.build_code(dl.CodeConfig(family="hgp", preset="hgp25")),
            dl.DecoderConfig(name="bposd", params={"max_iter": 30, "osd_order": 0}),
        ),
        (
            dl.build_code(dl.CodeConfig(family="bb", preset="bb18")),
            dl.DecoderConfig(name="bposd", params={"max_iter": 30, "osd_order": 0}),
        ),
    ]
    for code, dcfg in cases:
        built = build_stim_circuit(code, dl.NoiseConfig(p=0.02), basis="Z")
        dec = dl.build_decoder(dcfg)
        dec.prepare(code, built)

        errors = np.eye(code.n, dtype=np.uint8)
        syndromes = ((errors.astype(np.int64) @ code.hz.astype(np.int64).T) % 2).astype(np.uint8)
        true_obs = ((errors.astype(np.int64) @ code.lz.astype(np.int64).T) % 2).astype(np.uint8)
        llrs = np.full((code.n, code.n), 4.0, dtype=np.float32)

        res = dec.decode_batch(syndromes, channel_llrs=llrs)
        assert int(np.sum(np.any(res.observable_preds != true_obs, axis=1))) == 0
        if res.corrections is not None:
            check_syn = (res.corrections.astype(np.int64) @ code.hz.astype(np.int64).T) % 2
            assert np.array_equal(check_syn, syndromes)


def test_surface_code_subthreshold_distance_suppression() -> None:
    """Published QEC benchmark: below threshold (p=0.04), Surface d=5 outperforms d=3 under MWPM."""
    lers: dict[int, float] = {}
    for d in (3, 5):
        code = dl.build_code(dl.CodeConfig(family="surface", distance=d))
        noise = dl.NoiseConfig(noise_type="depolarizing", p=0.04)
        built = build_stim_circuit(code, noise, simulation_mode="code_capacity", basis="Z")
        ds = sample_dataset(code, noise, shots=600, seed=101 + d, basis="Z")
        dec = dl.build_decoder(dl.DecoderConfig(name="mwpm"))
        dec.prepare(code, built)
        res = dec.decode_batch(ds.syndromes, channel_llrs=ds.channel_llrs)
        lers[d] = float(np.mean(np.any(res.observable_preds != ds.observables, axis=1)))
    assert lers[5] < lers[3], (
        f"Expected sub-threshold suppression d=5 ({lers[5]}) < d=3 ({lers[3]})"
    )


def test_degeneracy_aware_loss_is_invariant_to_stabilizer_equivalence() -> None:
    """Degeneracy-aware loss must assign ~0 loss to stabilizer-equivalent error representatives."""
    code = dl.build_code(dl.CodeConfig(family="bb", preset="bb18"))
    h_z = torch.from_numpy(code.hz.astype(np.float32))
    l_z = torch.from_numpy(code.lz.astype(np.float32))

    # Pick a weight-1 error e and a degenerate equivalent e' = e XOR g (g = row 0 of H_X)
    e = np.zeros(code.n, dtype=np.uint8)
    e[2] = 1
    g_stab = code.hx[0].astype(np.uint8)
    e_deg = (e ^ g_stab).astype(np.uint8)
    assert not np.array_equal(e, e_deg)

    target = torch.from_numpy(e[None, :].astype(np.float32))
    logits_exact = torch.from_numpy(np.where(e == 1, 12.0, -12.0)[None, :].astype(np.float32))
    logits_deg = torch.from_numpy(np.where(e_deg == 1, 12.0, -12.0)[None, :].astype(np.float32))

    loss_exact = compute_qec_loss(
        logits_exact, target, h_z, l_z, loss_type="degeneracy_aware", bce_weight=0.0
    )
    loss_deg = compute_qec_loss(
        logits_deg, target, h_z, l_z, loss_type="degeneracy_aware", bce_weight=0.0
    )
    assert float(loss_exact.item()) < 1e-4
    assert float(loss_deg.item()) < 1e-4


def test_qat_does_not_mutate_fp32_model_and_enforces_syndrome_consistency(tmp_path: Path) -> None:
    """Verify QAT deep-copies init_model and enforce_syndrome=True gives 100% Hc=s."""
    code = dl.build_code(dl.CodeConfig(family="bb", preset="bb18"))
    fp32_model, m_fp32 = train_mpnn(
        code,
        basis="Z",
        config=TrainConfig(
            hidden_dim=8,
            num_iters=2,
            train_shots=80,
            val_shots=20,
            epochs=2,
            loss_type="degeneracy_aware",
            seed=7,
        ),
    )
    assert 0.0 <= m_fp32.val_syndrome_consistency <= 1.0
    before_weights = {k: v.detach().clone() for k, v in fp32_model.state_dict().items()}

    _qat_model, _ = train_mpnn(
        code,
        basis="Z",
        config=TrainConfig(
            hidden_dim=8,
            num_iters=2,
            train_shots=80,
            val_shots=20,
            epochs=2,
            qat=True,
            loss_type="syndrome_bce",
            seed=8,
        ),
        init_model=fp32_model,
    )
    # FP32 weights must remain bit-for-bit identical after QAT fine-tuning
    for k, prev in before_weights.items():
        assert torch.equal(prev, fp32_model.state_dict()[k])

    onnx_path = export_model_to_onnx(fp32_model, tmp_path / "bb18_test.onnx")
    built = build_stim_circuit(code, dl.NoiseConfig(p=0.05), basis="Z")
    ds = sample_dataset(code, dl.NoiseConfig(p=0.05), shots=40, seed=19, basis="Z")

    dec = ONNXNeuralDecoder(onnx_path, use_osd=False, enforce_syndrome=True)
    dec.prepare(code, built)
    res = dec.decode_batch(ds.syndromes, channel_llrs=ds.channel_llrs)
    assert res.diagnostics["syndrome_consistency_rate"] == 1.0


def test_adaptive_sampling_and_sdk_plugin_hooks(tmp_path: Path) -> None:
    """Verify adaptive target_failures increases shots at low p and public SDK exports work."""
    store = dl.RunStore(tmp_path / "adaptive.db")
    recipe = dl.ExperimentRecipe(
        suite_id="adaptive_test",
        code=dl.CodeConfig(family="surface", distance=3),
        noise_sweep=[dl.NoiseConfig(p=0.01)],
        decoders=[dl.DecoderConfig(name="mwpm")],
        shots_per_point=50,
        target_failures=10,
        max_shots=200,
        seed=42,
    )
    runs = dl.run_experiment_recipe(recipe, store)
    assert len(runs) == 1
    assert runs[0].num_shots > 50
    assert runs[0].num_shots <= 200
    assert "surface" in dl.list_registered_code_families()
    assert "bposd" in dl.list_registered_decoders()
