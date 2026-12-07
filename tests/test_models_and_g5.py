"""Tests for EquivariantMPNN vs StandardMPNN, Gate G5 equivariance, and BB18->BB72 transfer."""

from __future__ import annotations

import torch

from decoderlab.codes.registry import build_code
from decoderlab.models.graph import extract_tanner_orbit_graph
from decoderlab.models.mpnn import EquivariantMPNN, StandardMPNN
from decoderlab.models.train import TrainConfig, train_mpnn
from decoderlab.schemas import CodeConfig
from decoderlab.validation.gates import run_gate_g5_equivariance


def test_equivariant_mpnn_passes_gate_g5_while_standard_fails() -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    graph = extract_tanner_orbit_graph(bb18, basis="Z")

    eq_model = EquivariantMPNN(graph, hidden_dim=16, num_iters=3)
    std_model = StandardMPNN(graph, hidden_dim=16, num_iters=3)

    g5_eq = run_gate_g5_equivariance(eq_model, bb18, basis="Z")
    g5_std = run_gate_g5_equivariance(std_model, bb18, basis="Z")
    assert g5_eq.passed is True
    assert g5_eq.metrics["max_abs_err"] < 1e-5
    assert g5_std.passed is False


def test_equivariant_mpnn_zero_shot_transfer_bb18_to_bb72_and_param_compression() -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    bb72 = build_code(CodeConfig(family="bb", preset="bb72"))
    g18 = extract_tanner_orbit_graph(bb18, basis="Z")
    g72 = extract_tanner_orbit_graph(bb72, basis="Z")

    eq18 = EquivariantMPNN(g18, hidden_dim=32, num_iters=3)
    eq72 = eq18.transfer_weights_to(g72)
    std72 = StandardMPNN(g72, hidden_dim=32, num_iters=3)

    # Identical parameter count across code sizes, and strictly smaller than StandardMPNN on BB-72
    assert eq18.num_trainable_params() == eq72.num_trainable_params()
    assert eq72.num_trainable_params() < std72.num_trainable_params()

    # Transferred BB-72 model also satisfies exact Z_6 x Z_6 equivariance!
    g5_72 = run_gate_g5_equivariance(eq72, bb72, basis="Z")
    assert g5_72.passed is True

    syn = torch.zeros((2, int(bb72.hz.shape[0])), dtype=torch.float32)
    llr = torch.full((2, bb72.n), 3.0, dtype=torch.float32)
    out = eq72(syn, llr)
    assert out.shape == (2, 72)


def test_train_mpnn_fp32_and_qat_converge_cleanly() -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    cfg = TrainConfig(
        arch="equivariant_mpnn",
        hidden_dim=16,
        num_iters=2,
        train_shots=400,
        val_shots=120,
        epochs=4,
        batch_size=64,
        p_values=(0.02, 0.05),
        seed=42,
    )
    model_fp32, m_fp32 = train_mpnn(bb18, basis="Z", config=cfg)
    assert m_fp32.val_bit_accuracy > 0.90
    assert run_gate_g5_equivariance(model_fp32, bb18, basis="Z").passed is True

    qat_cfg = TrainConfig(**{**cfg.__dict__, "qat": True, "epochs": 2, "lr": 1e-3})
    model_qat, m_qat = train_mpnn(bb18, basis="Z", config=qat_cfg, init_model=model_fp32)
    assert m_qat.qat is True
    assert m_qat.val_bit_accuracy > 0.90
    assert run_gate_g5_equivariance(model_qat, bb18, basis="Z").passed is True
