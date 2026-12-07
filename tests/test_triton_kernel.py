"""Tests for fused Triton/CUDA-Graph orbit-MPNN runner and Gate G5 kernel numerical parity."""

from __future__ import annotations

import torch

from decoderlab.codes.registry import build_code
from decoderlab.kernels.triton_mpnn import FusedEquivariantMPNNRunner, run_gate_g5_kernel_parity
from decoderlab.models.graph import extract_tanner_orbit_graph
from decoderlab.models.mpnn import EquivariantMPNN
from decoderlab.schemas import CodeConfig


def test_fused_mpnn_runner_matches_reference_pytorch_and_passes_g5_kernel() -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    graph = extract_tanner_orbit_graph(bb18, basis="Z")
    model = EquivariantMPNN(graph, hidden_dim=32, num_iters=3)

    g5_k = run_gate_g5_kernel_parity(model, bb18, basis="Z", num_samples=8)
    assert g5_k.passed is True
    assert g5_k.metrics["bit_parity"] == 1.0

    runner = FusedEquivariantMPNNRunner(
        model, device="cpu", use_fp16=False, use_cuda_graph=False, batch_size=1
    )
    syn = torch.zeros((1, int(bb18.hz.shape[0])), dtype=torch.float32)
    llr = torch.full((1, bb18.n), 3.0, dtype=torch.float32)
    lat = runner.benchmark_latencies_us(syn, llr, warmup=2, iters=10)
    assert lat.shape == (10,)
    assert float(lat.min()) > 0.0
