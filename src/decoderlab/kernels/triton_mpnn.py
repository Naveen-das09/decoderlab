"""Custom Python Triton FP16 fused orbit-MPNN kernel + CUDA Graph capture for batch-1 decoding.

On NVIDIA GPUs (Compute Capability >= 7.0 with `decoderlab[gpu]` installed), this module:
1. Fuses all K orbit-shared check<->variable message aggregations and C x C linear projections
   into a single FP16 Triton kernel with FP32 SRAM accumulators.
2. Captures the full T-iteration `EquivariantMPNN` decode loop in a `torch.cuda.CUDAGraph`,
   collapsing T separate Python/CUDA kernel launches down to a single ~3 us graph replay.

On macOS / CPU-only hosts, `HAS_TRITON` is False and the module cleanly exposes the exact
fused-tensor reference path without failing imports.
"""

from __future__ import annotations

import time
from typing import Any, Literal, cast

import numpy as np
import torch
import torch.nn.functional as F

from decoderlab.codes.base import CodeInstance
from decoderlab.models.mpnn import EquivariantMPNN
from decoderlab.schemas import GateResult

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False


def triton_cuda_available() -> bool:
    """Return True iff Triton is installed and a Compute Capability >= 7.0 CUDA GPU is active."""
    if not HAS_TRITON or not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability()
    return major >= 7


if HAS_TRITON:

    @triton.jit
    def _fused_orbit_mpnn_step_kernel(
        h_ptr: Any,
        adj_ptr: Any,
        w_ptr: Any,
        out_ptr: Any,
        n_dst: int,
        n_src: int,
        num_orbits: int,
        hidden_dim: int,
        stride_hb: int,
        stride_hn: int,
        stride_hc: int,
        stride_ak: int,
        stride_ad: int,
        stride_as: int,
        stride_wk: int,
        stride_wi: int,
        stride_wo: int,
        stride_ob: int,
        stride_od: int,
        stride_oc: int,
        BLOCK_C: tl.constexpr,
    ) -> None:
        """Compute out[b, d, :] = sum_k sum_s adj[k, d, s] * (h[b, s, :] @ W[k, :, :]).

        Each program instance computes one (batch b, destination node d) output vector in SRAM
        using FP32 accumulators to preserve numerical stability before storing in FP16.
        """
        pid_b = tl.program_id(0)
        pid_d = tl.program_id(1)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < hidden_dim

        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        for k in range(num_orbits):
            # Aggregate neighbor features in SRAM for orbit k: sum_s adj[k, d, s] * h[b, s, c]
            neigh_h = tl.zeros((BLOCK_C,), dtype=tl.float32)
            for s in range(n_src):
                a_val = tl.load(adj_ptr + k * stride_ak + pid_d * stride_ad + s * stride_as)
                if a_val != 0.0:
                    h_vec = tl.load(
                        h_ptr + pid_b * stride_hb + s * stride_hn + offs_c * stride_hc,
                        mask=mask_c,
                        other=0.0,
                    ).to(tl.float32)
                    neigh_h += a_val.to(tl.float32) * h_vec

            # Multiply aggregated orbit vector by W[k] (stored transposed as [in_c, out_c])
            for c_in in range(hidden_dim):
                h_scalar = tl.sum(tl.where(offs_c == c_in, neigh_h, 0.0), axis=0)
                w_row = tl.load(
                    w_ptr + k * stride_wk + c_in * stride_wi + offs_c * stride_wo,
                    mask=mask_c,
                    other=0.0,
                ).to(tl.float32)
                acc += h_scalar * w_row

        tl.store(
            out_ptr + pid_b * stride_ob + pid_d * stride_od + offs_c * stride_oc,
            acc.to(tl.float16),
            mask=mask_c,
        )


def fused_orbit_message_reference(
    h_src: torch.Tensor,
    adj_stack: torch.Tensor,
    weight_stack: torch.Tensor,
) -> torch.Tensor:
    """Exact mathematical reference for fused orbit-shared message aggregation + projection.

    Args:
        h_src: [B, N_src, C]
        adj_stack: [K, N_dst, N_src]
        weight_stack: [K, C_in, C_out] (PyTorch Linear weights transposed so x @ W matches Linear)
    Returns:
        out: [B, N_dst, C_out]
    """
    # Equivalent to sum_k A_k @ (H_src @ W_k) via single batched einsum
    # First aggregate neighbors per orbit: [B, K, N_dst, C_in]
    agg = torch.einsum("kds,bsc->bkdc", adj_stack.float(), h_src.float())
    out = torch.einsum("bkdc,kco->bdo", agg, weight_stack.float())
    return out.to(h_src.dtype)


def fused_orbit_message_step(
    h_src: torch.Tensor,
    adj_stack: torch.Tensor,
    weight_stack: torch.Tensor,
) -> torch.Tensor:
    """Dispatch to FP16 Triton kernel on CUDA (CC >= 7.0) or exact reference otherwise."""
    if triton_cuda_available() and h_src.is_cuda and h_src.dtype == torch.float16:
        bsz, n_src, hidden_dim = h_src.shape
        num_orbits, n_dst, _ = adj_stack.shape
        out = torch.empty((bsz, n_dst, hidden_dim), device=h_src.device, dtype=torch.float16)
        block_c = 1 << (hidden_dim - 1).bit_length()
        grid = (bsz, n_dst)
        _fused_orbit_mpnn_step_kernel[grid](
            h_src,
            adj_stack,
            weight_stack,
            out,
            n_dst,
            n_src,
            num_orbits,
            hidden_dim,
            h_src.stride(0),
            h_src.stride(1),
            h_src.stride(2),
            adj_stack.stride(0),
            adj_stack.stride(1),
            adj_stack.stride(2),
            weight_stack.stride(0),
            weight_stack.stride(1),
            weight_stack.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            BLOCK_C=block_c,
        )
        return out
    return fused_orbit_message_reference(h_src, adj_stack, weight_stack)


class FusedEquivariantMPNNRunner:
    """Runs an EquivariantMPNN using stacked orbit weights + optional FP16 Triton & CUDA Graphs."""

    def __init__(
        self,
        model: EquivariantMPNN,
        *,
        device: str | None = None,
        use_fp16: bool = True,
        use_cuda_graph: bool = True,
        batch_size: int = 1,
    ) -> None:
        self.device = torch.device(device or ("cuda" if triton_cuda_available() else "cpu"))
        self.dtype = torch.float16 if (use_fp16 and self.device.type == "cuda") else torch.float32
        self.batch_size = batch_size
        self.num_checks = model.num_checks
        self.num_data = model.num_data

        model_eval = model.eval().to(device=self.device, dtype=self.dtype)
        self.adj_c2v: torch.Tensor = cast(torch.Tensor, model_eval.adj_c2v).contiguous()
        self.adj_v2c: torch.Tensor = cast(torch.Tensor, model_eval.adj_v2c).contiguous()
        self.v_init = model_eval.v_init
        self.c_init = model_eval.c_init
        self.readout_hidden = model_eval.readout_hidden
        self.readout = model_eval.readout

        # Pre-stack orbit Linear weights as [K, C_in, C_out] for fused Triton / einsum execution
        self.c2v_weights: list[torch.Tensor] = []
        self.v2c_weights: list[torch.Tensor] = []
        self.v_updates: list[torch.nn.Linear] = []
        self.c_updates: list[torch.nn.Linear] = []
        for raw_layer in model_eval.layers:
            layer = cast(Any, raw_layer)
            w_c2v = torch.stack([p.weight.T.contiguous() for p in layer.c2v_projs], dim=0)
            w_v2c = torch.stack([p.weight.T.contiguous() for p in layer.v2c_projs], dim=0)
            self.c2v_weights.append(w_c2v)
            self.v2c_weights.append(w_v2c)
            self.v_updates.append(cast(torch.nn.Linear, layer.v_update))
            self.c_updates.append(cast(torch.nn.Linear, layer.c_update))

        self._cuda_graph: Any = None
        self._static_syn: torch.Tensor | None = None
        self._static_llr: torch.Tensor | None = None
        self._static_out: torch.Tensor | None = None

        if use_cuda_graph and self.device.type == "cuda":
            self._capture_cuda_graph()

    @torch.no_grad()
    def _forward_impl(self, syndrome: torch.Tensor, channel_llrs: torch.Tensor) -> torch.Tensor:
        llrs_clamped = torch.clamp(channel_llrs, -12.0, 12.0)
        llr_feat = (llrs_clamped / 6.0).unsqueeze(-1)
        syn_feat = (1.0 - 2.0 * syndrome).unsqueeze(-1)

        h_v = F.relu(self.v_init(llr_feat))
        h_c = F.relu(self.c_init(syn_feat))

        for w_c2v, w_v2c, v_upd, c_upd in zip(
            self.c2v_weights, self.v2c_weights, self.v_updates, self.c_updates, strict=True
        ):
            msg_v = fused_orbit_message_step(h_src=h_c, adj_stack=self.adj_c2v, weight_stack=w_c2v)
            h_v = F.relu(h_v + v_upd(torch.cat([msg_v, llr_feat], dim=-1)))
            msg_c = fused_orbit_message_step(h_src=h_v, adj_stack=self.adj_v2c, weight_stack=w_v2c)
            h_c = F.relu(h_c + c_upd(torch.cat([msg_c, syn_feat], dim=-1)))

        hidden_out = F.relu(self.readout_hidden(h_v))
        out: torch.Tensor = self.readout(hidden_out).squeeze(-1) - llrs_clamped
        return out

    def _capture_cuda_graph(self) -> None:
        self._static_syn = torch.zeros(
            (self.batch_size, self.num_checks), device=self.device, dtype=self.dtype
        )
        self._static_llr = torch.full(
            (self.batch_size, self.num_data), 3.0, device=self.device, dtype=self.dtype
        )
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._forward_impl(self._static_syn, self._static_llr)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._static_out = self._forward_impl(self._static_syn, self._static_llr)
        self._cuda_graph = g

    @torch.no_grad()
    def run(self, syndrome: torch.Tensor, channel_llrs: torch.Tensor) -> torch.Tensor:
        """Execute fused forward pass (replaying CUDA Graph when captured on GPU)."""
        syn = syndrome.to(device=self.device, dtype=self.dtype)
        llr = channel_llrs.to(device=self.device, dtype=self.dtype)
        if (
            self._cuda_graph is not None
            and self._static_syn is not None
            and self._static_llr is not None
            and self._static_out is not None
            and syn.shape[0] == self.batch_size
        ):
            self._static_syn.copy_(syn)
            self._static_llr.copy_(llr)
            self._cuda_graph.replay()
            return self._static_out.clone()
        return self._forward_impl(syn, llr)

    @torch.no_grad()
    def benchmark_latencies_us(
        self,
        syndrome: torch.Tensor,
        channel_llrs: torch.Tensor,
        *,
        warmup: int = 20,
        iters: int = 200,
    ) -> np.ndarray:
        """Measure per-call microsecond latencies with proper warmup and CUDA event timing."""
        for _ in range(warmup):
            _ = self.run(syndrome, channel_llrs)

        latencies_us = np.zeros(iters, dtype=np.float64)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            for i in range(iters):
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                start_ev.record()
                _ = self.run(syndrome, channel_llrs)
                end_ev.record()
                torch.cuda.synchronize()
                latencies_us[i] = float(start_ev.elapsed_time(end_ev)) * 1000.0
        else:
            for i in range(iters):
                t0 = time.perf_counter_ns()
                _ = self.run(syndrome, channel_llrs)
                latencies_us[i] = (time.perf_counter_ns() - t0) / 1000.0
        return latencies_us


def run_gate_g5_kernel_parity(
    model: EquivariantMPNN,
    code: CodeInstance,
    basis: Literal["X", "Z"] = "Z",
    num_samples: int = 16,
) -> GateResult:
    """G5 Kernel Parity: Verify fused Triton/CUDA-Graph runner matches reference PyTorch model."""
    rng = np.random.default_rng(2026)
    h_mat = code.hz if basis == "Z" else code.hx
    syn = torch.from_numpy(
        rng.integers(0, 2, size=(num_samples, int(h_mat.shape[0]))).astype(np.float32)
    )
    llr = torch.from_numpy(rng.uniform(0.5, 5.0, size=(num_samples, code.n)).astype(np.float32))

    model_cpu = model.eval().cpu()
    with torch.no_grad():
        ref_out = model_cpu(syn, llr)

    use_gpu = triton_cuda_available()
    runner = FusedEquivariantMPNNRunner(
        model_cpu,
        device="cuda" if use_gpu else "cpu",
        use_fp16=use_gpu,
        use_cuda_graph=use_gpu,
        batch_size=num_samples,
    )
    fused_out = runner.run(syn, llr).cpu().float()
    max_abs_err = float(torch.max(torch.abs(ref_out - fused_out)).item())
    tol = 1e-2 if use_gpu else 1e-4
    parity_match = float(((ref_out > 0) == (fused_out > 0)).float().mean().item())
    passed = max_abs_err < tol and parity_match >= 0.999
    runtime_label = "triton_fp16_cudagraph" if use_gpu else "cpu_fused_reference"
    detail = (
        f"PASS ({runtime_label}): max_abs_err={max_abs_err:.2e} < {tol:.0e}, "
        f"bit_parity={parity_match:.4f}"
        if passed
        else f"FAIL ({runtime_label}): max_abs_err={max_abs_err:.2e}, bit_parity={parity_match:.4f}"
    )
    return GateResult(
        gate="G5_kernel",
        passed=passed,
        detail=detail,
        metrics={
            "runtime": runtime_label,
            "max_abs_err": max_abs_err,
            "tolerance": tol,
            "bit_parity": parity_match,
        },
    )
