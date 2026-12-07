"""Multi-channel Symmetry-Equivariant MPNN vs. Standard MPNN neural QEC decoders."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from decoderlab.models.graph import TannerOrbitGraph


def _ste_fake_quant(x: torch.Tensor, clip_val: float = 8.0, num_bits: int = 8) -> torch.Tensor:
    """Symmetric per-tensor fake quantization with Straight-Through Estimator (STE) for QAT."""
    qmax = float((1 << (num_bits - 1)) - 1)
    scale = clip_val / qmax
    clamped = torch.clamp(x, -clip_val, clip_val)
    quantized = torch.round(clamped / scale) * scale
    return clamped + (quantized - clamped).detach()


class OrbitEquivariantLayer(nn.Module):
    """Single message-passing iteration with Linear transforms tied strictly per symmetry orbit.

    Uses pure dense MatMul projections (`A_k @ (H @ W_k)`) so ONNX Runtime executes genuine
    hardware INT8 `QLinearMatMul` while preserving exact automorphism equivariance.
    """

    def __init__(self, hidden_dim: int, num_orbits: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_orbits = num_orbits
        self.c2v_projs = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_orbits)]
        )
        self.v2c_projs = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim, bias=False) for _ in range(num_orbits)]
        )
        self.v_update = nn.Linear(hidden_dim + 1, hidden_dim)
        self.c_update = nn.Linear(hidden_dim + 1, hidden_dim)

    def forward(
        self,
        h_v: torch.Tensor,
        h_c: torch.Tensor,
        llr_feat: torch.Tensor,
        syn_feat: torch.Tensor,
        adj_c2v: torch.Tensor,
        adj_v2c: torch.Tensor,
        qat_active: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Check -> Variable orbit-shared message passing
        msg_v = torch.zeros_like(h_v)
        for k in range(self.num_orbits):
            proj_c = self.c2v_projs[k](h_c)  # [B, M, C]
            msg_v = msg_v + torch.matmul(adj_c2v[k], proj_c)  # [N, M] @ [B, M, C] -> [B, N, C]
        if qat_active:
            msg_v = _ste_fake_quant(msg_v)
        h_v_next = F.relu(h_v + self.v_update(torch.cat([msg_v, llr_feat], dim=-1)))
        if qat_active:
            h_v_next = _ste_fake_quant(h_v_next)

        # Variable -> Check orbit-shared message passing
        msg_c = torch.zeros_like(h_c)
        for k in range(self.num_orbits):
            proj_v = self.v2c_projs[k](h_v_next)  # [B, N, C]
            msg_c = msg_c + torch.matmul(adj_v2c[k], proj_v)  # [M, N] @ [B, N, C] -> [B, M, C]
        if qat_active:
            msg_c = _ste_fake_quant(msg_c)
        h_c_next = F.relu(h_c + self.c_update(torch.cat([msg_c, syn_feat], dim=-1)))
        if qat_active:
            h_c_next = _ste_fake_quant(h_c_next)

        return h_v_next, h_c_next


class EquivariantMPNN(nn.Module):
    """Multi-channel automorphism-equivariant message-passing decoder (`equivariant_mpnn`).

    Satisfies f(g . (s, ell)) == g . f(s, ell) for every orbit-preserving automorphism g.
    """

    arch_name = "equivariant_mpnn"

    def __init__(
        self,
        graph: TannerOrbitGraph,
        hidden_dim: int = 32,
        num_iters: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_iters = num_iters
        self.num_orbits = graph.num_orbits
        self.num_data = graph.num_data
        self.num_checks = graph.num_checks
        self.qat_active = False

        # Non-parameter static graph topology buffers (swappable for zero-shot size transfer)
        self.register_buffer("adj_c2v", torch.from_numpy(graph.adj_c2v))
        self.register_buffer("adj_v2c", torch.from_numpy(graph.adj_v2c))

        self.v_init = nn.Linear(1, hidden_dim)
        self.c_init = nn.Linear(1, hidden_dim)
        self.layers = nn.ModuleList(
            [OrbitEquivariantLayer(hidden_dim, graph.num_orbits) for _ in range(num_iters)]
        )
        self.readout_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, syndrome: torch.Tensor, channel_llrs: torch.Tensor) -> torch.Tensor:
        """Predict per-qubit error log-odds logits [B, N] from (syndrome [B, M], llrs [B, N])."""
        llrs_clamped = torch.clamp(channel_llrs, -12.0, 12.0)
        llr_feat = (llrs_clamped / 6.0).unsqueeze(-1)  # [B, N, 1]
        syn_feat = (1.0 - 2.0 * syndrome).unsqueeze(-1)  # [B, M, 1] in {-1, +1}

        h_v = F.relu(self.v_init(llr_feat))
        h_c = F.relu(self.c_init(syn_feat))

        adj_c2v: torch.Tensor = self.adj_c2v  # type: ignore[assignment]
        adj_v2c: torch.Tensor = self.adj_v2c  # type: ignore[assignment]
        for layer in self.layers:
            h_v, h_c = layer(
                h_v, h_c, llr_feat, syn_feat, adj_c2v, adj_v2c, qat_active=self.qat_active
            )

        hidden_out = F.relu(self.readout_hidden(h_v))
        if self.qat_active:
            hidden_out = _ste_fake_quant(hidden_out)
        delta_logits = self.readout(hidden_out).squeeze(-1)
        # Anchor residual around channel prior (-llr => higher llr -> lower error probability)
        out: torch.Tensor = delta_logits - llrs_clamped
        return out

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def transfer_weights_to(self, target_graph: TannerOrbitGraph) -> EquivariantMPNN:
        """Zero-shot transfer orbit-shared weights to a target code with matching orbit count."""
        if target_graph.num_orbits != self.num_orbits:
            raise ValueError(
                f"Zero-shot transfer requires matching orbit counts: "
                f"source={self.num_orbits}, target={target_graph.num_orbits}"
            )
        target = EquivariantMPNN(target_graph, hidden_dim=self.hidden_dim, num_iters=self.num_iters)
        src_params = {k: v for k, v in self.state_dict().items() if k not in {"adj_c2v", "adj_v2c"}}
        target.load_state_dict(src_params, strict=False)
        return target


class StandardMPNN(nn.Module):
    """Non-equivariant control baseline with node positional embeddings and dense coupling."""

    arch_name = "standard_mpnn"

    def __init__(
        self,
        graph: TannerOrbitGraph,
        hidden_dim: int = 32,
        num_iters: int = 4,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_iters = num_iters
        self.num_orbits = graph.num_orbits
        self.num_data = graph.num_data
        self.num_checks = graph.num_checks
        self.qat_active = False

        # Total binary adjacency (collapsed across orbits) + learned node-positional embeddings
        adj_total = torch.from_numpy(graph.adj_c2v.sum(axis=0))  # [N, M]
        self.register_buffer("adj_c2v_total", adj_total)
        self.register_buffer("adj_v2c_total", adj_total.T.contiguous())

        self.v_pos = nn.Parameter(torch.randn(1, graph.num_data, hidden_dim) * 0.1)
        self.c_pos = nn.Parameter(torch.randn(1, graph.num_checks, hidden_dim) * 0.1)
        # Non-shared per-node mixing weights (scales with code size N & M)
        self.node_mixer = nn.Linear(graph.num_data + graph.num_checks, graph.num_data * hidden_dim)

        self.v_init = nn.Linear(1, hidden_dim)
        self.c_init = nn.Linear(1, hidden_dim)
        self.c2v_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_iters)]
        )
        self.v2c_layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(num_iters)]
        )
        self.readout_hidden = nn.Linear(hidden_dim, hidden_dim)
        self.readout = nn.Linear(hidden_dim, 1)

    def forward(self, syndrome: torch.Tensor, channel_llrs: torch.Tensor) -> torch.Tensor:
        llrs_clamped = torch.clamp(channel_llrs, -12.0, 12.0)
        llr_feat = (llrs_clamped / 6.0).unsqueeze(-1)
        syn_feat = (1.0 - 2.0 * syndrome).unsqueeze(-1)

        # Explicitly breaks permutation/translation equivariance via node positional embeddings
        global_in = torch.cat([syndrome, llrs_clamped / 6.0], dim=-1)
        mixed = self.node_mixer(global_in).view(-1, self.num_data, self.hidden_dim)
        h_v = F.relu(self.v_init(llr_feat) + self.v_pos + 0.25 * mixed)
        h_c = F.relu(self.c_init(syn_feat) + self.c_pos)

        adj_c2v: torch.Tensor = self.adj_c2v_total  # type: ignore[assignment]
        adj_v2c: torch.Tensor = self.adj_v2c_total  # type: ignore[assignment]
        for c2v, v2c in zip(self.c2v_layers, self.v2c_layers, strict=True):
            msg_v = torch.matmul(adj_c2v, c2v(h_c))
            h_v = F.relu(h_v + msg_v)
            if self.qat_active:
                h_v = _ste_fake_quant(h_v)
            msg_c = torch.matmul(adj_v2c, v2c(h_v))
            h_c = F.relu(h_c + msg_c)
            if self.qat_active:
                h_c = _ste_fake_quant(h_c)

        hidden_out = F.relu(self.readout_hidden(h_v))
        if self.qat_active:
            hidden_out = _ste_fake_quant(hidden_out)
        out: torch.Tensor = self.readout(hidden_out).squeeze(-1) - llrs_clamped
        return out

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
