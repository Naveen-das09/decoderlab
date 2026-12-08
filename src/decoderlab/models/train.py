"""PyTorch FP32 and INT8-QAT training pipeline for EquivariantMPNN and StandardMPNN."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from decoderlab.codes.base import CodeInstance
from decoderlab.models.graph import extract_tanner_orbit_graph
from decoderlab.models.mpnn import EquivariantMPNN, StandardMPNN
from decoderlab.noise.dataset import sample_dataset
from decoderlab.schemas import NoiseConfig

LossType = Literal["bce", "syndrome_bce", "degeneracy_aware"]


def soft_xor_parity(matrix: torch.Tensor, bit_probs: torch.Tensor) -> torch.Tensor:
    """Differentiable exact soft-XOR parity probabilities for binary matrix A [M, N] & p [B, N].

    Returns P((A @ c) mod 2 == 1) in [0, 1]^{B x M} using spin product 0.5 * (1 - prod(1 - 2p)).
    """
    spins = 1.0 - 2.0 * bit_probs  # [B, N] in [-1, 1]
    # Broadcast: factors[b, m, n] = spins[b, n] if A[m, n] == 1 else 1.0
    a_exp = matrix.unsqueeze(0)  # [1, M, N]
    factors = 1.0 - a_exp + a_exp * spins.unsqueeze(1)  # [B, M, N]
    return 0.5 * (1.0 - torch.prod(factors, dim=-1))


def compute_qec_loss(
    logits: torch.Tensor,
    target_errors: torch.Tensor,
    h_mat: torch.Tensor,
    l_mat: torch.Tensor,
    *,
    loss_type: LossType = "syndrome_bce",
    syndrome_weight: float = 0.5,
    logical_weight: float = 1.0,
    bce_weight: float = 0.25,
) -> torch.Tensor:
    """Compute conventional BCE, syndrome-consistent BCE, or degeneracy-aware QEC coset loss."""
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target_errors)
    if loss_type == "bce":
        return bce

    probs = torch.sigmoid(logits)
    # Residual flip probability r = e XOR p => 1 - 2r = (1 - 2e)(1 - 2p)
    residual_probs = target_errors + probs - 2.0 * target_errors * probs
    syn_violation = soft_xor_parity(h_mat, residual_probs).mean()

    if loss_type == "syndrome_bce":
        return bce + syndrome_weight * syn_violation

    # Degeneracy-aware loss: invariant to stabilizer equivalence (e' = e XOR g, H g = 0, L g = 0)
    logical_violation = soft_xor_parity(l_mat, residual_probs).mean()
    return syndrome_weight * syn_violation + logical_weight * logical_violation + bce_weight * bce


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparameters for offline neural decoder training (FP32 + optional INT8-QAT)."""

    arch: Literal["equivariant_mpnn", "standard_mpnn"] = "equivariant_mpnn"
    hidden_dim: int = 32
    num_iters: int = 4
    train_shots: int = 4000
    val_shots: int = 800
    epochs: int = 12
    batch_size: int = 128
    lr: float = 3e-3
    p_values: tuple[float, ...] = (0.02, 0.04, 0.06, 0.08)
    seed: int = 42
    qat: bool = False
    loss_type: LossType = "syndrome_bce"
    syndrome_weight: float = 0.5
    logical_weight: float = 1.0
    bce_weight: float = 0.25
    device: str = "cpu"


@dataclass
class TrainMetrics:
    """Recorded training & validation convergence summary."""

    final_train_loss: float
    best_val_loss: float
    val_bit_accuracy: float
    val_syndrome_consistency: float
    num_params: int
    epochs_run: int
    qat: bool
    loss_type: LossType = "syndrome_bce"


def _build_mixed_noise_tensors(
    code: CodeInstance,
    basis: Literal["X", "Z"],
    p_values: tuple[float, ...],
    total_shots: int,
    seed: int,
    split_id: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    per_p = max(1, total_shots // len(p_values))
    syns: list[np.ndarray] = []
    llrs: list[np.ndarray] = []
    errs: list[np.ndarray] = []
    for idx, p in enumerate(p_values):
        ds = sample_dataset(
            code,
            NoiseConfig(noise_type="depolarizing", p=p),
            shots=per_p,
            seed=seed + idx * 97,
            simulation_mode="code_capacity",
            basis=basis,
            split_id=split_id,
        )
        assert ds.errors is not None
        syns.append(ds.syndromes.astype(np.float32))
        llrs.append(ds.channel_llrs.astype(np.float32))
        errs.append(ds.errors.astype(np.float32))
    return (
        torch.from_numpy(np.vstack(syns)),
        torch.from_numpy(np.vstack(llrs)),
        torch.from_numpy(np.vstack(errs)),
    )


def train_mpnn(
    code: CodeInstance,
    basis: Literal["X", "Z"] = "Z",
    config: TrainConfig | None = None,
    init_model: EquivariantMPNN | StandardMPNN | None = None,
) -> tuple[EquivariantMPNN | StandardMPNN, TrainMetrics]:
    """Train EquivariantMPNN or StandardMPNN on multi-rate LLR-conditioned code-capacity shots."""
    cfg = config or TrainConfig()
    torch.manual_seed(cfg.seed)
    device = torch.device(cfg.device)
    graph = extract_tanner_orbit_graph(code, basis=basis)

    model: EquivariantMPNN | StandardMPNN
    if init_model is not None:
        # Deep-copy so QAT fine-tuning never mutates the caller's FP32 model in place.
        model = copy.deepcopy(init_model)
    elif cfg.arch == "equivariant_mpnn":
        model = EquivariantMPNN(graph, hidden_dim=cfg.hidden_dim, num_iters=cfg.num_iters)
    else:
        model = StandardMPNN(graph, hidden_dim=cfg.hidden_dim, num_iters=cfg.num_iters)

    model.qat_active = cfg.qat
    model = model.to(device)

    h_np = code.hz if basis == "Z" else code.hx
    l_np = code.lz if basis == "Z" else code.lx
    h_t = torch.from_numpy(h_np.astype(np.float32)).to(device)
    l_t = torch.from_numpy(l_np.astype(np.float32)).to(device)

    tr_syn, tr_llr, tr_err = _build_mixed_noise_tensors(
        code, basis, cfg.p_values, cfg.train_shots, cfg.seed, "train"
    )
    va_syn, va_llr, va_err = _build_mixed_noise_tensors(
        code, basis, cfg.p_values, cfg.val_shots, cfg.seed + 10_000, "val"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    n_train = tr_syn.shape[0]
    best_val_loss = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    final_train_loss = 0.0

    for _epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            s_b = tr_syn[idx].to(device)
            l_b = tr_llr[idx].to(device)
            e_b = tr_err[idx].to(device)
            optimizer.zero_grad()
            logits = model(s_b, l_b)
            loss = compute_qec_loss(
                logits,
                e_b,
                h_t,
                l_t,
                loss_type=cfg.loss_type,
                syndrome_weight=cfg.syndrome_weight,
                logical_weight=cfg.logical_weight,
                bce_weight=cfg.bce_weight,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        final_train_loss = epoch_loss / max(1, steps)

        model.eval()
        with torch.no_grad():
            val_logits = model(va_syn.to(device), va_llr.to(device))
            val_loss = float(
                compute_qec_loss(
                    val_logits,
                    va_err.to(device),
                    h_t,
                    l_t,
                    loss_type=cfg.loss_type,
                    syndrome_weight=cfg.syndrome_weight,
                    logical_weight=cfg.logical_weight,
                    bce_weight=cfg.bce_weight,
                ).item()
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_preds = (torch.sigmoid(model(va_syn.to(device), va_llr.to(device))) > 0.5).float()
        bit_acc = float((val_preds == va_err.to(device)).float().mean().item())
        pred_syn = torch.matmul(val_preds, h_t.T) % 2.0
        syn_match = (pred_syn == va_syn.to(device)).all(dim=-1).float().mean().item()

    metrics = TrainMetrics(
        final_train_loss=final_train_loss,
        best_val_loss=best_val_loss,
        val_bit_accuracy=bit_acc,
        val_syndrome_consistency=float(syn_match),
        num_params=model.num_trainable_params(),
        epochs_run=cfg.epochs,
        qat=cfg.qat,
        loss_type=cfg.loss_type,
    )
    return model.cpu(), metrics
