"""PyTorch FP32 and INT8-QAT training pipeline for EquivariantMPNN and StandardMPNN."""

from __future__ import annotations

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
    device: str = "cpu"


@dataclass
class TrainMetrics:
    """Recorded training & validation convergence summary."""

    final_train_loss: float
    best_val_loss: float
    val_bit_accuracy: float
    num_params: int
    epochs_run: int
    qat: bool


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
        model = init_model
    elif cfg.arch == "equivariant_mpnn":
        model = EquivariantMPNN(graph, hidden_dim=cfg.hidden_dim, num_iters=cfg.num_iters)
    else:
        model = StandardMPNN(graph, hidden_dim=cfg.hidden_dim, num_iters=cfg.num_iters)

    model.qat_active = cfg.qat
    model = model.to(device)

    tr_syn, tr_llr, tr_err = _build_mixed_noise_tensors(
        code, basis, cfg.p_values, cfg.train_shots, cfg.seed, "train"
    )
    va_syn, va_llr, va_err = _build_mixed_noise_tensors(
        code, basis, cfg.p_values, cfg.val_shots, cfg.seed + 10_000, "val"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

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
            loss = criterion(logits, e_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        final_train_loss = epoch_loss / max(1, steps)

        model.eval()
        with torch.no_grad():
            val_logits = model(va_syn.to(device), va_llr.to(device))
            val_loss = float(criterion(val_logits, va_err.to(device)).item())
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_preds = (torch.sigmoid(model(va_syn.to(device), va_llr.to(device))) > 0.5).float()
        bit_acc = float((val_preds == va_err.to(device)).float().mean().item())

    metrics = TrainMetrics(
        final_train_loss=final_train_loss,
        best_val_loss=best_val_loss,
        val_bit_accuracy=bit_acc,
        num_params=model.num_trainable_params(),
        epochs_run=cfg.epochs,
        qat=cfg.qat,
    )
    return model.cpu(), metrics
