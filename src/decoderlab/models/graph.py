"""Tanner graph tensor extraction with per-orbit binary adjacency matrices."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from decoderlab.codes.base import CodeInstance


@dataclass(frozen=True)
class TannerOrbitGraph:
    """Static Tanner graph structure decomposed into K automorphism-orbit adjacency matrices."""

    code_name: str
    basis: Literal["X", "Z"]
    num_checks: int
    num_data: int
    num_orbits: int
    adj_c2v: np.ndarray  # shape (K, N, M), float32: maps check -> data along orbit k
    adj_v2c: np.ndarray  # shape (K, M, N), float32: maps data -> check along orbit k
    edge_check_idx: np.ndarray  # shape (E,), int64
    edge_data_idx: np.ndarray  # shape (E,), int64
    edge_orbit_idx: np.ndarray  # shape (E,), int64


def extract_tanner_orbit_graph(
    code: CodeInstance,
    basis: Literal["X", "Z"] = "Z",
) -> TannerOrbitGraph:
    """Extract per-orbit adjacency tensors for the CSS sector protecting `basis`."""
    # Z-memory detects X errors with Z-checks (H_z); X-memory detects Z errors with X-checks (H_x).
    check_type: Literal["X", "Z"] = "Z" if basis == "Z" else "X"
    h_mat = code.hz if basis == "Z" else code.hx
    num_checks = int(h_mat.shape[0])
    num_data = code.n
    num_orbits = code.num_z_orbits if basis == "Z" else code.num_x_orbits

    sector_edges = [e for e in code.edges if e.check_type == check_type]
    adj_c2v = np.zeros((num_orbits, num_data, num_checks), dtype=np.float32)
    adj_v2c = np.zeros((num_orbits, num_checks, num_data), dtype=np.float32)

    e_check: list[int] = []
    e_data: list[int] = []
    e_orb: list[int] = []
    for edge in sector_edges:
        adj_c2v[edge.orbit_id, edge.data_idx, edge.check_idx] = 1.0
        adj_v2c[edge.orbit_id, edge.check_idx, edge.data_idx] = 1.0
        e_check.append(edge.check_idx)
        e_data.append(edge.data_idx)
        e_orb.append(edge.orbit_id)

    return TannerOrbitGraph(
        code_name=code.name,
        basis=basis,
        num_checks=num_checks,
        num_data=num_data,
        num_orbits=num_orbits,
        adj_c2v=adj_c2v,
        adj_v2c=adj_v2c,
        edge_check_idx=np.asarray(e_check, dtype=np.int64),
        edge_data_idx=np.asarray(e_data, dtype=np.int64),
        edge_orbit_idx=np.asarray(e_orb, dtype=np.int64),
    )
