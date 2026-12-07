"""Rotated planar surface code constructor with exact plaquette orientation edge orbits."""

from __future__ import annotations

from typing import Any

import numpy as np

from decoderlab.codes.base import (
    CodeAlgebraError,
    CodeFamily,
    CodeInstance,
    TannerEdge,
    finalize_css_code,
)


def build_rotated_surface_code(distance: int) -> CodeInstance:
    """Construct the [[d^2, 1, d]] rotated planar surface code for odd distance d >= 3."""
    if distance < 3 or distance % 2 == 0:
        raise CodeAlgebraError(f"Rotated surface code requires odd distance >= 3, got {distance}")

    d = distance
    n = d * d
    data_coords = [(float(c), float(r)) for r in range(d) for c in range(d)]

    x_plaquettes: list[tuple[list[tuple[int, int]], tuple[float, float], bool]] = []
    z_plaquettes: list[tuple[list[tuple[int, int]], tuple[float, float], bool]] = []

    # Bulk 4-qubit plaquettes
    for pr in range(d - 1):
        for pc in range(d - 1):
            verts = [(pr, pc), (pr, pc + 1), (pr + 1, pc), (pr + 1, pc + 1)]
            center = (pc + 0.5, pr + 0.5)
            if (pr + pc) % 2 == 0:
                x_plaquettes.append((verts, center, False))
            else:
                z_plaquettes.append((verts, center, False))

    # Top Z boundary (pr = -1, even pc) and Bottom Z boundary (pr = d - 1, odd pc)
    for pc in range(0, d - 1, 2):
        z_plaquettes.append(([(0, pc), (0, pc + 1)], (pc + 0.5, -0.4), True))
    for pc in range(1, d - 1, 2):
        z_plaquettes.append(([(d - 1, pc), (d - 1, pc + 1)], (pc + 0.5, d - 0.6), True))

    # Left X boundary (pc = -1, odd pr) and Right X boundary (pc = d - 1, even pr)
    for pr in range(1, d - 1, 2):
        x_plaquettes.append(([(pr, 0), (pr + 1, 0)], (-0.4, pr + 0.5), True))
    for pr in range(0, d - 1, 2):
        x_plaquettes.append(([(pr, d - 1), (pr + 1, d - 1)], (d - 0.6, pr + 0.5), True))

    hx = np.zeros((len(x_plaquettes), n), dtype=np.uint8)
    hz = np.zeros((len(z_plaquettes), n), dtype=np.uint8)
    edges: list[TannerEdge] = []
    check_x_coords: list[tuple[float, float]] = []
    check_z_coords: list[tuple[float, float]] = []

    def _corner_orbit(
        q_coord: tuple[float, float], c_coord: tuple[float, float], is_bnd: bool
    ) -> int:
        dx = 1 if q_coord[0] > c_coord[0] else 0
        dy = 1 if q_coord[1] > c_coord[1] else 0
        base = dy * 2 + dx  # 0=NW, 1=NE, 2=SW, 3=SE
        return base + (4 if is_bnd else 0)

    for ci, (verts, center, is_bnd) in enumerate(x_plaquettes):
        check_x_coords.append(center)
        for r, c in verts:
            qi = r * d + c
            hx[ci, qi] = 1
            orbit = _corner_orbit(data_coords[qi], center, is_bnd)
            edges.append(TannerEdge(check_idx=ci, data_idx=qi, check_type="X", orbit_id=orbit))

    for ci, (verts, center, is_bnd) in enumerate(z_plaquettes):
        check_z_coords.append(center)
        for r, c in verts:
            qi = r * d + c
            hz[ci, qi] = 1
            orbit = _corner_orbit(data_coords[qi], center, is_bnd)
            edges.append(TannerEdge(check_idx=ci, data_idx=qi, check_type="Z", orbit_id=orbit))

    # Compact orbit indices cleanly to 0..K-1
    x_orbit_ids = sorted({e.orbit_id for e in edges if e.check_type == "X"})
    z_orbit_ids = sorted({e.orbit_id for e in edges if e.check_type == "Z"})
    x_map = {old: idx for idx, old in enumerate(x_orbit_ids)}
    z_map = {old: idx for idx, old in enumerate(z_orbit_ids)}
    edges = [
        TannerEdge(
            check_idx=e.check_idx,
            data_idx=e.data_idx,
            check_type=e.check_type,
            orbit_id=x_map[e.orbit_id] if e.check_type == "X" else z_map[e.orbit_id],
        )
        for e in edges
    ]

    # Exact 180-degree rotation automorphism: (r, c) -> (d-1-r, d-1-c)
    data_perm = [(d - 1 - r) * d + (d - 1 - c) for r in range(d) for c in range(d)]

    def _find_row_perm(h_mat: np.ndarray, col_perm: list[int]) -> list[int]:
        permuted = h_mat[:, col_perm]
        row_lookup = {h_mat[i].tobytes(): i for i in range(h_mat.shape[0])}
        return [row_lookup[permuted[i].tobytes()] for i in range(h_mat.shape[0])]

    aut_180: dict[str, list[int]] = {
        "data_perm": data_perm,
        "x_check_perm": _find_row_perm(hx, data_perm),
        "z_check_perm": _find_row_perm(hz, data_perm),
    }

    return finalize_css_code(
        name=f"surface_d{d}",
        family="surface",
        hx=hx,
        hz=hz,
        d_nominal=d,
        edges=edges,
        num_x_orbits=len(x_orbit_ids),
        num_z_orbits=len(z_orbit_ids),
        automorphism_generators=[aut_180],
        data_coords=data_coords,
        check_x_coords=check_x_coords,
        check_z_coords=check_z_coords,
        metadata={"distance": d, "automorphism_names": ["rot180"]},
    )


class RotatedSurfaceCode(CodeFamily):
    """Rotated planar surface code family."""

    family_name = "surface"

    def build(self, **kwargs: Any) -> CodeInstance:
        distance = int(kwargs.get("distance", 3))
        return build_rotated_surface_code(distance)
