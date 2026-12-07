"""Hypergraph Product (HGP) algebraic CSS code constructor from classical binary seeds."""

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
from decoderlab.codes.gf2 import _validate_binary_matrix

HGP_PRESETS: dict[str, dict[str, Any]] = {
    "hgp25": {
        # Repetition [4, 1, 4] x [4, 1, 4] -> n = 16 + 9 = 25, k = 1, d = 4
        "h1": [
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
        ],
        "h2": [
            [1, 1, 0, 0],
            [0, 1, 1, 0],
            [0, 0, 1, 1],
        ],
        "d_nominal": 4,
    },
    "hgp58": {
        # Hamming [7, 4, 3] x [7, 4, 3] -> n = 49 + 9 = 58, k = 16, d = 3
        "h1": [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        "h2": [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        "d_nominal": 3,
    },
}


def build_hgp_code(
    h1: list[list[int]] | np.ndarray,
    h2: list[list[int]] | np.ndarray,
    *,
    name: str | None = None,
    d_nominal: int | None = None,
) -> CodeInstance:
    """Construct the Hypergraph Product CSS code from classical parity-check matrices (H1, H2).

    H_X = [ H1 (x) I_{n2}  |  I_{m1} (x) H2^T ]
    H_Z = [ I_{n1} (x) H2  |  H1^T (x) I_{m2} ]
    """
    try:
        a1 = _validate_binary_matrix(np.asarray(h1))
        a2 = _validate_binary_matrix(np.asarray(h2))
    except ValueError as exc:
        raise CodeAlgebraError(f"Invalid classical seed matrix for HGP code: {exc}") from exc

    m1, n1 = a1.shape
    m2, n2 = a2.shape
    if m1 == 0 or n1 == 0 or m2 == 0 or n2 == 0:
        raise CodeAlgebraError("Classical seed matrices must be non-empty")

    eye_n1 = np.eye(n1, dtype=np.uint8)
    eye_n2 = np.eye(n2, dtype=np.uint8)
    eye_m1 = np.eye(m1, dtype=np.uint8)
    eye_m2 = np.eye(m2, dtype=np.uint8)

    hx_left = np.kron(a1, eye_n2).astype(np.uint8)
    hx_right = np.kron(eye_m1, a2.T).astype(np.uint8)
    hx = np.hstack([hx_left, hx_right])

    hz_left = np.kron(eye_n1, a2).astype(np.uint8)
    hz_right = np.kron(a1.T, eye_m2).astype(np.uint8)
    hz = np.hstack([hz_left, hz_right])

    n_left = n1 * n2
    # Assign structured product-block edge orbits:
    # For H_X: left block (H1 (x) I_{n2}) edges share orbits across the n2 identity copies;
    # right block (I_{m1} (x) H2^T) edges share orbits across the m1 identity copies.
    edges: list[TannerEdge] = []
    h1_edges = [(int(r), int(c)) for r, c in np.argwhere(a1 == 1)]
    h2_edges = [(int(r), int(c)) for r, c in np.argwhere(a2 == 1)]
    h1_orbit = {pair: idx for idx, pair in enumerate(h1_edges)}
    h2_orbit = {pair: len(h1_edges) + idx for idx, pair in enumerate(h2_edges)}

    # H_X edges
    for r1, c1 in h1_edges:
        orb = h1_orbit[(r1, c1)]
        for j2 in range(n2):
            edges.append(TannerEdge(r1 * n2 + j2, c1 * n2 + j2, "X", orb))
    for r2, c2 in h2_edges:
        orb = h2_orbit[(r2, c2)]
        for i1 in range(m1):
            edges.append(TannerEdge(i1 * n2 + c2, n_left + i1 * m2 + r2, "X", orb))

    # H_Z edges
    h2_z_orbit = {pair: idx for idx, pair in enumerate(h2_edges)}
    h1_z_orbit = {pair: len(h2_edges) + idx for idx, pair in enumerate(h1_edges)}
    for r2, c2 in h2_edges:
        orb = h2_z_orbit[(r2, c2)]
        for j1 in range(n1):
            edges.append(TannerEdge(j1 * m2 + r2, j1 * n2 + c2, "Z", orb))
    for r1, c1 in h1_edges:
        orb = h1_z_orbit[(r1, c1)]
        for i2 in range(m2):
            edges.append(TannerEdge(c1 * m2 + i2, n_left + r1 * m2 + i2, "Z", orb))

    # 2D product grid coordinates
    data_coords: list[tuple[float, float]] = [
        (float(j2), float(j1)) for j1 in range(n1) for j2 in range(n2)
    ] + [
        (float(n2 + 1 + i2), float(i1)) for i1 in range(m1) for i2 in range(m2)
    ]
    check_x_coords = [(float(j2), float(i1) + 0.35) for i1 in range(m1) for j2 in range(n2)]
    check_z_coords = [
        (float(n2 + 1 + i2), float(j1) + 0.35) for j1 in range(n1) for i2 in range(m2)
    ]

    # Within-sector automorphism exists when seed matrices admit row/col reversal.
    aut_gens: list[dict[str, list[int]]] = []
    rev_h1 = a1[::-1, ::-1]
    rev_h2 = a2[::-1, ::-1]
    if np.array_equal(rev_h1, a1) and np.array_equal(rev_h2, a2):
        left_perm = [
            (n1 - 1 - j1) * n2 + (n2 - 1 - j2) for j1 in range(n1) for j2 in range(n2)
        ]
        right_perm = [
            n_left + (m1 - 1 - i1) * m2 + (m2 - 1 - i2) for i1 in range(m1) for i2 in range(m2)
        ]
        x_perm = [(m1 - 1 - i1) * n2 + (n2 - 1 - j2) for i1 in range(m1) for j2 in range(n2)]
        z_perm = [(n1 - 1 - j1) * m2 + (m2 - 1 - i2) for j1 in range(n1) for i2 in range(m2)]
        aut_gens.append(
            {"data_perm": left_perm + right_perm, "x_check_perm": x_perm, "z_check_perm": z_perm}
        )

    n_total = n1 * n2 + m1 * m2
    code_name = name or f"hgp_{n_total}"
    return finalize_css_code(
        name=code_name,
        family="hgp",
        hx=hx,
        hz=hz,
        d_nominal=d_nominal,
        edges=edges,
        num_x_orbits=len(h1_edges) + len(h2_edges),
        num_z_orbits=len(h1_edges) + len(h2_edges),
        automorphism_generators=aut_gens,
        data_coords=data_coords,
        check_x_coords=check_x_coords,
        check_z_coords=check_z_coords,
        metadata={
            "h1_shape": [m1, n1],
            "h2_shape": [m2, n2],
            "h1": a1.tolist(),
            "h2": a2.tolist(),
        },
    )


class HypergraphProductCode(CodeFamily):
    """Hypergraph Product code family."""

    family_name = "hgp"

    def build(self, **kwargs: Any) -> CodeInstance:
        preset = kwargs.get("preset")
        if preset is not None:
            if preset not in HGP_PRESETS:
                raise CodeAlgebraError(
                    f"Unknown HGP preset '{preset}'. Available: {sorted(HGP_PRESETS)}"
                )
            spec = HGP_PRESETS[preset]
            return build_hgp_code(
                spec["h1"], spec["h2"], name=preset, d_nominal=spec["d_nominal"]
            )
        if "h1" not in kwargs or "h2" not in kwargs:
            raise CodeAlgebraError("HGP code requires either 'preset' or both 'h1' and 'h2'")
        return build_hgp_code(
            kwargs["h1"],
            kwargs["h2"],
            name=kwargs.get("name"),
            d_nominal=kwargs.get("d_nominal"),
        )
