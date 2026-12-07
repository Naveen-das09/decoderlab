"""Bivariate Bicycle (BB) qLDPC constructor over Z_l x Z_m with exact 6-orbit symmetries."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from decoderlab.codes.base import (
    CodeAlgebraError,
    CodeFamily,
    CodeInstance,
    TannerEdge,
    finalize_css_code,
)

BBTerm = tuple[int, int]  # (power_of_x, power_of_y)

BB_PRESETS: dict[str, dict[str, Any]] = {
    "bb18": {
        # Exact [[18, 4, 4]] weight-6 BB code: A = x + 1 + y, B = y^2 + 1 + x^2 on Z_3 x Z_3
        "l": 3,
        "m": 3,
        "a_terms": [(1, 0), (0, 0), (0, 1)],
        "b_terms": [(0, 2), (0, 0), (2, 0)],
        "d_nominal": 4,
    },
    "bb72": {
        # Literature-standard [[72, 12, 6]] Gross-family BB code (Bravyi et al., Nature 2024)
        "l": 6,
        "m": 6,
        "a_terms": [(3, 0), (0, 1), (0, 2)],
        "b_terms": [(0, 3), (1, 0), (2, 0)],
        "d_nominal": 6,
    },
}


def _cyclic_shift(size: int, power: int) -> np.ndarray:
    mat = np.zeros((size, size), dtype=np.uint8)
    p = power % size
    for i in range(size):
        mat[i, (i + p) % size] = 1
    return mat


def _normalize_terms(terms: list[Any], l_dim: int, m_dim: int) -> list[BBTerm]:
    parsed: list[BBTerm] = []
    for item in terms:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            if isinstance(item[0], str):
                axis, exp = item[0].lower(), int(item[1])
                if axis == "x":
                    parsed.append((exp % l_dim, 0))
                elif axis == "y":
                    parsed.append((0, exp % m_dim))
                else:
                    raise CodeAlgebraError(
                        f"Invalid BB monomial axis '{axis}', expected 'x' or 'y'"
                    )
            else:
                parsed.append((int(item[0]) % l_dim, int(item[1]) % m_dim))
        else:
            raise CodeAlgebraError(f"Invalid BB polynomial term: {item!r}")
    return parsed


def build_bb_code(
    l_dim: int,
    m_dim: int,
    a_terms: list[Any],
    b_terms: list[Any],
    *,
    name: str | None = None,
    d_nominal: int | None = None,
) -> CodeInstance:
    """Construct a Bivariate Bicycle qLDPC code over Z_l x Z_m with exact translation orbits."""
    if l_dim < 2 or m_dim < 2:
        raise CodeAlgebraError(
            f"BB dimensions must satisfy l >= 2, m >= 2; got l={l_dim}, m={m_dim}"
        )

    norm_a = _normalize_terms(a_terms, l_dim, m_dim)
    norm_b = _normalize_terms(b_terms, l_dim, m_dim)
    if not norm_a or not norm_b:
        raise CodeAlgebraError("BB polynomials A and B must each contain at least one term")

    block = l_dim * m_dim

    def _poly_matrix(terms: list[BBTerm]) -> tuple[np.ndarray, list[np.ndarray]]:
        monomials = [
            np.kron(_cyclic_shift(l_dim, ax), _cyclic_shift(m_dim, ay)).astype(np.uint8)
            for ax, ay in terms
        ]
        total = np.zeros((block, block), dtype=np.uint8)
        for mon in monomials:
            total ^= mon
        return total, monomials

    mat_a, mons_a = _poly_matrix(norm_a)
    mat_b, mons_b = _poly_matrix(norm_b)

    hx = np.hstack([mat_a, mat_b])
    hz = np.hstack([mat_b.T, mat_a.T])

    # Analytical orbit assignment: each monomial term of A and B forms one exact translation orbit.
    # Only record surviving (non-canceled mod 2) edges.
    edges: list[TannerEdge] = []
    for orbit_idx, mon in enumerate(mons_a):
        for r, c in np.argwhere((mon == 1) & (mat_a == 1)):
            edges.append(TannerEdge(int(r), int(c), "X", orbit_idx))
    offset_x = len(mons_a)
    for orbit_idx, mon in enumerate(mons_b):
        for r, c in np.argwhere((mon == 1) & (mat_b == 1)):
            edges.append(TannerEdge(int(r), block + int(c), "X", offset_x + orbit_idx))

    for orbit_idx, mon in enumerate(mons_b):
        mon_t = mon.T
        for r, c in np.argwhere((mon_t == 1) & (mat_b.T == 1)):
            edges.append(TannerEdge(int(r), int(c), "Z", orbit_idx))
    offset_z = len(mons_b)
    for orbit_idx, mon in enumerate(mons_a):
        mon_t = mon.T
        for r, c in np.argwhere((mon_t == 1) & (mat_a.T == 1)):
            edges.append(TannerEdge(int(r), block + int(c), "Z", offset_z + orbit_idx))

    # Deduplicate in case identical monomials canceled or repeated
    x_orbit_ids = sorted({e.orbit_id for e in edges if e.check_type == "X"})
    z_orbit_ids = sorted({e.orbit_id for e in edges if e.check_type == "Z"})
    x_remap = {old: idx for idx, old in enumerate(x_orbit_ids)}
    z_remap = {old: idx for idx, old in enumerate(z_orbit_ids)}
    edges = [
        TannerEdge(
            e.check_idx,
            e.data_idx,
            e.check_type,
            x_remap[e.orbit_id] if e.check_type == "X" else z_remap[e.orbit_id],
        )
        for e in edges
    ]

    # Exact abelian translation automorphism generators: x_shift and y_shift on Z_l x Z_m
    def _shift_perm(dx: int, dy: int) -> dict[str, list[int]]:
        block_perm = [
            ((i + dx) % l_dim) * m_dim + ((j + dy) % m_dim)
            for i in range(l_dim)
            for j in range(m_dim)
        ]
        data_perm = block_perm + [block + idx for idx in block_perm]
        return {
            "data_perm": data_perm,
            "x_check_perm": block_perm,
            "z_check_perm": block_perm,
        }

    aut_gens = [_shift_perm(1, 0), _shift_perm(0, 1)]

    # Structured circular/bipartite-friendly 2D coordinates (toric L/R grid)
    data_coords = [
        (float(j), float(i)) for i in range(l_dim) for j in range(m_dim)
    ] + [
        (float(m_dim + 1.5 + j), float(i)) for i in range(l_dim) for j in range(m_dim)
    ]
    check_x_coords = [
        (
            float(m_dim) * 0.5 + (m_dim + 1.0) * math.cos(2 * math.pi * idx / block) * 0.4,
            float(l_dim) + 1.2 + math.sin(2 * math.pi * idx / block) * 0.5,
        )
        for idx in range(block)
    ]
    check_z_coords = [
        (
            float(m_dim + 1.5 + m_dim * 0.5)
            + (m_dim + 1.0) * math.cos(2 * math.pi * idx / block) * 0.4,
            float(l_dim) + 1.2 + math.sin(2 * math.pi * idx / block) * 0.5,
        )
        for idx in range(block)
    ]

    code_name = name or f"bb_{2 * block}"
    return finalize_css_code(
        name=code_name,
        family="bb",
        hx=hx,
        hz=hz,
        d_nominal=d_nominal,
        edges=edges,
        num_x_orbits=len(x_orbit_ids),
        num_z_orbits=len(z_orbit_ids),
        automorphism_generators=aut_gens,
        data_coords=data_coords,
        check_x_coords=check_x_coords,
        check_z_coords=check_z_coords,
        metadata={
            "l": l_dim,
            "m": m_dim,
            "a_terms": [list(t) for t in norm_a],
            "b_terms": [list(t) for t in norm_b],
            "automorphism_group": f"Z_{l_dim} x Z_{m_dim}",
        },
    )


class BivariateBicycleCode(CodeFamily):
    """Bivariate Bicycle qLDPC code family."""

    family_name = "bb"

    def build(self, **kwargs: Any) -> CodeInstance:
        preset = kwargs.get("preset")
        if preset is not None:
            if preset not in BB_PRESETS:
                raise CodeAlgebraError(
                    f"Unknown BB preset '{preset}'. Available: {sorted(BB_PRESETS)}"
                )
            spec = BB_PRESETS[preset]
            return build_bb_code(
                spec["l"],
                spec["m"],
                spec["a_terms"],
                spec["b_terms"],
                name=preset,
                d_nominal=spec["d_nominal"],
            )
        if not all(k in kwargs for k in ("l", "m", "a_terms", "b_terms")):
            raise CodeAlgebraError("BB code requires either 'preset' or (l, m, a_terms, b_terms)")
        return build_bb_code(
            int(kwargs["l"]),
            int(kwargs["m"]),
            kwargs["a_terms"],
            kwargs["b_terms"],
            name=kwargs.get("name"),
            d_nominal=kwargs.get("d_nominal"),
        )
