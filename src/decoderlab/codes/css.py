"""Arbitrary user-defined CSS code constructor from raw binary (H_X, H_Z) matrices."""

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


def _assign_structural_orbits(
    mat: np.ndarray,
    check_type: str,
) -> tuple[list[TannerEdge], int]:
    """Assign symmetry-consistent edge orbits grouped by (check_weight, qubit_degree).

    For regular codes (e.g. Steane [[7,1,3]] or Golay [[23,1,7]]) all edges in a sector
    share a compact orbit class; irregular codes group structurally equivalent edge types.
    """
    m, n = mat.shape
    check_weights = mat.sum(axis=1).astype(int)
    qubit_degrees = mat.sum(axis=0).astype(int)

    sig_to_orbit: dict[tuple[int, int], int] = {}
    edges: list[TannerEdge] = []
    ct: Any = check_type

    for r in range(m):
        cw = int(check_weights[r])
        for c in range(n):
            if int(mat[r, c]) == 1:
                sig = (cw, int(qubit_degrees[c]))
                if sig not in sig_to_orbit:
                    sig_to_orbit[sig] = len(sig_to_orbit)
                edges.append(
                    TannerEdge(
                        check_idx=r,
                        data_idx=c,
                        check_type=ct,
                        orbit_id=sig_to_orbit[sig],
                    )
                )
    return edges, max(1, len(sig_to_orbit))


def build_custom_css_code(
    hx: list[list[int]] | np.ndarray,
    hz: list[list[int]] | np.ndarray,
    *,
    name: str | None = None,
    d_nominal: int | None = None,
) -> CodeInstance:
    """Construct and Gate-G0-verify an arbitrary CSS code from raw binary (H_X, H_Z) matrices."""
    try:
        hx_arr = _validate_binary_matrix(np.asarray(hx))
        hz_arr = _validate_binary_matrix(np.asarray(hz))
    except ValueError as exc:
        raise CodeAlgebraError(f"Invalid binary parity-check matrix for custom CSS: {exc}") from exc

    if hx_arr.shape[0] == 0 or hz_arr.shape[0] == 0 or hx_arr.shape[1] == 0:
        raise CodeAlgebraError("H_X and H_Z matrices must be non-empty")
    if hx_arr.shape[1] != hz_arr.shape[1]:
        raise CodeAlgebraError(
            f"H_X has {hx_arr.shape[1]} columns but H_Z has {hz_arr.shape[1]} columns (must match)"
        )

    n = int(hx_arr.shape[1])
    mx = int(hx_arr.shape[0])
    mz = int(hz_arr.shape[0])

    x_edges, num_x_orbits = _assign_structural_orbits(hx_arr, "X")
    z_edges, num_z_orbits = _assign_structural_orbits(hz_arr, "Z")

    data_coords = [(float(i), 0.0) for i in range(n)]
    check_x_coords = [(float(i) * (n / max(1, mx)), 1.0) for i in range(mx)]
    check_z_coords = [(float(i) * (n / max(1, mz)), -1.0) for i in range(mz)]

    code_name = name or f"css_{n}"
    return finalize_css_code(
        name=code_name,
        family="css",
        hx=hx_arr,
        hz=hz_arr,
        d_nominal=d_nominal,
        edges=x_edges + z_edges,
        num_x_orbits=num_x_orbits,
        num_z_orbits=num_z_orbits,
        automorphism_generators=[],
        data_coords=data_coords,
        check_x_coords=check_x_coords,
        check_z_coords=check_z_coords,
        metadata={
            "hx_shape": [mx, n],
            "hz_shape": [mz, n],
            "custom_css": True,
        },
    )


class CustomCSSCode(CodeFamily):
    """Arbitrary user-supplied binary CSS parity-check matrix family."""

    family_name = "css"

    def build(self, **kwargs: Any) -> CodeInstance:
        if "hx" not in kwargs or "hz" not in kwargs:
            raise CodeAlgebraError("Custom CSS code requires both 'hx' and 'hz' binary matrices")
        return build_custom_css_code(
            kwargs["hx"],
            kwargs["hz"],
            name=kwargs.get("name"),
            d_nominal=kwargs.get("d_nominal"),
        )
