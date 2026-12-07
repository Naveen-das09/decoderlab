"""Base algebraic code representations, Tanner graph metadata, and symmetry structures."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from decoderlab.codes.gf2 import compute_css_logicals, verify_css_commutation


class CodeAlgebraError(ValueError):
    """Raised when an algebraic code construction violates CSS or non-degeneracy invariants."""


@dataclass(frozen=True)
class TannerEdge:
    """Single edge in the CSS bipartite Tanner graph annotated with its symmetry orbit."""

    check_idx: int
    data_idx: int
    check_type: Literal["X", "Z"]
    orbit_id: int


@dataclass(frozen=True)
class CodeInstance:
    """Immutable algebraic CSS quantum code instance with exact symmetry metadata."""

    name: str
    family: Literal["surface", "hgp", "bb", "css"]
    n: int
    k: int
    d_nominal: int | None
    hx: np.ndarray
    hz: np.ndarray
    lx: np.ndarray
    lz: np.ndarray
    edges: list[TannerEdge]
    num_x_orbits: int
    num_z_orbits: int
    automorphism_generators: list[dict[str, list[int]]]
    data_coords: list[tuple[float, float]]
    check_x_coords: list[tuple[float, float]]
    check_z_coords: list[tuple[float, float]]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize concise algebraic & symmetry metadata for CLI, API, and UI."""
        x_weights = sorted({int(w) for w in self.hx.sum(axis=1)}) if self.hx.size else []
        z_weights = sorted({int(w) for w in self.hz.sum(axis=1)}) if self.hz.size else []
        return {
            "name": self.name,
            "family": self.family,
            "n": self.n,
            "k": self.k,
            "d_nominal": self.d_nominal,
            "num_x_checks": int(self.hx.shape[0]),
            "num_z_checks": int(self.hz.shape[0]),
            "x_check_weights": x_weights,
            "z_check_weights": z_weights,
            "num_edges": len(self.edges),
            "num_x_orbits": self.num_x_orbits,
            "num_z_orbits": self.num_z_orbits,
            "num_automorphism_generators": len(self.automorphism_generators),
            "metadata": self.metadata,
        }


def finalize_css_code(
    *,
    name: str,
    family: Literal["surface", "hgp", "bb", "css"],
    hx: np.ndarray,
    hz: np.ndarray,
    d_nominal: int | None,
    edges: list[TannerEdge],
    num_x_orbits: int,
    num_z_orbits: int,
    automorphism_generators: list[dict[str, list[int]]],
    data_coords: list[tuple[float, float]],
    check_x_coords: list[tuple[float, float]],
    check_z_coords: list[tuple[float, float]],
    metadata: dict[str, Any] | None = None,
) -> CodeInstance:
    """Validate CSS commutation and k >= 1, compute symplectic logicals, and build CodeInstance."""
    hx_u8 = np.asarray(hx, dtype=np.uint8)
    hz_u8 = np.asarray(hz, dtype=np.uint8)
    try:
        commutes = verify_css_commutation(hx_u8, hz_u8)
    except ValueError as exc:
        raise CodeAlgebraError(str(exc)) from exc

    if not commutes:
        raise CodeAlgebraError(f"Code '{name}' failed CSS commutation: H_x @ H_z^T != 0 (mod 2)")

    lx, lz = compute_css_logicals(hx_u8, hz_u8)
    k = int(lx.shape[0])
    if k < 1:
        raise CodeAlgebraError(f"Code '{name}' is degenerate: encodes k=0 logical qubits")

    return CodeInstance(
        name=name,
        family=family,
        n=int(hx_u8.shape[1]),
        k=k,
        d_nominal=d_nominal,
        hx=hx_u8,
        hz=hz_u8,
        lx=lx,
        lz=lz,
        edges=edges,
        num_x_orbits=num_x_orbits,
        num_z_orbits=num_z_orbits,
        automorphism_generators=automorphism_generators,
        data_coords=data_coords,
        check_x_coords=check_x_coords,
        check_z_coords=check_z_coords,
        metadata=metadata or {},
    )


class CodeFamily(ABC):
    """Abstract base class for pluggable algebraic quantum code families."""

    family_name: str

    @abstractmethod
    def build(self, **kwargs: Any) -> CodeInstance:
        """Construct and validate a CodeInstance from family-specific parameters."""
