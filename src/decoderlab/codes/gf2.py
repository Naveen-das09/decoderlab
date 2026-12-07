"""Exact GF(2) linear algebra routines for CSS quantum code verification and logical pairing."""

from __future__ import annotations

import numpy as np


def _validate_binary_matrix(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D binary matrix, got shape {arr.shape}")
    if arr.size > 0 and not np.all((arr == 0) | (arr == 1)):
        raise ValueError("Matrix must contain only binary values {0, 1}")
    return arr.astype(np.uint8, copy=True)


def gf2_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Compute reduced row echelon form over GF(2) and return (rref_matrix, pivot_cols)."""
    a = _validate_binary_matrix(mat)
    rows, cols = a.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        pivot_rel = np.flatnonzero(a[r:, c])
        if pivot_rel.size == 0:
            continue
        p = r + int(pivot_rel[0])
        if p != r:
            a[[r, p]] = a[[p, r]]
        # Eliminate column c in all other rows
        mask = a[:, c].astype(bool)
        mask[r] = False
        if np.any(mask):
            a[mask] ^= a[r]
        pivots.append(c)
        r += 1
    return a, pivots


def gf2_rank(mat: np.ndarray) -> int:
    """Compute exact rank of a binary matrix over GF(2)."""
    _, pivots = gf2_rref(mat)
    return len(pivots)


def gf2_nullspace(mat: np.ndarray) -> np.ndarray:
    """Return a basis for ker(mat) over GF(2) as rows of shape (nullity, cols)."""
    rref, pivots = gf2_rref(mat)
    cols = rref.shape[1]
    pivot_set = set(pivots)
    free_cols = [c for c in range(cols) if c not in pivot_set]
    if not free_cols:
        return np.zeros((0, cols), dtype=np.uint8)

    basis = np.zeros((len(free_cols), cols), dtype=np.uint8)
    for idx, fc in enumerate(free_cols):
        basis[idx, fc] = 1
        for row_idx, pc in enumerate(pivots):
            if rref[row_idx, fc]:
                basis[idx, pc] = 1
    return basis


def verify_css_commutation(hx: np.ndarray, hz: np.ndarray) -> bool:
    """Verify CSS stabilizer commutativity: H_x @ H_z^T == 0 (mod 2)."""
    ax = _validate_binary_matrix(hx)
    az = _validate_binary_matrix(hz)
    if ax.shape[1] != az.shape[1]:
        raise ValueError(f"Column mismatch: H_x has {ax.shape[1]} qubits, H_z has {az.shape[1]}")
    prod = (ax.astype(np.int64) @ az.astype(np.int64).T) % 2
    return bool(np.all(prod == 0))


def _rowspace_quotient_basis(subspace_rows: np.ndarray, full_rows: np.ndarray) -> np.ndarray:
    """Return vectors from full_rows that extend rowspace(subspace_rows) to rowspace(full_rows)."""
    n = full_rows.shape[1]
    cur_rref, cur_pivots = (
        gf2_rref(subspace_rows)
        if subspace_rows.shape[0] > 0
        else (
            np.zeros((0, n), dtype=np.uint8),
            [],
        )
    )
    basis_rows = [cur_rref[i].copy() for i in range(len(cur_pivots))]
    pivots = list(cur_pivots)
    quotient: list[np.ndarray] = []

    for vec in full_rows:
        reduced = vec.copy()
        for row, pc in zip(basis_rows, pivots, strict=True):
            if reduced[pc]:
                reduced ^= row
        nz = np.flatnonzero(reduced)
        if nz.size > 0:
            quotient.append(vec.copy())
            new_pc = int(nz[0])
            # Reduce existing rows by new pivot to keep RREF invariant
            for i in range(len(basis_rows)):
                if basis_rows[i][new_pc]:
                    basis_rows[i] ^= reduced
            basis_rows.append(reduced)
            pivots.append(new_pc)

    if not quotient:
        return np.zeros((0, n), dtype=np.uint8)
    return np.vstack(quotient).astype(np.uint8)


def compute_css_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute symplectically paired CSS logical operators (L_x, L_z) over GF(2).

    Returns (L_x, L_z) each of shape (k, n) satisfying:
      - L_x @ H_z^T == 0 (mod 2)
      - L_z @ H_x^T == 0 (mod 2)
      - L_x @ L_z^T == I_k (mod 2)
    """
    ax = _validate_binary_matrix(hx)
    az = _validate_binary_matrix(hz)
    if not verify_css_commutation(ax, az):
        raise ValueError("Matrices do not satisfy CSS commutation H_x @ H_z^T = 0 (mod 2)")

    n = ax.shape[1]
    k = n - gf2_rank(ax) - gf2_rank(az)
    if k == 0:
        empty = np.zeros((0, n), dtype=np.uint8)
        return empty, empty

    ker_hz = gf2_nullspace(az)
    ker_hx = gf2_nullspace(ax)
    lx_raw = _rowspace_quotient_basis(ax, ker_hz)
    lz_raw = _rowspace_quotient_basis(az, ker_hx)

    if lx_raw.shape[0] != k or lz_raw.shape[0] != k:
        raise RuntimeError(
            f"Logical basis dimension mismatch: expected k={k}, "
            f"got lx={lx_raw.shape[0]}, lz={lz_raw.shape[0]}"
        )

    # Pair L_x and L_z so that L_x @ L_z^T = I_k (mod 2) via GF(2) Gram-Schmidt pairing
    lx = lx_raw.copy()
    lz = lz_raw.copy()
    for i in range(k):
        # Find j >= i such that <lx[i], lz[j]> == 1 (mod 2)
        inner = (lx[i].astype(np.int64) @ lz[i:].astype(np.int64).T) % 2
        nz = np.flatnonzero(inner)
        if nz.size == 0:
            raise RuntimeError("Failed to find anticommuting logical partner over GF(2)")
        j = i + int(nz[0])
        if j != i:
            lz[[i, j]] = lz[[j, i]]
        # Eliminate overlap with all other logicals
        for m in range(k):
            if m != i and int(np.dot(lx[m].astype(np.int64), lz[i].astype(np.int64)) % 2):
                lx[m] ^= lx[i]
            if m != i and int(np.dot(lx[i].astype(np.int64), lz[m].astype(np.int64)) % 2):
                lz[m] ^= lz[i]

    return lx, lz
