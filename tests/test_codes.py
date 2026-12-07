"""Tests for Rotated Surface, HGP, and Bivariate Bicycle algebraic codes & symmetry orbits."""

from __future__ import annotations

import numpy as np
import pytest

from decoderlab.codes.base import CodeAlgebraError
from decoderlab.codes.gf2 import verify_css_commutation
from decoderlab.codes.registry import build_code, list_code_presets, resolve_preset_config
from decoderlab.schemas import CodeConfig


@pytest.mark.parametrize("d,expected_n", [(3, 9), (5, 25), (7, 49)])
def test_rotated_surface_code_algebra_and_orbits(d: int, expected_n: int) -> None:
    code = build_code(CodeConfig(family="surface", distance=d))
    assert code.n == expected_n
    assert code.k == 1
    assert code.d_nominal == d
    assert verify_css_commutation(code.hx, code.hz)
    assert np.array_equal((code.lx @ code.lz.T) % 2, np.eye(1, dtype=np.uint8))
    assert code.num_x_orbits > 0 and code.num_z_orbits > 0
    assert len(code.edges) == int(code.hx.sum() + code.hz.sum())
    # Verify 180-degree rotation preserves H_x and H_z identically
    gen = code.automorphism_generators[0]
    assert np.array_equal(code.hx[gen["x_check_perm"]][:, gen["data_perm"]], code.hx)
    assert np.array_equal(code.hz[gen["z_check_perm"]][:, gen["data_perm"]], code.hz)


def test_hgp_code_presets_and_custom_seeds() -> None:
    hgp25 = build_code(CodeConfig(family="hgp", preset="hgp25"))
    assert hgp25.n == 25 and hgp25.k == 1
    assert verify_css_commutation(hgp25.hx, hgp25.hz)
    assert np.array_equal((hgp25.lx @ hgp25.lz.T) % 2, np.eye(1, dtype=np.uint8))

    hgp58 = build_code(CodeConfig(family="hgp", preset="hgp58"))
    assert hgp58.n == 58 and hgp58.k == 16
    assert verify_css_commutation(hgp58.hx, hgp58.hz)
    assert np.array_equal((hgp58.lx @ hgp58.lz.T) % 2, np.eye(16, dtype=np.uint8))

    # Custom HGP from [3, 1, 3] repetition seeds -> [[13, 1, 3]]
    h_rep = [[1, 1, 0], [0, 1, 1]]
    custom = build_code(CodeConfig(family="hgp", params={"h1": h_rep, "h2": h_rep}))
    assert custom.n == 13 and custom.k == 1
    assert verify_css_commutation(custom.hx, custom.hz)


def test_bb18_and_bb72_algebra_and_six_translation_orbits() -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    assert (bb18.n, bb18.k, bb18.d_nominal) == (18, 4, 4)
    assert verify_css_commutation(bb18.hx, bb18.hz)
    assert bb18.num_x_orbits == 6 and bb18.num_z_orbits == 6
    assert np.array_equal((bb18.lx @ bb18.lz.T) % 2, np.eye(4, dtype=np.uint8))

    bb72 = build_code(CodeConfig(family="bb", preset="bb72"))
    assert (bb72.n, bb72.k, bb72.d_nominal) == (72, 12, 6)
    assert verify_css_commutation(bb72.hx, bb72.hz)
    assert bb72.num_x_orbits == 6 and bb72.num_z_orbits == 6
    assert np.array_equal((bb72.lx @ bb72.lz.T) % 2, np.eye(12, dtype=np.uint8))

    # Exact abelian translation automorphisms preserve H_x and H_z
    for gen in bb72.automorphism_generators:
        v_perm = np.array(gen["data_perm"])
        cx_perm = np.array(gen["x_check_perm"])
        cz_perm = np.array(gen["z_check_perm"])
        assert np.array_equal(bb72.hx[cx_perm][:, v_perm], bb72.hx)
        assert np.array_equal(bb72.hz[cz_perm][:, v_perm], bb72.hz)


def test_degenerate_bb_polynomial_with_zero_logicals_raises() -> None:
    with pytest.raises(CodeAlgebraError, match="k=0"):
        build_code(
            CodeConfig(
                family="bb",
                params={"l": 2, "m": 2, "a_terms": [("x", 0)], "b_terms": [("y", 0)]},
            )
        )


def test_list_code_presets_and_shortcuts() -> None:
    families = {p["family"] for p in list_code_presets()}
    assert families == {"surface", "hgp", "bb"}
    assert resolve_preset_config("bb72").preset == "bb72"
