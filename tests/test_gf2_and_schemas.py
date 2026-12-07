"""Tests for GF(2) CSS linear algebra and core Pydantic v2 schemas."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from decoderlab.codes.gf2 import (
    compute_css_logicals,
    gf2_nullspace,
    gf2_rank,
    verify_css_commutation,
)
from decoderlab.schemas import CodeConfig, DecoderConfig, NoiseConfig


def test_steane_code_gf2_commutation_and_logicals() -> None:
    h = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    assert gf2_rank(h) == 3
    assert gf2_nullspace(h).shape == (4, 7)
    assert verify_css_commutation(h, h) is True
    lx, lz = compute_css_logicals(h, h)
    assert lx.shape == (1, 7)
    assert lz.shape == (1, 7)
    assert np.all((lx @ h.T) % 2 == 0)
    assert np.all((lz @ h.T) % 2 == 0)
    assert np.array_equal((lx @ lz.T) % 2, np.eye(1, dtype=np.uint8))


def test_non_commuting_matrices_fail_css_check() -> None:
    hx = np.array([[1, 1, 0]], dtype=np.uint8)
    hz = np.array([[1, 0, 1]], dtype=np.uint8)
    assert verify_css_commutation(hx, hz) is False
    with pytest.raises(ValueError, match="CSS commutation"):
        compute_css_logicals(hx, hz)


def test_non_binary_matrix_rejected_by_gf2() -> None:
    bad = np.array([[2, 1, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="binary"):
        gf2_rank(bad)


def test_noise_config_validates_bounds() -> None:
    cfg = NoiseConfig(noise_type="z_biased", p=0.01, eta=10.0)
    assert cfg.eta == 10.0
    with pytest.raises(ValidationError):
        NoiseConfig(noise_type="depolarizing", p=1.5)
    with pytest.raises(ValidationError):
        NoiseConfig(noise_type="z_biased", p=0.01, eta=0.0)


def test_code_and_decoder_config_roundtrip() -> None:
    c = CodeConfig(family="bb", preset="bb18")
    d = DecoderConfig(name="bposd", params={"max_iter": 30, "osd_order": 0})
    assert CodeConfig.model_validate_json(c.model_dump_json()) == c
    assert DecoderConfig.model_validate_json(d.model_dump_json()) == d
