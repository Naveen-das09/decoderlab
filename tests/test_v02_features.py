"""Tests for v0.2 features: Gross BB-144 code, live noise preview API, and decoder catalog API."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import decoderlab as dl
from decoderlab.api.app import create_app


def test_gross_bb144_code_construction_and_gate_g0() -> None:
    """Verify IBM Gross [[144, 12, 12]] Bivariate Bicycle code passes Gate G0 with 6 orbits."""
    cfg = dl.resolve_preset_config("bb144")
    code = dl.build_code(cfg)
    assert code.n == 144
    assert code.k == 12
    assert code.d_nominal == 12
    assert code.num_z_orbits == 6
    assert code.num_x_orbits == 6
    assert len(code.automorphism_generators) == 2
    g0 = dl.run_gate_g0(code)
    assert g0.passed


def test_api_noise_preview_and_decoder_catalog(tmp_path: Path) -> None:
    api = create_app(db_path=tmp_path / "v02.db")
    client = TestClient(api)

    # 1. Decoder catalog endpoint lists classical, neural, and hybrid decoders
    dec_res = client.get("/api/decoders")
    assert dec_res.status_code == 200
    dec_names = {d["name"] for d in dec_res.json()["decoders"]}
    assert {"mwpm", "bposd", "bplsd", "equivariant_mpnn", "equivariant_mpnn_osd"}.issubset(
        dec_names
    )

    # 2. Live Stim noise preview across depolarizing, z_biased, erasure, and bb144
    for payload in (
        {"code_preset": "bb18", "noise_type": "depolarizing", "p": 0.04, "shots": 60},
        {"code_preset": "bb72", "noise_type": "z_biased", "p": 0.04, "eta": 10.0, "shots": 60},
        {
            "code_preset": "surface_d3",
            "noise_type": "erasure",
            "p": 0.02,
            "p_erasure": 0.1,
            "shots": 60,
        },
        {"code_preset": "bb144", "noise_type": "depolarizing", "p": 0.02, "shots": 40},
    ):
        res = client.post("/api/noise/preview", json=payload)
        assert res.status_code == 200, res.text
        data = res.json()
        assert data["gate_g1"]["passed"] is True
        assert len(data["syndrome_weight_hist"]) >= 1
        assert len(data["check_trigger_rates"]) == data["num_detectors"]
        assert len(data["sample_shots"]) == 8
