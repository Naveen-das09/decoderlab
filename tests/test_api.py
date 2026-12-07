"""Contract tests for DecoderLab's stateless CPU FastAPI backend."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from decoderlab.api.app import create_app

REPO_ROOT = Path(__file__).resolve().parent.parent
SEED_DB = REPO_ROOT / "bundles" / "v1_seed" / "catalog.db"


def test_api_health_codes_runs_latency_and_export() -> None:
    app = create_app(db_path=SEED_DB)
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    h = r_health.json()
    assert h["status"] == "ok"
    assert h["pytorch_loaded"] is False
    assert h["counts"]["runs"] > 0

    r_presets = client.get("/api/codes/presets")
    assert r_presets.status_code == 200
    assert len(r_presets.json()["presets"]) >= 5

    # Inspect BB-72 and verify Gate G0 + 6 orbits + param compression
    r_bb72 = client.post("/api/codes/inspect", json={"family": "bb", "preset": "bb72"})
    assert r_bb72.status_code == 200
    body = r_bb72.json()
    assert body["gate_g0"]["passed"] is True
    assert body["summary"]["num_x_orbits"] == 6
    assert body["param_compression"]["reduction_factor"] > 1.0

    # Invalid degenerate BB polynomial returns 422
    r_bad = client.post(
        "/api/codes/inspect",
        json={
            "family": "bb",
            "params": {"l": 2, "m": 2, "a_terms": [["x", 0]], "b_terms": [["y", 0]]},
        },
    )
    assert r_bad.status_code == 422

    # Runs, latency profiles, quant flips, and publication export bundle
    r_runs = client.get("/api/runs", params={"suite_id": "v1_flagship_seed"})
    assert r_runs.status_code == 200
    runs = r_runs.json()["runs"]
    assert len(runs) > 0

    r_shots = client.get(f"/api/runs/{runs[0]['run_id']}/shots")
    assert r_shots.status_code == 200
    assert len(r_shots.json()["shots"]) > 0

    r_lat = client.get("/api/latency", params={"batch_size": 1})
    assert r_lat.status_code == 200
    assert len(r_lat.json()["profiles"]) > 0

    r_exp = client.post("/api/export/bundle", json={"suite_id": "v1_flagship_seed"})
    assert r_exp.status_code == 200
    exp = r_exp.json()
    assert "decoderlab_figure.pdf" in exp["python_script"]
    assert "circuit_hash" in exp["csv"]


def test_api_live_decode_fp32_vs_int8_and_agent_diagnose() -> None:
    app = create_app(db_path=SEED_DB)
    client = TestClient(app)

    # Live CPU decode on BB-18 with a single data-qubit error
    err = [0] * 18
    err[3] = 1
    r_dec = client.post(
        "/api/decode/live",
        json={"code_config": {"family": "bb", "preset": "bb18"}, "error_vector": err, "p": 0.04},
    )
    assert r_dec.status_code == 200
    dec_body = r_dec.json()
    labels = {d["label"] for d in dec_body["decoders"]}
    assert "equivariant_mpnn_fp32" in labels
    assert "equivariant_mpnn_int8_qat" in labels
    assert "bposd" in labels
    assert dec_body["posterior_drift_fp32_vs_int8"] is not None

    # Live diagnosis agent endpoint (stateless deterministic mode)
    r_diag = client.post(
        "/api/agent/diagnose",
        json={
            "suite_id": "v1_flagship_seed",
            "code_preset": "bb72",
            "qpu_deadline_us": 100.0,
            "counterfactual_shots": 60,
        },
    )
    assert r_diag.status_code == 200
    diag = r_diag.json()
    assert diag["citation_verification"]["passed"] is True
    assert len(diag["tool_trace"]) >= 4


def test_api_live_custom_experiment_runner(tmp_path: Path) -> None:
    app = create_app(
        db_path=tmp_path / "live_exp.db", models_dir=REPO_ROOT / "bundles" / "v1_seed" / "models"
    )
    client = TestClient(app)

    r_exp = client.post(
        "/api/experiments/run",
        json={
            "suite_id": "user_custom_bias",
            "code_preset": "bb18",
            "simulation_mode": "code_capacity",
            "basis": "Z",
            "noise_type": "z_biased",
            "p_values": [0.02, 0.05],
            "eta": 10.0,
            "decoders": ["bposd", "equivariant_mpnn_int8_qat"],
            "shots_per_point": 60,
            "seed": 7,
        },
    )
    assert r_exp.status_code == 200, r_exp.text
    body = r_exp.json()
    # Z-biased auto-expands to X, Z, and combined CSS records
    assert body["created_count"] >= 4
    bases = {r["basis"] for r in body["runs"]}
    assert "CSS" in bases
