"""End-to-end tests for raw Custom CSS codes, persistent custom registry, and ZIP bundle export."""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from decoderlab.api.app import create_app
from decoderlab.cli import app as cli_app
from decoderlab.codes.base import CodeAlgebraError
from decoderlab.codes.registry import build_code
from decoderlab.schemas import CodeConfig
from decoderlab.validation.gates import run_gate_g0

STEANE_H = [
    [1, 0, 1, 0, 1, 0, 1],
    [0, 1, 1, 0, 0, 1, 1],
    [0, 0, 0, 1, 1, 1, 1],
]


def test_raw_custom_css_steane_and_commutation_rejection() -> None:
    cfg = CodeConfig(
        family="css",
        params={"hx": STEANE_H, "hz": STEANE_H, "name": "steane7", "d_nominal": 3},
    )
    code = build_code(cfg)
    assert code.family == "css"
    assert code.n == 7
    assert code.k == 1
    assert code.num_z_orbits == 3
    g0 = run_gate_g0(code)
    assert g0.passed

    # Non-commuting matrices must be rejected
    bad_cfg = CodeConfig(
        family="css",
        params={"hx": [[1, 1, 0]], "hz": [[0, 1, 1]]},
    )
    with pytest.raises(CodeAlgebraError, match="CSS commutation"):
        build_code(bad_cfg)


def test_api_custom_code_save_live_sweep_and_reproducible_zip_bundle(tmp_path: Path) -> None:
    db_path = tmp_path / "lab.db"
    api = create_app(db_path=db_path)
    client = TestClient(api)

    # 1. Save custom Steane [[7,1,3]] raw CSS code via API
    save_res = client.post(
        "/api/codes/save",
        json={
            "code_id": "steane7",
            "code_config": {
                "family": "css",
                "params": {"hx": STEANE_H, "hz": STEANE_H, "d_nominal": 3},
            },
        },
    )
    assert save_res.status_code == 200
    saved = save_res.json()
    assert saved["saved"] is True
    assert saved["code"]["code_id"] == "steane7"
    assert saved["code"]["n"] == 7
    assert saved["code"]["k"] == 1

    # 2. Verify it appears in /api/codes/presets
    presets_res = client.get("/api/codes/presets")
    assert presets_res.status_code == 200
    presets = presets_res.json()["presets"]
    steane_entry = next((p for p in presets if p["id"] == "steane7"), None)
    assert steane_entry is not None
    assert steane_entry["is_custom"] is True

    # 3. Run a live benchmark sweep on the saved custom code
    exp_res = client.post(
        "/api/experiments/run",
        json={
            "suite_id": "steane_custom_suite",
            "code_preset": "steane7",
            "simulation_mode": "code_capacity",
            "basis": "Z",
            "noise_type": "depolarizing",
            "p_values": [0.02, 0.05],
            "decoders": ["bposd", "bplsd"],
            "shots_per_point": 40,
            "seed": 11,
        },
    )
    assert exp_res.status_code == 200
    assert exp_res.json()["created_count"] == 4

    # 4. Run live single-shot CPU decoding on the saved custom code
    dec_res = client.post(
        "/api/decode/live",
        json={
            "code_config": steane_entry["config"],
            "basis": "Z",
            "error_vector": [1, 0, 0, 0, 0, 0, 0],
            "p": 0.04,
        },
    )
    assert dec_res.status_code == 200
    dec_data = dec_res.json()
    assert dec_data["code_name"] == "steane7"
    assert any(d["label"] == "bposd" and d["supported"] for d in dec_data["decoders"])

    # 5. Download full reproducible ZIP bundle and verify every SHA-256 checksum
    zip_res = client.get("/api/export/bundle?suite_id=steane_custom_suite")
    assert zip_res.status_code == 200
    assert zip_res.headers["content-type"] == "application/zip"

    with zipfile.ZipFile(io.BytesIO(zip_res.content), mode="r") as zf:
        names = set(zf.namelist())
        for required in (
            "catalog.db",
            "custom_codes.json",
            "results.json",
            "table.tex",
            "reproduce.py",
            "README_BUNDLE.md",
            "bundle_manifest.json",
        ):
            assert required in names

        manifest = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))
        assert manifest["counts"]["runs"] == 4
        assert manifest["counts"]["custom_codes"] == 1
        assert manifest["counts"]["shot_reservoirs"] == 4
        for arcname, expected_sha in manifest["sha256"].items():
            actual_sha = hashlib.sha256(zf.read(arcname)).hexdigest()
            assert actual_sha == expected_sha

        custom_codes_json = json.loads(zf.read("custom_codes.json").decode("utf-8"))
        assert custom_codes_json[0]["code_id"] == "steane7"

    # 6. Delete custom code cleanly
    del_res = client.delete("/api/codes/steane7")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True


def test_cli_register_custom_code_train_and_export_bundle(tmp_path: Path) -> None:
    runner = CliRunner()
    db_path = tmp_path / "cli_lab.db"
    code_yaml = tmp_path / "steane.yaml"
    code_yaml.write_text(
        json.dumps(
            {
                "family": "css",
                "params": {"hx": STEANE_H, "hz": STEANE_H, "d_nominal": 3},
            }
        ),
        encoding="utf-8",
    )

    r1 = runner.invoke(
        cli_app,
        ["code", "register", "--id", "steane7", "--config", str(code_yaml), "--db", str(db_path)],
    )
    assert r1.exit_code == 0, r1.output

    r2 = runner.invoke(cli_app, ["code", "inspect", "--code", "steane7", "--db", str(db_path)])
    assert r2.exit_code == 0, r2.output
    assert "steane7" in r2.output

    models_dir = tmp_path / "models"
    r3 = runner.invoke(
        cli_app,
        [
            "train",
            "--code",
            "steane7",
            "--db",
            str(db_path),
            "--hidden-dim",
            "8",
            "--num-iters",
            "2",
            "--epochs",
            "2",
            "--train-shots",
            "80",
            "--no-qat",
            "--out-dir",
            str(models_dir),
        ],
    )
    assert r3.exit_code == 0, r3.output
    assert (models_dir / "steane7_equivariant_mpnn_fp32.onnx").exists()
    assert (models_dir / "steane7_equivariant_mpnn_int8_ptq.onnx").exists()

    out_zip = tmp_path / "steane_bundle.zip"
    r4 = runner.invoke(
        cli_app,
        [
            "export-bundle",
            "--db",
            str(db_path),
            "--models-dir",
            str(models_dir),
            "--out",
            str(out_zip),
        ],
    )
    assert r4.exit_code == 0, r4.output
    assert out_zip.exists()
    with zipfile.ZipFile(out_zip, mode="r") as zf:
        manifest = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))
        assert manifest["counts"]["custom_codes"] == 1
        assert manifest["counts"]["onnx_models"] == 2
