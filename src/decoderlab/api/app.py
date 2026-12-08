"""Stateless, PyTorch-free CPU FastAPI backend powering DecoderLab's 3-Workspace Web Workbench."""

from __future__ import annotations

import csv
import io
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from decoderlab import __version__
from decoderlab.agent.diagnosis import DiagnosisAgent
from decoderlab.agent.tools import DecoderLabTools
from decoderlab.codes.base import CodeAlgebraError
from decoderlab.codes.registry import (
    build_code,
    list_code_presets,
    resolve_preset_config,
)
from decoderlab.decoders.base import UnsupportedDecoderError
from decoderlab.decoders.registry import build_decoder, list_registered_decoders
from decoderlab.noise.circuits import build_stim_circuit, effective_flip_probability
from decoderlab.noise.dataset import sample_dataset
from decoderlab.runner.sweep import run_experiment_recipe
from decoderlab.schemas import (
    QPU_CYCLE_DEADLINES_US,
    CodeConfig,
    CustomCodeRecord,
    DecoderConfig,
    ExperimentRecipe,
    NoiseConfig,
)
from decoderlab.store.bundle import _format_latex_table, export_reproducible_bundle
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g0, run_gate_g1, run_gate_g2


class LiveDecodeRequest(BaseModel):
    """Request payload for Workspace 3's Live CPU Syndrome & Precision Debugger."""

    code_config: CodeConfig
    basis: Literal["X", "Z"] = "Z"
    error_vector: list[int] | None = None
    syndrome: list[int] | None = None
    erasure_mask: list[int] | None = None
    p: float = Field(default=0.04, ge=0.0, le=0.5)
    sample_random: bool = False
    seed: int = 42


class DiagnoseRequest(BaseModel):
    """Request payload for triggering a stateless diagnosis run (deterministic or BYOK)."""

    suite_id: str = "v1_flagship_seed"
    code_preset: str = "bb72"
    qpu_deadline_us: float = Field(default=100.0, gt=0.0)
    goal: str | None = None
    provider: Literal["deterministic", "openai", "anthropic", "gemini"] = "deterministic"
    api_key: str | None = None
    counterfactual_shots: int = Field(default=200, ge=20, le=2000)
    persist_trace: bool = False


class ExportBundleRequest(BaseModel):
    """Request payload for Journal-Light reproducible publication export."""

    suite_id: str | None = None
    run_ids: list[str] | None = None
    title: str = "DecoderLab Benchmark Comparison"


class LiveExperimentRequest(BaseModel):
    """Request payload for running a live CPU-bounded custom QEC sweep from the web UI."""

    suite_id: str = "custom_live"
    code_preset: str = "bb18"
    simulation_mode: Literal["code_capacity", "phenomenological", "circuit_level"] = "code_capacity"
    basis: Literal["X", "Z", "CSS"] = "Z"
    rounds: int = Field(default=1, ge=1, le=5)
    noise_type: Literal["depolarizing", "z_biased", "erasure", "crosstalk"] = "depolarizing"
    p_values: list[float] = Field(
        default_factory=lambda: [0.01, 0.03, 0.05], min_length=1, max_length=6
    )
    eta: float = Field(default=1.0, gt=0.0)
    p_erasure: float = Field(default=0.0, ge=0.0, le=0.5)
    p_crosstalk: float = Field(default=0.0, ge=0.0, le=0.5)
    decoders: list[str] = Field(default_factory=lambda: ["bposd", "equivariant_mpnn_int8_qat"])
    shots_per_point: int = Field(default=150, ge=20, le=1000)
    seed: int = 42


class SaveCustomCodeRequest(BaseModel):
    """Request payload for verifying and persisting a custom algebraic CSS code."""

    code_id: str = Field(min_length=2, max_length=48)
    label: str | None = None
    code_config: CodeConfig


class NoisePreviewRequest(BaseModel):
    """Request payload for live Stim noise simulation & visual data inspection (Stage 02)."""

    code_preset: str = "bb18"
    simulation_mode: Literal["code_capacity", "phenomenological", "circuit_level"] = "code_capacity"
    basis: Literal["X", "Z"] = "Z"
    rounds: int = Field(default=1, ge=1, le=5)
    noise_type: Literal["depolarizing", "z_biased", "erasure", "crosstalk"] = "depolarizing"
    p: float = Field(default=0.04, ge=0.0, le=0.5)
    eta: float = Field(default=1.0, gt=0.0)
    p_erasure: float = Field(default=0.0, ge=0.0, le=0.5)
    p_crosstalk: float = Field(default=0.0, ge=0.0, le=0.5)
    shots: int = Field(default=200, ge=20, le=500)
    seed: int = 42


def _estimate_param_compression(
    n: int, m: int, num_orbits: int, hidden_dim: int = 32, num_iters: int = 3
) -> dict[str, Any]:
    """Analytical parameter count comparison: EquivariantMPNN vs StandardMPNN (PyTorch-free)."""
    # Equivariant: v_init + c_init + T*(2*K*C*C + 2*(C+1)*C + 2*C) + readout_hidden + readout
    eq_params = (
        (hidden_dim * 2) * 2
        + num_iters
        * (
            2 * num_orbits * hidden_dim * hidden_dim
            + 2 * (hidden_dim + 1) * hidden_dim
            + 2 * hidden_dim
        )
        + (hidden_dim * hidden_dim + hidden_dim)
        + (hidden_dim + 1)
    )
    # Standard: node positional embeddings + dense node_mixer((n+m) -> n*C) + layers
    std_params = (
        (n + m) * hidden_dim
        + (n + m + 1) * (n * hidden_dim)
        + num_iters * (2 * (hidden_dim * hidden_dim + hidden_dim))
        + (hidden_dim * hidden_dim + hidden_dim)
        + (hidden_dim + 1)
    )
    return {
        "hidden_dim": hidden_dim,
        "num_iters": num_iters,
        "equivariant_params": eq_params,
        "standard_params": std_params,
        "reduction_factor": round(std_params / max(1, eq_params), 2),
    }


def _find_onnx_checkpoints(models_dir: Path, code_name: str) -> dict[str, Path]:
    """Locate static FP32 and INT8-QAT/PTQ ONNX checkpoints matching `code_name`."""
    found: dict[str, Path] = {}
    if not models_dir.exists():
        return found
    for prec in ("fp32", "int8_qat", "int8_ptq"):
        matches = sorted(models_dir.glob(f"{code_name}*{prec}.onnx"))
        if matches:
            found[prec] = matches[0]
    return found


def create_app(
    db_path: Path | str | None = None,
    models_dir: Path | str | None = None,
    static_dir: Path | str | None = None,
) -> FastAPI:
    """Create the stateless CPU FastAPI application."""
    resolved_db = Path(db_path or os.environ.get("DECODERLAB_DB", "bundles/v1_seed/catalog.db"))
    resolved_models = Path(
        models_dir or os.environ.get("DECODERLAB_MODELS_DIR", str(resolved_db.parent / "models"))
    )
    store = RunStore(resolved_db)
    tools = DecoderLabTools(store, models_dir=resolved_models)
    agent = DiagnosisAgent(tools)

    api = FastAPI(
        title="DecoderLab API",
        version=__version__,
        description=(
            "Stateless CPU REST API for Algebraic Quantum Code Construction, "
            "ONNX FP32/INT8 Live Decoding, QPU Latency Profiling, and Agentic Diagnostics."
        ),
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        runs = store.list_runs()
        suites = sorted({r.suite_id for r in runs})
        return {
            "status": "ok",
            "version": __version__,
            "cpu_live_mode": True,
            "pytorch_loaded": False,
            "db_path": str(resolved_db),
            "suites": suites,
            "counts": {
                "runs": len(runs),
                "models": len(store.list_model_manifests()),
                "latency_profiles": len(store.list_latency_profiles()),
                "quant_flips": len(store.list_quant_flips()),
                "agent_traces": len(store.list_agent_traces()),
                "custom_codes": len(store.list_custom_codes()),
            },
            "qpu_deadlines_us": QPU_CYCLE_DEADLINES_US,
        }

    @api.get("/api/codes/presets")
    def get_code_presets() -> dict[str, Any]:
        builtin = [{**p, "is_custom": False} for p in list_code_presets()]
        custom = [
            {
                "id": cc.code_id,
                "family": cc.code_config.family,
                "label": cc.label,
                "config": cc.code_config.model_dump(),
                "is_custom": True,
            }
            for cc in store.list_custom_codes()
        ]
        return {"presets": builtin + custom}

    @api.post("/api/codes/save")
    def save_custom_code(req: SaveCustomCodeRequest) -> dict[str, Any]:
        slug = re.sub(r"[^a-z0-9_]+", "_", req.code_id.lower().strip()).strip("_")
        if len(slug) < 2:
            raise HTTPException(
                status_code=422,
                detail="code_id must contain at least 2 alphanumeric characters.",
            )
        builtin_ids = {p["id"] for p in list_code_presets()}
        if slug in builtin_ids:
            raise HTTPException(
                status_code=422,
                detail=f"'{slug}' conflicts with a built-in preset ID; choose a distinct name.",
            )

        clean_params = dict(req.code_config.params)
        clean_params["name"] = slug
        normalized_cfg = CodeConfig(
            family=req.code_config.family,
            preset=None,
            distance=req.code_config.distance,
            params=clean_params,
        )
        try:
            inst = build_code(normalized_cfg)
        except CodeAlgebraError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        g0 = run_gate_g0(inst)
        if not g0.passed:
            raise HTTPException(status_code=422, detail=f"Gate G0 failed: {g0.detail}")

        d_str = str(inst.d_nominal) if inst.d_nominal is not None else "?"
        label = (req.label or "").strip() or f"{slug} [[{inst.n}, {inst.k}, {d_str}]]"
        rec = CustomCodeRecord(
            code_id=slug,
            label=label,
            code_config=normalized_cfg,
            n=inst.n,
            k=inst.k,
            d_nominal=inst.d_nominal,
        )
        store.save_custom_code(rec)
        return {
            "saved": True,
            "code": rec.model_dump(mode="json"),
            "gate_g0": g0.model_dump(),
            "summary": inst.to_summary_dict(),
        }

    @api.delete("/api/codes/{code_id}")
    def delete_custom_code(code_id: str) -> dict[str, Any]:
        deleted = store.delete_custom_code(code_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Custom code '{code_id}' not found.")
        return {"deleted": True, "code_id": code_id}

    @api.post("/api/codes/inspect")
    def inspect_code(config: CodeConfig) -> dict[str, Any]:
        try:
            code = build_code(config)
        except CodeAlgebraError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        g0 = run_gate_g0(code)
        checkpoints = _find_onnx_checkpoints(resolved_models, code.name)
        m_z = int(code.hz.shape[0])
        comp = _estimate_param_compression(code.n, m_z, code.num_z_orbits)

        return {
            "summary": code.to_summary_dict(),
            "gate_g0": g0.model_dump(),
            "param_compression": comp,
            "onnx_models_available": sorted(checkpoints),
            "hx": code.hx.astype(int).tolist(),
            "hz": code.hz.astype(int).tolist(),
            "lx": code.lx.astype(int).tolist(),
            "lz": code.lz.astype(int).tolist(),
            "data_coords": [list(pt) for pt in code.data_coords],
            "check_x_coords": [list(pt) for pt in code.check_x_coords],
            "check_z_coords": [list(pt) for pt in code.check_z_coords],
            "edges": [
                {
                    "check_idx": e.check_idx,
                    "data_idx": e.data_idx,
                    "check_type": e.check_type,
                    "orbit_id": e.orbit_id,
                }
                for e in code.edges
            ],
        }

    @api.get("/api/runs")
    def list_runs(
        suite_id: str | None = Query(default=None),
        code_family: str | None = Query(default=None),
        decoder_name: str | None = Query(default=None),
    ) -> dict[str, Any]:
        runs = store.list_runs(
            suite_id=suite_id, code_family=code_family, decoder_name=decoder_name
        )
        g2 = run_gate_g2(runs)
        return {
            "gate_g2": g2.model_dump(),
            "runs": [r.model_dump(mode="json") for r in runs],
        }

    @api.get("/api/runs/{run_id}")
    def get_run(run_id: str) -> dict[str, Any]:
        try:
            rec = store.get_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return rec.model_dump(mode="json")

    @api.get("/api/runs/{run_id}/shots")
    def get_run_shots(run_id: str, limit: int = Query(default=60, ge=1, le=200)) -> dict[str, Any]:
        try:
            rec = store.get_run(run_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        shots = store.load_shots(run_id)[:limit]
        return {"run_id": run_id, "simulation_mode": rec.simulation_mode, "shots": shots}

    @api.get("/api/latency")
    def list_latency(
        suite_id: str | None = Query(default=None),
        batch_size: int | None = Query(default=None),
    ) -> dict[str, Any]:
        profs = store.list_latency_profiles(suite_id=suite_id, batch_size=batch_size)
        return {
            "qpu_deadlines_us": QPU_CYCLE_DEADLINES_US,
            "profiles": [p.model_dump(mode="json") for p in profs],
        }

    @api.get("/api/quant-flips")
    def list_quant_flips(suite_id: str | None = Query(default=None)) -> dict[str, Any]:
        flips = store.list_quant_flips(suite_id=suite_id)
        return {"quant_flips": [f.model_dump(mode="json") for f in flips]}

    @api.get("/api/models")
    def list_models() -> dict[str, Any]:
        manifests = store.list_model_manifests()
        return {"models": [m.model_dump(mode="json") for m in manifests]}

    @api.get("/api/decoders")
    def list_decoders() -> dict[str, Any]:
        """List all registered classical, neural, and custom plugin decoders + capabilities."""
        builtin_meta: dict[str, dict[str, Any]] = {
            "mwpm": {
                "kind": "classical",
                "title": "MWPM (PyMatching)",
                "description": "Minimum-Weight Perfect Matching with optional erasure reweighting.",
                "families": ["surface"],
                "supports_erasure": True,
                "supports_spacetime": True,
            },
            "bposd": {
                "kind": "classical",
                "title": "BP + OSD (Damped Min-Sum)",
                "description": (
                    "Belief Propagation (ms_scaling=0.625) + Ordered Statistics Decoding."
                ),
                "families": ["surface", "hgp", "bb", "css"],
                "supports_erasure": True,
                "supports_spacetime": True,
            },
            "bplsd": {
                "kind": "classical",
                "title": "BP + LSD (Localized Statistics)",
                "description": (
                    "Damped Belief Propagation with fast Localized Statistics post-processing."
                ),
                "families": ["surface", "hgp", "bb", "css"],
                "supports_erasure": True,
                "supports_spacetime": True,
            },
            "equivariant_mpnn": {
                "kind": "neural",
                "title": "EquivariantMPNN (ONNX FP32 / INT8)",
                "description": "Automorphism orbit-equivariant MPNN with zero-shot transfer & QAT.",
                "families": ["surface", "hgp", "bb", "css"],
                "supports_erasure": True,
                "supports_spacetime": False,
            },
            "equivariant_mpnn_osd": {
                "kind": "hybrid",
                "title": "EquivariantMPNN + OSD-0 Hybrid",
                "description": "Neural posterior prior with OSD-0 fallback guaranteeing 100% Hc=s.",
                "families": ["surface", "hgp", "bb", "css"],
                "supports_erasure": True,
                "supports_spacetime": False,
            },
        }
        items = []
        for name in list_registered_decoders():
            meta = builtin_meta.get(
                name,
                {
                    "kind": "custom",
                    "title": name,
                    "description": (
                        "User-registered custom decoder plugin via dl.register_decoder()."
                    ),
                    "families": ["surface", "hgp", "bb", "css"],
                    "supports_erasure": False,
                    "supports_spacetime": False,
                },
            )
            items.append({"name": name, "is_custom": name not in builtin_meta, **meta})
        return {
            "decoders": items,
            "models": [m.model_dump(mode="json") for m in store.list_model_manifests()],
        }

    @api.post("/api/noise/preview")
    def preview_noise_dataset(req: NoisePreviewRequest) -> dict[str, Any]:
        """Sample a live CPU Stim noise dataset and return visual distribution diagnostics."""
        try:
            code_cfg = resolve_preset_config(req.code_preset, store=store)
            code = build_code(code_cfg)
        except CodeAlgebraError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        noise = NoiseConfig(
            noise_type=req.noise_type,
            p=req.p,
            eta=req.eta,
            p_erasure=req.p_erasure if req.noise_type == "erasure" else 0.0,
            p_crosstalk=req.p_crosstalk if req.noise_type == "crosstalk" else 0.0,
        )
        rounds = 1 if req.simulation_mode == "code_capacity" else req.rounds
        try:
            noiseless = build_stim_circuit(
                code,
                NoiseConfig(noise_type="depolarizing", p=0.0),
                simulation_mode=req.simulation_mode,
                basis=req.basis,
                rounds=rounds,
            )
            gate_g1 = run_gate_g1(code, noiseless, shots=32)
            built = build_stim_circuit(
                code, noise, simulation_mode=req.simulation_mode, basis=req.basis, rounds=rounds
            )
            ds = sample_dataset(
                code,
                noise,
                shots=req.shots,
                seed=req.seed,
                simulation_mode=req.simulation_mode,
                basis=req.basis,
                rounds=rounds,
                split_id="preview",
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        syn_weights = ds.syndromes.sum(axis=1).astype(int)
        max_sw = int(syn_weights.max()) if syn_weights.size else 0
        syn_hist = [
            {"weight": w, "count": int(np.sum(syn_weights == w))} for w in range(max_sw + 1)
        ]

        err_hist: list[dict[str, int]] = []
        mean_err_wt = 0.0
        if ds.errors is not None:
            err_weights = ds.errors.sum(axis=1).astype(int)
            max_ew = int(err_weights.max()) if err_weights.size else 0
            err_hist = [
                {"weight": w, "count": int(np.sum(err_weights == w))} for w in range(max_ew + 1)
            ]
            mean_err_wt = float(np.mean(err_weights))

        check_rates = [round(float(x), 4) for x in ds.syndromes.mean(axis=0)]
        erasure_frac = float(ds.erasure_masks.mean()) if ds.erasure_masks is not None else 0.0
        llrs = ds.channel_llrs
        llr_summary = {
            "min": round(float(np.min(llrs)), 3) if llrs.size else 0.0,
            "mean": round(float(np.mean(llrs)), 3) if llrs.size else 0.0,
            "max": round(float(np.max(llrs)), 3) if llrs.size else 0.0,
        }

        sample_rows = []
        for idx in range(min(8, req.shots)):
            row: dict[str, Any] = {
                "shot_id": idx,
                "syndrome_weight": int(syn_weights[idx]),
                "triggered_checks": np.flatnonzero(ds.syndromes[idx]).astype(int).tolist()[:12],
                "observable": ds.observables[idx].astype(int).tolist(),
            }
            if ds.errors is not None:
                row["error_weight"] = int(ds.errors[idx].sum())
                row["error_qubits"] = np.flatnonzero(ds.errors[idx]).astype(int).tolist()[:12]
            if ds.erasure_masks is not None:
                row["erasure_count"] = int(ds.erasure_masks[idx].sum())
            sample_rows.append(row)

        return {
            "code_id": req.code_preset,
            "code_n": code.n,
            "code_k": code.k,
            "simulation_mode": req.simulation_mode,
            "basis": req.basis,
            "rounds": built.rounds,
            "noise_type": req.noise_type,
            "p": req.p,
            "effective_p_flip": round(effective_flip_probability(noise, req.basis), 6),
            "shots": req.shots,
            "num_detectors": int(ds.syndromes.shape[1]),
            "num_observables": int(ds.observables.shape[1]),
            "circuit_hash": built.circuit_hash,
            "dem_hash": built.dem_hash,
            "gate_g1": gate_g1.model_dump(),
            "mean_error_weight": round(mean_err_wt, 3),
            "mean_syndrome_weight": round(float(np.mean(syn_weights)), 3),
            "nonzero_syndrome_rate": round(float(np.mean(syn_weights > 0)), 4),
            "erasure_fraction": round(erasure_frac, 4),
            "llr_summary": llr_summary,
            "error_weight_hist": err_hist,
            "syndrome_weight_hist": syn_hist,
            "check_trigger_rates": check_rates,
            "sample_shots": sample_rows,
        }

    @api.post("/api/decode/live")
    def decode_live(req: LiveDecodeRequest) -> dict[str, Any]:
        """Run classical & ONNX FP32/INT8 decoders side-by-side live on CPU for a single shot."""
        try:
            code = build_code(req.code_config)
        except CodeAlgebraError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        h_mat = code.hz if req.basis == "Z" else code.hx
        l_mat = code.lz if req.basis == "Z" else code.lx
        m_checks = int(h_mat.shape[0])

        if req.sample_random:
            rng = np.random.default_rng(req.seed)
            p_flip = effective_flip_probability(NoiseConfig(p=req.p), req.basis)
            err = (rng.random(code.n) < p_flip).astype(np.uint8)
            syn = ((h_mat.astype(np.int64) @ err.astype(np.int64)) % 2).astype(np.uint8)
        elif req.error_vector is not None:
            if len(req.error_vector) != code.n:
                raise HTTPException(
                    status_code=422,
                    detail=f"error_vector length {len(req.error_vector)} != code.n ({code.n})",
                )
            err = (np.asarray(req.error_vector, dtype=np.uint8) & np.uint8(1)).astype(np.uint8)
            syn = ((h_mat.astype(np.int64) @ err.astype(np.int64)) % 2).astype(np.uint8)
        elif req.syndrome is not None:
            if len(req.syndrome) != m_checks:
                raise HTTPException(
                    status_code=422,
                    detail=f"syndrome length {len(req.syndrome)} != {m_checks}",
                )
            err = np.zeros(code.n, dtype=np.uint8)
            syn = (np.asarray(req.syndrome, dtype=np.uint8) & np.uint8(1)).astype(np.uint8)
        else:
            err = np.zeros(code.n, dtype=np.uint8)
            syn = np.zeros(m_checks, dtype=np.uint8)

        erasure = (
            np.asarray(req.erasure_mask, dtype=np.uint8) & 1
            if req.erasure_mask is not None and len(req.erasure_mask) == code.n
            else np.zeros(code.n, dtype=np.uint8)
        )
        p_eff = max(1e-5, min(0.49, effective_flip_probability(NoiseConfig(p=req.p), req.basis)))
        base_llr = float(np.log((1.0 - p_eff) / p_eff))
        llrs = np.where(erasure == 1, 0.0, base_llr).astype(np.float32)

        true_obs = ((l_mat.astype(np.int64) @ err.astype(np.int64)) % 2).astype(np.uint8)
        built = build_stim_circuit(
            code, NoiseConfig(p=max(req.p, 0.01)), simulation_mode="code_capacity", basis=req.basis
        )

        results: list[dict[str, Any]] = []
        checkpoints = _find_onnx_checkpoints(resolved_models, code.name)

        candidate_configs: list[tuple[str, DecoderConfig]] = []
        if "fp32" in checkpoints:
            candidate_configs.append(
                (
                    "equivariant_mpnn_fp32",
                    DecoderConfig(
                        name="equivariant_mpnn",
                        params={"onnx_path": str(checkpoints["fp32"]), "precision": "fp32"},
                    ),
                )
            )
        if "int8_qat" in checkpoints:
            candidate_configs.append(
                (
                    "equivariant_mpnn_int8_qat",
                    DecoderConfig(
                        name="equivariant_mpnn",
                        params={"onnx_path": str(checkpoints["int8_qat"]), "precision": "int8_qat"},
                    ),
                )
            )
            candidate_configs.append(
                (
                    "equivariant_mpnn_osd_int8",
                    DecoderConfig(
                        name="equivariant_mpnn_osd",
                        params={"onnx_path": str(checkpoints["int8_qat"]), "precision": "int8_qat"},
                    ),
                )
            )
        if "int8_ptq" in checkpoints:
            candidate_configs.append(
                (
                    "equivariant_mpnn_int8_ptq",
                    DecoderConfig(
                        name="equivariant_mpnn",
                        params={"onnx_path": str(checkpoints["int8_ptq"]), "precision": "int8_ptq"},
                    ),
                )
            )

        candidate_configs.extend(
            [
                ("bposd", DecoderConfig(name="bposd", params={"max_iter": 30, "osd_order": 0})),
                ("bplsd", DecoderConfig(name="bplsd", params={"max_iter": 30, "lsd_order": 0})),
            ]
        )
        if code.family == "surface":
            candidate_configs.append(
                ("mwpm", DecoderConfig(name="mwpm", params={"erasure_aware": bool(erasure.any())}))
            )

        fp32_posteriors: np.ndarray | None = None
        int8_posteriors: np.ndarray | None = None

        for label, dcfg in candidate_configs:
            dec = build_decoder(dcfg)
            try:
                dec.prepare(code, built)
                res = dec.decode_batch(
                    syn[None, :], channel_llrs=llrs[None, :], erasure_masks=erasure[None, :]
                )
            except UnsupportedDecoderError as exc:
                results.append({"label": label, "supported": False, "reason": str(exc)})
                continue

            corr = (
                res.corrections[0]
                if res.corrections is not None
                else np.zeros(code.n, dtype=np.uint8)
            )
            residual = (err ^ corr).astype(int)
            pred_obs = res.observable_preds[0]
            logical_fail = bool(np.any(pred_obs != true_obs))
            post_list = (
                np.round(res.posteriors[0], 4).tolist() if res.posteriors is not None else None
            )
            if label == "equivariant_mpnn_fp32" and res.posteriors is not None:
                fp32_posteriors = res.posteriors[0]
            if label.startswith("equivariant_mpnn_int8") and res.posteriors is not None:
                int8_posteriors = res.posteriors[0]

            results.append(
                {
                    "label": label,
                    "decoder": dcfg.name,
                    "precision": dcfg.params.get("precision", "classical"),
                    "supported": True,
                    "logical_error": logical_fail,
                    "correction": corr.astype(int).tolist(),
                    "correction_weight": int(np.sum(corr)),
                    "residual": residual.tolist(),
                    "observable_pred": pred_obs.astype(int).tolist(),
                    "latency_us": round(float(res.latencies_us[0]), 2),
                    "posteriors": post_list,
                    "bp_converged": (
                        bool(res.diagnostics["bp_converged"][0])
                        if "bp_converged" in res.diagnostics
                        else None
                    ),
                    "bp_iterations": (
                        int(res.diagnostics["bp_iterations"][0])
                        if "bp_iterations" in res.diagnostics
                        else None
                    ),
                }
            )

        posterior_drift = (
            np.round(np.abs(fp32_posteriors - int8_posteriors), 5).tolist()
            if fp32_posteriors is not None and int8_posteriors is not None
            else None
        )
        onnx_notice = (
            None
            if checkpoints
            else "Static ONNX checkpoint not compiled for this topology — classical decoders active"
        )

        return {
            "code_name": code.name,
            "basis": req.basis,
            "error_vector": err.astype(int).tolist(),
            "erasure_mask": erasure.astype(int).tolist(),
            "syndrome": syn.astype(int).tolist(),
            "observable_true": true_obs.astype(int).tolist(),
            "onnx_notice": onnx_notice,
            "posterior_drift_fp32_vs_int8": posterior_drift,
            "decoders": results,
        }

    @api.post("/api/export/bundle")
    def export_publication_bundle(req: ExportBundleRequest) -> dict[str, Any]:
        """Generate Journal-Light reproducible export bundle (CSV, JSON manifest, LaTeX, Python)."""
        if req.run_ids:
            runs = [store.get_run(rid) for rid in req.run_ids]
        else:
            runs = store.list_runs(suite_id=req.suite_id)

        g2 = run_gate_g2(runs)
        csv_buf = io.StringIO()
        writer = csv.writer(csv_buf)
        writer.writerow(
            [
                "run_id",
                "code",
                "decoder",
                "precision",
                "basis",
                "p",
                "shots",
                "failures",
                "ler",
                "ci_low",
                "ci_high",
                "is_upper_bound",
                "upper_bound",
                "p99_us",
                "circuit_hash",
            ]
        )
        for r in runs:
            code_lbl = r.code_config.preset or f"{r.code_config.family}_d{r.code_config.distance}"
            writer.writerow(
                [
                    r.run_id,
                    code_lbl,
                    r.decoder_config.name,
                    r.decoder_config.params.get("precision", "classical"),
                    r.basis,
                    r.noise_config.p,
                    r.num_shots,
                    r.num_logical_errors,
                    r.logical_error_rate,
                    r.ci_low,
                    r.ci_high,
                    r.is_upper_bound,
                    r.upper_bound or "",
                    round(r.latency.p99_us, 2),
                    r.circuit_hash,
                ]
            )

        regen_script = (
            '"""Standalone Journal-Light figure regeneration script (exported by DecoderLab)."""\n'
            "import csv, io\nimport matplotlib.pyplot as plt\n\n"
            f"TITLE = {req.title!r}\n"
            f"CSV_DATA = {csv_buf.getvalue()!r}\n\n"
            "rows = list(csv.DictReader(io.StringIO(CSV_DATA)))\n"
            "fig, ax = plt.subplots(figsize=(6.5, 4.2), facecolor='white')\n"
            "by_series = {}\n"
            "for r in rows:\n"
            "    key = f\"{r['code']} · {r['decoder']} ({r['precision']})\"\n"
            "    by_series.setdefault(key, []).append(r)\n"
            "for label, pts in by_series.items():\n"
            "    pts.sort(key=lambda x: float(x['p']))\n"
            "    xs = [float(x['p']) for x in pts]\n"
            "    ys = [\n"
            "        float(x['upper_bound']) if x['is_upper_bound']=='True' else float(x['ler'])\n"
            "        for x in pts\n"
            "    ]\n"
            "    ax.plot(xs, ys, marker='o', label=label)\n"
            "ax.set_yscale('log')\n"
            "ax.set_xlabel('Physical error rate p')\n"
            "ax.set_ylabel('Block logical failure probability')\n"
            "ax.set_title(TITLE)\n"
            "ax.grid(True, which='both', alpha=0.25)\n"
            "ax.legend(fontsize=8)\n"
            "fig.tight_layout()\n"
            "fig.savefig('decoderlab_figure.pdf')\n"
            "print('Saved decoderlab_figure.pdf')\n"
        )

        return {
            "title": req.title,
            "gate_g2": g2.model_dump(),
            "csv": csv_buf.getvalue(),
            "latex_table": _format_latex_table(runs),
            "manifest": {
                "generator": f"decoderlab=={__version__}",
                "run_count": len(runs),
                "run_ids": [r.run_id for r in runs],
                "git_shas": sorted({r.git_sha for r in runs}),
                "circuit_hashes": sorted({r.circuit_hash for r in runs}),
            },
            "python_script": regen_script,
        }

    @api.get("/api/export/bundle")
    def download_reproducible_bundle(
        suite_id: str | None = Query(default=None),
    ) -> Response:
        """Package catalog.db, custom codes, models, LaTeX, scripts, and SHA-256 manifest as ZIP."""
        safe_suite = re.sub(r"[^a-zA-Z0-9_-]+", "_", suite_id or "all_suites")
        with tempfile.TemporaryDirectory() as tmp_dir:
            zip_path = Path(tmp_dir) / f"decoderlab_{safe_suite}_bundle.zip"
            export_reproducible_bundle(
                store,
                zip_path,
                suite_id=suite_id,
                models_dir=resolved_models,
            )
            payload = zip_path.read_bytes()
        return Response(
            content=payload,
            media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="decoderlab_{safe_suite}_bundle.zip"'
            },
        )

    @api.post("/api/experiments/run")
    def run_live_experiment(req: LiveExperimentRequest) -> dict[str, Any]:
        """Run a CPU-bounded custom QEC experiment sweep live and persist runs to the catalog."""
        try:
            code_cfg = resolve_preset_config(req.code_preset, store=store)
            code_inst = build_code(code_cfg)
        except CodeAlgebraError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        checkpoints = _find_onnx_checkpoints(resolved_models, code_inst.name)
        decoder_cfgs: list[DecoderConfig] = []
        for label in req.decoders:
            if label == "mwpm":
                decoder_cfgs.append(
                    DecoderConfig(
                        name="mwpm",
                        params={"erasure_aware": req.noise_type == "erasure"},
                    )
                )
            elif label == "bposd":
                decoder_cfgs.append(
                    DecoderConfig(name="bposd", params={"max_iter": 25, "osd_order": 0})
                )
            elif label == "bplsd":
                decoder_cfgs.append(
                    DecoderConfig(name="bplsd", params={"max_iter": 25, "lsd_order": 0})
                )
            elif label == "equivariant_mpnn_fp32" and "fp32" in checkpoints:
                decoder_cfgs.append(
                    DecoderConfig(
                        name="equivariant_mpnn",
                        params={"onnx_path": str(checkpoints["fp32"]), "precision": "fp32"},
                    )
                )
            elif label == "equivariant_mpnn_int8_qat" and "int8_qat" in checkpoints:
                decoder_cfgs.append(
                    DecoderConfig(
                        name="equivariant_mpnn",
                        params={"onnx_path": str(checkpoints["int8_qat"]), "precision": "int8_qat"},
                    )
                )
            elif label == "equivariant_mpnn_osd_int8" and "int8_qat" in checkpoints:
                decoder_cfgs.append(
                    DecoderConfig(
                        name="equivariant_mpnn_osd",
                        params={"onnx_path": str(checkpoints["int8_qat"]), "precision": "int8_qat"},
                    )
                )

        if not decoder_cfgs:
            raise HTTPException(
                status_code=422,
                detail="No compatible decoders selected for this code and checkpoint set.",
            )

        noise_sweep = [
            NoiseConfig(
                noise_type=req.noise_type,
                p=float(p),
                eta=req.eta,
                p_erasure=req.p_erasure,
                p_crosstalk=req.p_crosstalk,
            )
            for p in req.p_values
        ]
        recipe = ExperimentRecipe(
            suite_id=req.suite_id,
            code=code_cfg,
            simulation_mode=req.simulation_mode,
            basis=req.basis,
            rounds=req.rounds,
            noise_sweep=noise_sweep,
            decoders=decoder_cfgs,
            shots_per_point=req.shots_per_point,
            seed=req.seed,
            max_reservoir_shots=60,
        )
        try:
            new_runs = run_experiment_recipe(recipe, store)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        g2 = run_gate_g2(new_runs)
        return {
            "suite_id": req.suite_id,
            "created_count": len(new_runs),
            "gate_g2": g2.model_dump(),
            "runs": [r.model_dump(mode="json") for r in new_runs],
        }

    @api.get("/api/agent/traces")
    def list_agent_traces(suite_id: str | None = Query(default=None)) -> dict[str, Any]:
        return {"traces": store.list_agent_traces(suite_id=suite_id)}

    @api.post("/api/agent/diagnose")
    def run_agent_diagnose(req: DiagnoseRequest) -> dict[str, Any]:
        """Run a stateless, citation-verified DiagnosisAgent trace (deterministic or BYOK)."""
        report = agent.run_diagnosis(
            suite_id=req.suite_id,
            code_preset=req.code_preset,
            qpu_deadline_us=req.qpu_deadline_us,
            goal=req.goal,
            provider=req.provider,
            api_key=req.api_key,
            counterfactual_shots=req.counterfactual_shots,
        )
        payload = report.model_dump(mode="json")
        if req.persist_trace:
            store.save_agent_trace(
                report.trace_id, report.suite_id, report.created_at.isoformat(), payload
            )
        return payload

    # Optionally serve built React static bundle for single-container deployment
    if static_dir is not None and Path(static_dir).exists():
        api.mount("/", StaticFiles(directory=str(static_dir), html=True), name="web")

    return api
