"""Generate a real, G0-G5 verified local CPU seed bundle in `bundles/v1_seed/`.

Produces authentic trained EquivariantMPNN FP32 + INT8-PTQ + INT8-QAT ONNX checkpoints
(Surface d=3, HGP-25, BB-18, and zero-shot BB-72 transferred from BB-18), verified
multi-decoder accuracy sweeps, paired quantization-flip records, and batch-1/batch-64
latency & QPU backlog profiles — powering Phase 3 (FastAPI + MCP) and Phase 4 (Web UI)
with 100% genuine measured data.
"""

from __future__ import annotations

from pathlib import Path

from decoderlab.bench.latency import benchmark_classical_latency, benchmark_onnx_latency
from decoderlab.codes.registry import build_code, resolve_preset_config
from decoderlab.decoders.registry import build_decoder
from decoderlab.models.graph import extract_tanner_orbit_graph
from decoderlab.models.mpnn import EquivariantMPNN
from decoderlab.models.train import TrainConfig, train_mpnn
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.quantization.flips import analyze_quantization_flips
from decoderlab.quantization.onnx_export import (
    export_model_to_onnx,
    quantize_onnx_static_int8,
    save_model_manifest,
)
from decoderlab.runner.sweep import run_experiment_recipe
from decoderlab.schemas import (
    CodeConfig,
    DecoderConfig,
    ExperimentRecipe,
    ModelManifest,
    NoiseConfig,
)
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g5_equivariance


def build_seed_bundle(bundle_dir: Path = Path("bundles/v1_seed")) -> dict[str, int]:
    """Build and verify the reproducible v1_seed benchmark & model bundle."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    models_dir = bundle_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    db_path = bundle_dir / "catalog.db"
    if db_path.exists():
        db_path.unlink()
    store = RunStore(db_path)

    suite_id = "v1_flagship_seed"
    trained_fp32: dict[str, EquivariantMPNN] = {}
    trained_qat: dict[str, EquivariantMPNN] = {}
    onnx_paths: dict[tuple[str, str], Path] = {}
    manifests_by_key: dict[tuple[str, str], ModelManifest] = {}

    # 1. Train & quantize EquivariantMPNN (C=32, T=3, syndrome_bce) for surface_d3, hgp25, bb18
    for preset in ("surface_d3", "hgp25", "bb18"):
        cfg = resolve_preset_config(preset)
        inst = build_code(cfg)
        tcfg = TrainConfig(
            arch="equivariant_mpnn",
            hidden_dim=32,
            num_iters=3,
            train_shots=1200,
            val_shots=240,
            epochs=6,
            batch_size=64,
            p_values=(0.015, 0.03, 0.05, 0.07),
            loss_type="syndrome_bce",
            seed=42,
        )
        model_fp32, m_fp32 = train_mpnn(inst, basis="Z", config=tcfg)
        assert isinstance(model_fp32, EquivariantMPNN)
        trained_fp32[preset] = model_fp32
        g5 = run_gate_g5_equivariance(model_fp32, inst, basis="Z")

        fp32_path = export_model_to_onnx(model_fp32, models_dir / f"{preset}_equiv_fp32.onnx")
        cal_ds = sample_dataset(inst, NoiseConfig(p=0.04), shots=128, seed=77, basis="Z")
        ptq_path = quantize_onnx_static_int8(
            fp32_path,
            models_dir / f"{preset}_equiv_int8_ptq.onnx",
            cal_ds.syndromes,
            cal_ds.channel_llrs,
        )

        # INT8-QAT fine-tuning (train_mpnn deep-copies init_model so model_fp32 stays untouched)
        qat_cfg = TrainConfig(
            arch="equivariant_mpnn",
            hidden_dim=32,
            num_iters=3,
            train_shots=1000,
            val_shots=200,
            epochs=3,
            batch_size=64,
            lr=1e-3,
            p_values=(0.015, 0.03, 0.05, 0.07),
            loss_type="syndrome_bce",
            seed=43,
            qat=True,
        )
        model_qat, _ = train_mpnn(inst, basis="Z", config=qat_cfg, init_model=model_fp32)
        assert isinstance(model_qat, EquivariantMPNN)
        trained_qat[preset] = model_qat
        qat_tmp = export_model_to_onnx(model_qat, models_dir / f".{preset}_qat_tmp.onnx")
        qat_path = quantize_onnx_static_int8(
            qat_tmp,
            models_dir / f"{preset}_equiv_int8_qat.onnx",
            cal_ds.syndromes,
            cal_ds.channel_llrs,
        )
        qat_tmp.unlink(missing_ok=True)

        for prec, path in (("fp32", fp32_path), ("int8_ptq", ptq_path), ("int8_qat", qat_path)):
            mf = ModelManifest(
                model_id=f"{preset}_equiv_{prec}",
                arch="equivariant_mpnn",
                code_config=cfg,
                precision=prec,  # type: ignore[arg-type]
                hidden_dim=32,
                num_iters=3,
                num_orbits=inst.num_z_orbits,
                num_params=m_fp32.num_params,
                file_size_kb=path.stat().st_size / 1024.0,
                onnx_path=str(path.relative_to(bundle_dir)),
                gate_g5=g5,
            )
            save_model_manifest(mf, path.with_suffix(".manifest.json"))
            store.save_model_manifest(mf)
            onnx_paths[(preset, prec)] = path
            manifests_by_key[(preset, prec)] = mf

    # 2. Authentic Zero-shot transfer BB-18 -> BB-72: separate FP32, PTQ, and genuine QAT
    bb72_cfg = resolve_preset_config("bb72")
    bb72 = build_code(bb72_cfg)
    bb72_graph = extract_tanner_orbit_graph(bb72, "Z")
    bb72_fp32_model = trained_fp32["bb18"].transfer_weights_to(bb72_graph)
    bb72_qat_model = trained_qat["bb18"].transfer_weights_to(bb72_graph)
    g5_bb72 = run_gate_g5_equivariance(bb72_fp32_model, bb72, basis="Z")
    cal72 = sample_dataset(bb72, NoiseConfig(p=0.03), shots=128, seed=88, basis="Z")

    bb72_fp32 = export_model_to_onnx(bb72_fp32_model, models_dir / "bb72_zeroshot_equiv_fp32.onnx")
    bb72_ptq = quantize_onnx_static_int8(
        bb72_fp32,
        models_dir / "bb72_zeroshot_equiv_int8_ptq.onnx",
        cal72.syndromes,
        cal72.channel_llrs,
    )
    bb72_qat_tmp = export_model_to_onnx(bb72_qat_model, models_dir / ".bb72_qat_tmp.onnx")
    bb72_qat = quantize_onnx_static_int8(
        bb72_qat_tmp,
        models_dir / "bb72_zeroshot_equiv_int8_qat.onnx",
        cal72.syndromes,
        cal72.channel_llrs,
    )
    bb72_qat_tmp.unlink(missing_ok=True)

    for prec, path in (("fp32", bb72_fp32), ("int8_ptq", bb72_ptq), ("int8_qat", bb72_qat)):
        mf = ModelManifest(
            model_id=f"bb72_zeroshot_equiv_{prec}",
            arch="equivariant_mpnn",
            code_config=bb72_cfg,
            source_code_preset="bb18",
            precision=prec,  # type: ignore[arg-type]
            hidden_dim=32,
            num_iters=3,
            num_orbits=bb72.num_z_orbits,
            num_params=bb72_fp32_model.num_trainable_params(),
            file_size_kb=path.stat().st_size / 1024.0,
            onnx_path=str(path.relative_to(bundle_dir)),
            gate_g5=g5_bb72,
        )
        save_model_manifest(mf, path.with_suffix(".manifest.json"))
        store.save_model_manifest(mf)
        onnx_paths[("bb72", prec)] = path
        manifests_by_key[("bb72", prec)] = mf

    # 3. Verified multi-decoder accuracy sweeps (code-capacity + circuit-level Surface d=3)
    p_sweep = [NoiseConfig(noise_type="depolarizing", p=p) for p in (0.01, 0.02, 0.04, 0.06)]
    for preset in ("surface_d3", "bb18", "bb72"):
        cfg = resolve_preset_config(preset)
        decs = [
            DecoderConfig(name="bposd", params={"max_iter": 25, "osd_order": 0}),
            DecoderConfig(name="bplsd", params={"max_iter": 25, "lsd_order": 0}),
            DecoderConfig(
                name="equivariant_mpnn",
                params={"onnx_path": str(onnx_paths[(preset, "fp32")]), "precision": "fp32"},
            ),
            DecoderConfig(
                name="equivariant_mpnn",
                params={
                    "onnx_path": str(onnx_paths[(preset, "int8_qat")]),
                    "precision": "int8_qat",
                },
            ),
            DecoderConfig(
                name="equivariant_mpnn_osd",
                params={
                    "onnx_path": str(onnx_paths[(preset, "int8_qat")]),
                    "precision": "int8_qat",
                },
            ),
        ]
        if preset == "surface_d3":
            decs.insert(0, DecoderConfig(name="mwpm", params={"erasure_aware": False}))

        run_experiment_recipe(
            ExperimentRecipe(
                suite_id=suite_id,
                code=cfg,
                simulation_mode="code_capacity",
                basis="Z",
                rounds=1,
                noise_sweep=p_sweep,
                decoders=decs,
                shots_per_point=800,
                target_failures=20,
                max_shots=2400,
                seed=42,
                max_reservoir_shots=60,
            ),
            store,
        )

    # Circuit-level multi-round Surface d=3 sweep (demonstrates Mode B Spacetime Inspector)
    run_experiment_recipe(
        ExperimentRecipe(
            suite_id=suite_id,
            code=CodeConfig(family="surface", distance=3),
            simulation_mode="circuit_level",
            basis="Z",
            rounds=3,
            noise_sweep=[NoiseConfig(p=0.002), NoiseConfig(p=0.005), NoiseConfig(p=0.01)],
            decoders=[
                DecoderConfig(name="mwpm", params={"erasure_aware": False}),
                DecoderConfig(name="bposd", params={"max_iter": 25, "osd_order": 0}),
            ],
            shots_per_point=800,
            target_failures=20,
            max_shots=2400,
            seed=77,
            max_reservoir_shots=60,
        ),
        store,
    )

    # 4. Paired Quantization-Flip Diagnostics (FP32 vs INT8-PTQ & INT8-QAT)
    for preset in ("surface_d3", "bb18", "bb72"):
        cfg = resolve_preset_config(preset)
        inst = build_code(cfg)
        noise = NoiseConfig(noise_type="depolarizing", p=0.04)
        built = build_stim_circuit(inst, noise, simulation_mode="code_capacity", basis="Z")
        ds = sample_dataset(inst, noise, shots=500, seed=555, simulation_mode="code_capacity")

        dec_fp32 = build_decoder(
            DecoderConfig(
                name="equivariant_mpnn",
                params={"onnx_path": str(onnx_paths[(preset, "fp32")]), "precision": "fp32"},
            )
        )
        dec_fp32.prepare(inst, built)
        res_fp32 = dec_fp32.decode_batch(ds.syndromes, channel_llrs=ds.channel_llrs)

        for qmode in ("int8_ptq", "int8_qat"):
            if (preset, qmode) not in onnx_paths:
                continue
            dec_q = build_decoder(
                DecoderConfig(
                    name="equivariant_mpnn",
                    params={"onnx_path": str(onnx_paths[(preset, qmode)]), "precision": qmode},
                )
            )
            dec_q.prepare(inst, built)
            res_q = dec_q.decode_batch(ds.syndromes, channel_llrs=ds.channel_llrs)
            flip = analyze_quantization_flips(
                suite_id=suite_id,
                code_config=cfg,
                noise_config=noise,
                basis="Z",
                fp32_model_id=manifests_by_key[(preset, "fp32")].model_id,
                quant_model_id=manifests_by_key[(preset, qmode)].model_id,
                quant_mode=qmode,  # type: ignore[arg-type]
                dataset=ds,
                fp32_result=res_fp32,
                quant_result=res_q,
                fp32_size_kb=manifests_by_key[(preset, "fp32")].file_size_kb,
                quant_size_kb=manifests_by_key[(preset, qmode)].file_size_kb,
            )
            store.save_quant_flip(flip)

    # 5. Batch-1 & Batch-64 Latency & Backlog Profiles (ONNX + Classical)
    for (preset, prec), onnx_file in onnx_paths.items():
        cfg = resolve_preset_config(preset)
        inst = build_code(cfg)
        for bsz in (1, 64):
            prof = benchmark_onnx_latency(
                suite_id=suite_id,
                code_config=cfg,
                onnx_path=onnx_file,
                precision=prec,  # type: ignore[arg-type]
                num_checks=int(inst.hz.shape[0]),
                num_data=inst.n,
                decoder_name="equivariant_mpnn",
                batch_size=bsz,
                warmup_iters=15,
                measure_iters=100,
            )
            store.save_latency_profile(prof)

    for preset in ("surface_d3", "bb18", "bb72"):
        cfg = resolve_preset_config(preset)
        for dname in ("bposd", "bplsd") + (("mwpm",) if preset == "surface_d3" else ()):
            prof = benchmark_classical_latency(
                suite_id=suite_id,
                code_config=cfg,
                noise_config=NoiseConfig(p=0.04),
                decoder_config=DecoderConfig(name=dname, params={"max_iter": 25}),
                warmup_iters=10,
                measure_iters=80,
            )
            store.save_latency_profile(prof)

    return {
        "runs": len(store.list_runs()),
        "models": len(store.list_model_manifests()),
        "latency_profiles": len(store.list_latency_profiles()),
        "quant_flips": len(store.list_quant_flips()),
    }


if __name__ == "__main__":
    summary = build_seed_bundle()
    print("Seed bundle built successfully:", summary)
