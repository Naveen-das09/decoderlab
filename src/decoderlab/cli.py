"""DecoderLab unified CLI (`decoderlab code inspect`, `run`, `compare`)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml
from rich.console import Console
from rich.table import Table

from decoderlab.bench.latency import benchmark_onnx_latency
from decoderlab.codes.registry import (
    build_code,
    code_config_label,
    list_code_presets,
    resolve_preset_config,
)
from decoderlab.hpc.slurm import SlurmEmitConfig, emit_slurm_scripts, merge_hpc_bundle
from decoderlab.runner.sweep import run_experiment_recipe
from decoderlab.schemas import (
    CodeConfig,
    CustomCodeRecord,
    ExperimentRecipe,
    ModelManifest,
    NoiseConfig,
    RunRecord,
)
from decoderlab.store.bundle import export_reproducible_bundle
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g0, run_gate_g2, run_gate_g5_equivariance

app = typer.Typer(
    name="decoderlab",
    help="Algebraic Quantum Codes, Equivariant Neural Decoders & Low-Latency Inference.",
    no_args_is_help=True,
)
code_app = typer.Typer(help="Inspect and validate algebraic quantum CSS codes.")
app.add_typer(code_app, name="code")

console = Console()


@code_app.command("list")
def code_list(
    db: Annotated[
        Path | None, typer.Option("--db", help="Optional SQLite catalog to include custom codes")
    ] = None,
) -> None:
    """List all built-in and saved custom algebraic code presets."""
    table = Table(title="DecoderLab Algebraic Codes")
    table.add_column("ID", style="cyan")
    table.add_column("Family")
    table.add_column("Origin")
    table.add_column("Description")
    for item in list_code_presets():
        table.add_row(str(item["id"]), str(item["family"]), "built-in", str(item["label"]))
    if db is not None and db.exists():
        store = RunStore(db)
        for cc in store.list_custom_codes():
            table.add_row(cc.code_id, cc.code_config.family, "custom", cc.label)
    console.print(table)


@code_app.command("register")
def code_register(
    code_id: Annotated[str, typer.Option("--id", help="Unique identifier for the custom code")],
    config: Annotated[
        Path,
        typer.Option("--config", "-f", exists=True, help="YAML or JSON CodeConfig file"),
    ],
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite catalog")] = Path("catalog.db"),
    label: Annotated[str | None, typer.Option("--label", help="Optional display label")] = None,
) -> None:
    """Register a custom Surface/HGP/BB/raw-CSS code into SQLite after verifying Gate G0."""
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    cfg = CodeConfig.model_validate(raw)
    slug = code_id.lower().strip()
    clean_params = dict(cfg.params)
    clean_params["name"] = slug
    normalized = CodeConfig(
        family=cfg.family, preset=None, distance=cfg.distance, params=clean_params
    )
    inst = build_code(normalized)
    g0 = run_gate_g0(inst)
    if not g0.passed:
        raise typer.BadParameter(f"Gate G0 failed: {g0.detail}")

    d_str = str(inst.d_nominal) if inst.d_nominal is not None else "?"
    rec = CustomCodeRecord(
        code_id=slug,
        label=label or f"{slug} [[{inst.n}, {inst.k}, {d_str}]]",
        code_config=normalized,
        n=inst.n,
        k=inst.k,
        d_nominal=inst.d_nominal,
    )
    store = RunStore(db)
    store.save_custom_code(rec)
    console.print(
        f"[green]Registered custom code '{slug}'[/green] "
        f"\\[[{inst.n}, {inst.k}, {d_str}]] (Gate G0 PASS) -> {db}"
    )


@code_app.command("inspect")
def code_inspect(
    code: Annotated[
        str,
        typer.Option("--code", "-c", help="Code preset ID or custom code ID (e.g. bb18, steane7)"),
    ],
    db: Annotated[
        Path | None, typer.Option("--db", help="Optional SQLite catalog for custom codes")
    ] = None,
) -> None:
    """Construct an algebraic code, verify Gate G0 CSS algebra, and print symmetry orbit summary."""
    store = RunStore(db) if db is not None and db.exists() else None
    cfg = resolve_preset_config(code, store=store)
    inst = build_code(cfg)
    g0 = run_gate_g0(inst)
    summary = inst.to_summary_dict()

    table = Table(title=f"Code Inspection: {inst.name} [[{inst.n}, {inst.k}, {inst.d_nominal}]]")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("Family", str(summary["family"]))
    table.add_row("Parameters [[n, k, d]]", f"\\[[{inst.n}, {inst.k}, {inst.d_nominal}]]")
    table.add_row("Checks (X / Z)", f"{summary['num_x_checks']} / {summary['num_z_checks']}")
    table.add_row(
        "Check Weights (X / Z)",
        f"{summary['x_check_weights']} / {summary['z_check_weights']}",
    )
    table.add_row("Tanner Edges", str(summary["num_edges"]))
    table.add_row(
        "Symmetry Orbits (X / Z)", f"{summary['num_x_orbits']} / {summary['num_z_orbits']}"
    )
    table.add_row("Automorphism Generators", str(summary["num_automorphism_generators"]))
    table.add_row("Gate G0", g0.detail)
    console.print(table)


@app.command("run")
def run_cmd(
    config: Annotated[
        Path, typer.Option("--config", "-f", exists=True, help="YAML experiment recipe")
    ],
    db: Annotated[Path, typer.Option("--db", help="Path to SQLite catalog")] = Path("catalog.db"),
) -> None:
    """Execute a YAML experiment recipe and persist validated runs + shot reservoirs."""
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    recipe = ExperimentRecipe.model_validate(raw)
    store = RunStore(db)
    records = run_experiment_recipe(recipe, store)
    console.print(
        f"[green]Completed {len(records)} validated run(s)[/green] for suite "
        f"[bold]{recipe.suite_id}[/bold] -> {db}"
    )


def _format_latex_table(runs: list[RunRecord]) -> str:
    lines = [
        r"\begin{tabular}{lllrccc}",
        r"\hline",
        r"Run ID & Code & Decoder & $p$ & Basis & Block LER (95\% CI) & $p_{99}$ ($\mu$s) \\",
        r"\hline",
    ]
    for r in runs:
        code_lbl = code_config_label(r.code_config)
        if r.is_upper_bound and r.upper_bound is not None:
            ler_str = f"$< {r.upper_bound:.2e}$"
        else:
            ler_str = f"{r.logical_error_rate:.3e} [{r.ci_low:.2e}, {r.ci_high:.2e}]"
        lines.append(
            f"{r.run_id} & {code_lbl} & {r.decoder_config.name} & {r.noise_config.p:.4g} & "
            f"{r.basis} & {ler_str} & {r.latency.p99_us:.1f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines)


@app.command("compare")
def compare_cmd(
    db: Annotated[Path, typer.Option("--db", exists=True, help="Path to SQLite catalog")] = Path(
        "catalog.db"
    ),
    suite: Annotated[str | None, typer.Option("--suite", help="Filter by suite_id")] = None,
    output_format: Annotated[
        Literal["table", "json", "latex"],
        typer.Option("--format", help="Output format: table, json, or latex"),
    ] = "table",
) -> None:
    """Compare stored runs with Gate G2 protocol checking and table/JSON/LaTeX export."""
    store = RunStore(db)
    runs = store.list_runs(suite_id=suite)
    g2 = run_gate_g2(runs)

    if output_format == "json":
        payload = {
            "gate_g2": g2.model_dump(),
            "runs": [r.model_dump(mode="json") for r in runs],
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    if output_format == "latex":
        typer.echo(_format_latex_table(runs))
        return

    table = Table(title=f"DecoderLab Benchmark Comparison ({len(runs)} runs)")
    table.add_column("Run ID", style="cyan")
    table.add_column("Code")
    table.add_column("Decoder")
    table.add_column("Basis")
    table.add_column("p")
    table.add_column("Block LER (95% CI)")
    table.add_column("p99 (µs)", justify="right")
    for r in runs:
        code_lbl = code_config_label(r.code_config)
        ler_lbl = (
            f"<{r.upper_bound:.2e} (UB)"
            if r.is_upper_bound and r.upper_bound is not None
            else f"{r.logical_error_rate:.3e} [{r.ci_low:.2e}, {r.ci_high:.2e}]"
        )
        table.add_row(
            r.run_id,
            code_lbl,
            r.decoder_config.name,
            r.basis,
            f"{r.noise_config.p:.4g}",
            ler_lbl,
            f"{r.latency.p99_us:.1f}",
        )
    console.print(table)
    style = "green" if g2.passed else "yellow"
    console.print(f"[{style}]Gate G2:[/{style}] {g2.detail}")


@app.command("train")
def train_cmd(
    code: Annotated[
        str | None,
        typer.Option("--code", "-c", help="Code preset ID or registered custom code ID"),
    ] = None,
    code_config: Annotated[
        Path | None,
        typer.Option("--code-config", exists=True, help="Optional YAML/JSON CodeConfig file"),
    ] = None,
    arch: Annotated[
        Literal["equivariant_mpnn", "standard_mpnn"],
        typer.Option("--arch", help="Neural decoder architecture"),
    ] = "equivariant_mpnn",
    loss: Annotated[
        Literal["bce", "syndrome_bce", "degeneracy_aware"],
        typer.Option("--loss", help="Training objective: bce, syndrome_bce, or degeneracy_aware"),
    ] = "syndrome_bce",
    hidden_dim: Annotated[int, typer.Option("--hidden-dim")] = 32,
    num_iters: Annotated[int, typer.Option("--num-iters")] = 4,
    epochs: Annotated[int, typer.Option("--epochs")] = 8,
    train_shots: Annotated[int, typer.Option("--train-shots")] = 2000,
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("models"),
    qat: Annotated[
        bool, typer.Option("--qat/--no-qat", help="Also fine-tune INT8-QAT model")
    ] = True,
    db: Annotated[
        Path | None, typer.Option("--db", help="Optional SQLite catalog to register manifests")
    ] = None,
) -> None:
    """Train FP32 (and optional INT8-QAT) neural decoder, verify Gate G5, and export static ONNX."""
    from decoderlab.models.train import TrainConfig, train_mpnn
    from decoderlab.noise.dataset import sample_dataset
    from decoderlab.quantization.onnx_export import (
        export_model_to_onnx,
        quantize_onnx_static_int8,
        save_model_manifest,
    )

    if code_config is not None:
        raw_cfg = yaml.safe_load(code_config.read_text(encoding="utf-8"))
        cfg = CodeConfig.model_validate(raw_cfg)
    elif code is not None:
        lookup_store = RunStore(db) if db is not None and db.exists() else None
        cfg = resolve_preset_config(code, store=lookup_store)
    else:
        raise typer.BadParameter("Provide either --code or --code-config")

    inst = build_code(cfg)
    tcfg = TrainConfig(
        arch=arch,
        hidden_dim=hidden_dim,
        num_iters=num_iters,
        epochs=epochs,
        train_shots=train_shots,
        val_shots=max(200, train_shots // 5),
        loss_type=loss,
    )
    model_fp32, m_fp32 = train_mpnn(inst, basis="Z", config=tcfg)
    g5 = run_gate_g5_equivariance(model_fp32, inst, basis="Z")

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = export_model_to_onnx(model_fp32, out_dir / f"{inst.name}_{arch}_fp32.onnx")
    fp32_manifest = ModelManifest(
        model_id=f"{inst.name}_{arch}_fp32",
        arch=arch,
        code_config=cfg,
        precision="fp32",
        hidden_dim=hidden_dim,
        num_iters=num_iters,
        num_orbits=inst.num_z_orbits,
        num_params=m_fp32.num_params,
        file_size_kb=fp32_path.stat().st_size / 1024.0,
        onnx_path=str(fp32_path),
        gate_g5=g5,
    )
    save_model_manifest(fp32_manifest, fp32_path.with_suffix(".manifest.json"))

    # Static INT8-PTQ calibration on held-out shots
    cal_ds = sample_dataset(inst, NoiseConfig(p=0.04), shots=128, seed=999, basis="Z")
    ptq_path = quantize_onnx_static_int8(
        fp32_path,
        out_dir / f"{inst.name}_{arch}_int8_ptq.onnx",
        cal_ds.syndromes,
        cal_ds.channel_llrs,
    )
    ptq_manifest = fp32_manifest.model_copy(
        update={
            "model_id": f"{inst.name}_{arch}_int8_ptq",
            "precision": "int8_ptq",
            "file_size_kb": ptq_path.stat().st_size / 1024.0,
            "onnx_path": str(ptq_path),
        }
    )
    save_model_manifest(ptq_manifest, ptq_path.with_suffix(".manifest.json"))

    manifests = [fp32_manifest, ptq_manifest]

    if qat:
        qat_cfg = TrainConfig(
            arch=arch,
            hidden_dim=hidden_dim,
            num_iters=num_iters,
            epochs=max(2, epochs // 2),
            train_shots=train_shots,
            val_shots=max(200, train_shots // 5),
            lr=1e-3,
            qat=True,
            loss_type=loss,
        )
        model_qat, _ = train_mpnn(inst, basis="Z", config=qat_cfg, init_model=model_fp32)
        qat_fp32_tmp = export_model_to_onnx(
            model_qat, out_dir / f".{inst.name}_{arch}_qat_tmp.onnx"
        )
        qat_path = quantize_onnx_static_int8(
            qat_fp32_tmp,
            out_dir / f"{inst.name}_{arch}_int8_qat.onnx",
            cal_ds.syndromes,
            cal_ds.channel_llrs,
        )
        qat_fp32_tmp.unlink(missing_ok=True)
        qat_manifest = fp32_manifest.model_copy(
            update={
                "model_id": f"{inst.name}_{arch}_int8_qat",
                "precision": "int8_qat",
                "file_size_kb": qat_path.stat().st_size / 1024.0,
                "onnx_path": str(qat_path),
            }
        )
        save_model_manifest(qat_manifest, qat_path.with_suffix(".manifest.json"))
        manifests.append(qat_manifest)

    if db is not None:
        store = RunStore(db)
        for mf in manifests:
            store.save_model_manifest(mf)

    console.print(
        f"[green]Trained {inst.name} ({arch})[/green] | params={m_fp32.num_params} | "
        f"val_acc={m_fp32.val_bit_accuracy:.3f} | Gate G5={'PASS' if g5.passed else 'FAIL'} | "
        f"exported {len(manifests)} ONNX artifact(s) -> {out_dir}"
    )


@app.command("bench-latency")
def bench_latency_cmd(
    models_dir: Annotated[Path, typer.Option("--models-dir", exists=True)],
    db: Annotated[Path, typer.Option("--db")] = Path("catalog.db"),
    suite: Annotated[str, typer.Option("--suite")] = "latency_v1",
    measure_iters: Annotated[int, typer.Option("--iters")] = 80,
) -> None:
    """Profile batch-1 and batch-64 CPU ONNX latencies for all exported model manifests."""
    from decoderlab.quantization.onnx_export import load_model_manifest

    store = RunStore(db)
    manifest_files = sorted(models_dir.glob("*.manifest.json"))
    count = 0
    for mf_path in manifest_files:
        mf = load_model_manifest(mf_path)
        inst = build_code(mf.code_config)
        onnx_file = Path(mf.onnx_path)
        if not onnx_file.exists():
            onnx_file = models_dir / onnx_file.name
        for bsz in (1, 64):
            prof = benchmark_onnx_latency(
                suite_id=suite,
                code_config=mf.code_config,
                onnx_path=onnx_file,
                precision=mf.precision,
                num_checks=int(inst.hz.shape[0]),
                num_data=inst.n,
                decoder_name=mf.arch,
                batch_size=bsz,
                warmup_iters=10,
                measure_iters=measure_iters,
            )
            store.save_latency_profile(prof)
            count += 1
    console.print(f"[green]Recorded {count} latency profile(s)[/green] into {db}")


@app.command("hpc-emit")
def hpc_emit_cmd(
    suite: Annotated[str, typer.Option("--suite")] = "v1_hpc",
    recipe: Annotated[str, typer.Option("--recipe")] = "recipes/bb18_code_capacity.yaml",
    out_dir: Annotated[Path, typer.Option("--out-dir")] = Path("hpc_scripts"),
    env_mode: Annotated[Literal["uv", "conda", "apptainer"], typer.Option("--env")] = "uv",
) -> None:
    """Emit credential-free portable Slurm batch scripts for Bring-Your-Own GPU/HPC execution."""
    files = emit_slurm_scripts(
        SlurmEmitConfig(suite_name=suite, recipe_path=recipe, output_dir=out_dir, env_mode=env_mode)
    )
    console.print(f"[green]Emitted {len(files)} portable Slurm file(s)[/green] -> {out_dir}")


@app.command("hpc-merge")
def hpc_merge_cmd(
    input_dir: Annotated[Path, typer.Option("--input", exists=True)],
    db: Annotated[Path, typer.Option("--db")] = Path("catalog.db"),
) -> None:
    """Merge static SQLite/Parquet/ONNX artifacts from an offline HPC/GPU output directory."""
    store = RunStore(db)
    counts = merge_hpc_bundle(input_dir, store)
    console.print(f"[green]Merged bundle from {input_dir}[/green]: {counts}")


@app.command("diagnose")
def diagnose_cmd(
    db: Annotated[Path, typer.Option("--db", exists=True)] = Path("bundles/v1_seed/catalog.db"),
    suite: Annotated[str, typer.Option("--suite")] = "v1_flagship_seed",
    code: Annotated[str, typer.Option("--code")] = "bb72",
    budget_us: Annotated[float, typer.Option("--budget-us")] = 100.0,
    save: Annotated[bool, typer.Option("--save/--no-save")] = True,
) -> None:
    """Run the citation-verified Deployment-Budget & Precision Diagnosis Agent."""
    from decoderlab.agent.diagnosis import DiagnosisAgent
    from decoderlab.agent.tools import DecoderLabTools

    store = RunStore(db)
    tools = DecoderLabTools(store)
    agent = DiagnosisAgent(tools)
    report = agent.run_diagnosis(suite_id=suite, code_preset=code, qpu_deadline_us=budget_us)
    if save:
        store.save_agent_trace(
            report.trace_id,
            report.suite_id,
            report.created_at.isoformat(),
            report.model_dump(mode="json"),
        )
    console.print(f"[bold cyan]Diagnosis {report.trace_id}[/bold cyan] — {report.summary}")
    for f in report.findings:
        console.print(f"  • [{f.severity}] {f.title}: {f.evidence}")
    console.print(f"[green]Citations:[/green] {report.citation_verification.detail}")


@app.command("export-bundle")
def export_bundle_cmd(
    db: Annotated[Path, typer.Option("--db", exists=True, help="Path to SQLite catalog")] = Path(
        "bundles/v1_seed/catalog.db"
    ),
    suite: Annotated[
        str | None, typer.Option("--suite", help="Optional suite_id filter (omit for all)")
    ] = None,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output .zip path")] = Path(
        "decoderlab_bundle.zip"
    ),
    models_dir: Annotated[
        Path | None, typer.Option("--models-dir", help="Optional models directory to include")
    ] = None,
) -> None:
    """Export a self-contained reproducible ZIP bundle with SHA-256 checksum manifest."""
    store = RunStore(db)
    manifest = export_reproducible_bundle(store, out, suite_id=suite, models_dir=models_dir)
    counts = manifest["counts"]
    console.print(
        f"[green]Exported reproducible bundle[/green] -> [bold]{out}[/bold] "
        f"(runs={counts['runs']}, custom_codes={counts['custom_codes']}, "
        f"onnx={counts['onnx_models']}, files={len(manifest['sha256'])})"
    )


def _resolve_default_db(db: Path | None) -> Path:
    """Resolve --db, local bundles/v1_seed, or packaged seed copied to ~/.decoderlab."""
    if db is not None:
        return db
    local_seed = Path("bundles/v1_seed/catalog.db")
    if local_seed.exists():
        return local_seed
    packaged_seed_dir = Path(__file__).resolve().parent / "seed_bundle"
    if (packaged_seed_dir / "catalog.db").exists():
        user_seed_dir = Path.home() / ".decoderlab" / "v1_seed"
        if not (user_seed_dir / "catalog.db").exists():
            user_seed_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(packaged_seed_dir, user_seed_dir, dirs_exist_ok=True)
        return user_seed_dir / "catalog.db"
    return Path("decoderlab_catalog.db")


@app.command("serve")
def serve_cmd(
    db: Annotated[
        Path | None,
        typer.Option(
            "--db",
            help="Path to SQLite catalog (auto-detects local or packaged v1_seed bundle)",
        ),
    ] = None,
    host: Annotated[str, typer.Option("--host")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port")] = 8000,
    static_dir: Annotated[
        Path | None,
        typer.Option("--static-dir", help="Optional built web UI directory (auto-detected)"),
    ] = None,
) -> None:
    """Launch the stateless CPU FastAPI server and 4-workspace React Web Workbench."""
    import uvicorn

    from decoderlab.api.app import create_app

    resolved_db = _resolve_default_db(db)
    resolved_static = static_dir
    if resolved_static is None:
        packaged_static = Path(__file__).resolve().parent / "web_static"
        local_dist = Path("web/dist")
        if local_dist.exists():
            resolved_static = local_dist
        elif packaged_static.exists():
            resolved_static = packaged_static

    console.print(
        f"[bold cyan]DecoderLab[/bold cyan] serving on [green]http://{host}:{port}[/green] "
        f"(catalog: {resolved_db})"
    )
    api = create_app(db_path=resolved_db, static_dir=resolved_static)
    uvicorn.run(api, host=host, port=port)


@app.command("mcp")
def mcp_cmd(
    db: Annotated[
        Path | None,
        typer.Option("--db", help="Path to SQLite catalog (auto-detects local or packaged seed)"),
    ] = None,
) -> None:
    """Start the native 5-tool DecoderLab MCP server over stdio."""
    from decoderlab.mcp.server import create_mcp_server

    server = create_mcp_server(_resolve_default_db(db))
    server.run(transport="stdio")
