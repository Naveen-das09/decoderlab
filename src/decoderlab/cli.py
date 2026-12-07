"""DecoderLab unified CLI (`decoderlab code inspect`, `run`, `compare`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer
import yaml
from rich.console import Console
from rich.table import Table

from decoderlab.codes.registry import build_code, list_code_presets, resolve_preset_config
from decoderlab.runner.sweep import run_experiment_recipe
from decoderlab.schemas import ExperimentRecipe, RunRecord
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g0, run_gate_g2

app = typer.Typer(
    name="decoderlab",
    help="Algebraic Quantum Codes, Equivariant Neural Decoders & Low-Latency Inference.",
    no_args_is_help=True,
)
code_app = typer.Typer(help="Inspect and validate algebraic quantum CSS codes.")
app.add_typer(code_app, name="code")

console = Console()


@code_app.command("list")
def code_list() -> None:
    """List all built-in verified algebraic code presets."""
    table = Table(title="DecoderLab Algebraic Code Presets")
    table.add_column("ID", style="cyan")
    table.add_column("Family")
    table.add_column("Description")
    for item in list_code_presets():
        table.add_row(str(item["id"]), str(item["family"]), str(item["label"]))
    console.print(table)


@code_app.command("inspect")
def code_inspect(
    code: Annotated[
        str, typer.Option("--code", "-c", help="Code preset ID (e.g. surface_d3, bb18, bb72)")
    ],
) -> None:
    """Construct an algebraic code, verify Gate G0 CSS algebra, and print symmetry orbit summary."""
    cfg = resolve_preset_config(code)
    inst = build_code(cfg)
    g0 = run_gate_g0(inst)
    summary = inst.to_summary_dict()

    table = Table(title=f"Code Inspection: {inst.name} [[{inst.n}, {inst.k}, {inst.d_nominal}]]")
    table.add_column("Property", style="cyan")
    table.add_column("Value")
    table.add_row("Family", str(summary["family"]))
    table.add_row("Parameters [[n, k, d]]", f"[[{inst.n}, {inst.k}, {inst.d_nominal}]]")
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
        code_lbl = r.code_config.preset or f"{r.code_config.family}_d{r.code_config.distance}"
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
        code_lbl = r.code_config.preset or f"{r.code_config.family}_d{r.code_config.distance}"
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
