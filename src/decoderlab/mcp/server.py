"""Native Model Context Protocol (MCP) server exposing DecoderLab's 5 deterministic tools."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from mcp.server import MCPServer

from decoderlab.agent.tools import DecoderLabTools
from decoderlab.store.catalog import RunStore


def create_mcp_server(db_path: Path | str, models_dir: Path | str | None = None) -> MCPServer:
    """Create an MCPServer bound to a RunStore with 5 strictly typed deterministic tools."""
    store = RunStore(db_path)
    tools = DecoderLabTools(store, models_dir=Path(models_dir) if models_dir else None)
    mcp = MCPServer("decoderlab")

    @mcp.tool()
    def list_runs(
        suite_id: str | None = None,
        code_family: str | None = None,
        decoder_name: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """List validated QEC benchmark runs and summary metrics from the DecoderLab store."""
        return tools.list_runs(
            suite_id=suite_id,
            code_family=code_family,
            decoder_name=decoder_name,
            limit=limit,
        )

    @mcp.tool()
    def compare_precision_and_latency(
        suite_id: str | None = None,
        run_ids: list[str] | None = None,
        code_preset: str | None = None,
        qpu_deadline_us: float = 100.0,
    ) -> dict[str, Any]:
        """Compare accuracy, INT8 compression, and batch-1 p99 latency against a QPU deadline."""
        return tools.compare_precision_and_latency(
            suite_id=suite_id,
            run_ids=run_ids,
            code_preset=code_preset,
            qpu_deadline_us=qpu_deadline_us,
        )

    @mcp.tool()
    def slice_failures_and_quant_flips(
        run_id: str | None = None,
        suite_id: str | None = None,
        group_by: Literal["error_weight", "bp_convergence", "quant_flips"] = "error_weight",
    ) -> dict[str, Any]:
        """Slice logical failures by error weight, BP convergence, or FP32-vs-INT8 flips."""
        return tools.slice_failures_and_quant_flips(
            run_id=run_id, suite_id=suite_id, group_by=group_by
        )

    @mcp.tool()
    def inspect_shot(run_id: str, shot_id: int) -> dict[str, Any]:
        """Inspect a specific code-capacity or spacetime shot from a run's curated reservoir."""
        return tools.inspect_shot(run_id=run_id, shot_id=shot_id)

    @mcp.tool()
    def run_counterfactual_eval(
        code_preset: str,
        noise_type: Literal["depolarizing", "z_biased", "erasure", "crosstalk"] = "depolarizing",
        p: float = 0.04,
        eta: float = 1.0,
        p_erasure: float = 0.0,
        decoder_name: str = "bposd",
        max_shots: int = 300,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run a bounded deterministic Stim counterfactual sweep (hard cap <= 2000 shots)."""
        return tools.run_counterfactual_eval(
            code_preset=code_preset,
            noise_type=noise_type,
            p=p,
            eta=eta,
            p_erasure=p_erasure,
            decoder_name=decoder_name,
            max_shots=max_shots,
            seed=seed,
        )

    return mcp


def main() -> None:
    """Entry point for `decoderlab-mcp` (stdio transport)."""
    db = os.environ.get("DECODERLAB_DB", "bundles/v1_seed/catalog.db")
    models = os.environ.get("DECODERLAB_MODELS_DIR")
    server = create_mcp_server(db, models_dir=models)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
