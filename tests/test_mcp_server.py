"""Tests for the native 5-tool DecoderLab MCP server."""

from __future__ import annotations

import asyncio
from pathlib import Path

from decoderlab.mcp.server import create_mcp_server


def test_mcp_server_registers_exact_five_tools(tmp_path: Path) -> None:
    server = create_mcp_server(tmp_path / "mcp_test.db")
    tools = asyncio.run(server.list_tools())
    names = {t.name for t in tools}
    assert names == {
        "list_runs",
        "compare_precision_and_latency",
        "slice_failures_and_quant_flips",
        "inspect_shot",
        "run_counterfactual_eval",
    }
