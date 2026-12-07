"""Latency and real-time QPU backlog benchmarking utilities."""

from decoderlab.bench.latency import (
    benchmark_classical_latency,
    benchmark_onnx_latency,
    compute_backlog_ratios,
)

__all__ = [
    "benchmark_classical_latency",
    "benchmark_onnx_latency",
    "compute_backlog_ratios",
]
