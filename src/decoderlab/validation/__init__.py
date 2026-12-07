"""Scientific validation gates (G0-G3) and exact statistical estimators."""

from decoderlab.validation.gates import (
    run_gate_g0,
    run_gate_g1,
    run_gate_g2,
    run_gate_g3,
    run_gate_g5_equivariance,
)
from decoderlab.validation.stats import (
    combined_css_ler,
    summarize_latencies,
    wilson_ci,
    zero_failure_upper_bound,
)

__all__ = [
    "combined_css_ler",
    "run_gate_g0",
    "run_gate_g1",
    "run_gate_g2",
    "run_gate_g3",
    "run_gate_g5_equivariance",
    "summarize_latencies",
    "wilson_ci",
    "zero_failure_upper_bound",
]
