"""Low-latency GPU kernels (Triton FP16 + CUDA Graph capture) and numerical parity checks."""

from decoderlab.kernels.triton_mpnn import (
    HAS_TRITON,
    FusedEquivariantMPNNRunner,
    fused_orbit_message_reference,
    fused_orbit_message_step,
    run_gate_g5_kernel_parity,
    triton_cuda_available,
)

__all__ = [
    "HAS_TRITON",
    "FusedEquivariantMPNNRunner",
    "fused_orbit_message_reference",
    "fused_orbit_message_step",
    "run_gate_g5_kernel_parity",
    "triton_cuda_available",
]
