"""DecoderLab: Algebraic Quantum Codes, Equivariant Neural Decoders & Low-Latency Inference.

Public Python SDK surface for constructing quantum codes, plugging in custom decoders,
running Gate G0-G5 validated benchmarks, and exporting reproducible experiment bundles.
"""

__version__ = "0.1.0"

from decoderlab.codes.base import CodeAlgebraError, CodeFamily, CodeInstance
from decoderlab.codes.registry import (
    build_code,
    list_code_presets,
    list_registered_code_families,
    register_code_family,
    resolve_preset_config,
)
from decoderlab.decoders.base import (
    Decoder,
    DecoderCapabilities,
    DecodeResult,
    UnsupportedDecoderError,
)
from decoderlab.decoders.registry import (
    build_decoder,
    list_registered_decoders,
    register_decoder,
)
from decoderlab.noise.dataset import SampledDataset, sample_dataset
from decoderlab.runner.sweep import run_experiment_recipe
from decoderlab.schemas import (
    CodeConfig,
    CustomCodeRecord,
    DecoderConfig,
    ExperimentRecipe,
    GateResult,
    LatencyProfileRecord,
    ModelManifest,
    NoiseConfig,
    QuantFlipRecord,
    RunRecord,
)
from decoderlab.store.bundle import export_reproducible_bundle
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g0, run_gate_g1, run_gate_g2, run_gate_g3

__all__ = [
    "__version__",
    "CodeAlgebraError",
    "CodeConfig",
    "CodeFamily",
    "CodeInstance",
    "CustomCodeRecord",
    "DecodeResult",
    "Decoder",
    "DecoderCapabilities",
    "DecoderConfig",
    "ExperimentRecipe",
    "GateResult",
    "LatencyProfileRecord",
    "ModelManifest",
    "NoiseConfig",
    "QuantFlipRecord",
    "RunRecord",
    "RunStore",
    "SampledDataset",
    "UnsupportedDecoderError",
    "build_code",
    "build_decoder",
    "export_reproducible_bundle",
    "list_code_presets",
    "list_registered_code_families",
    "list_registered_decoders",
    "register_code_family",
    "register_decoder",
    "resolve_preset_config",
    "run_experiment_recipe",
    "run_gate_g0",
    "run_gate_g1",
    "run_gate_g2",
    "run_gate_g3",
    "sample_dataset",
]
