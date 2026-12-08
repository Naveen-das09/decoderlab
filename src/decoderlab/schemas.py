"""Core Pydantic v2 data contracts shared across CLI, SDK, Store, FastAPI, and MCP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

SimulationMode = Literal["code_capacity", "phenomenological", "circuit_level"]
Basis = Literal["X", "Z", "CSS"]
NoiseType = Literal["depolarizing", "z_biased", "erasure", "crosstalk"]
CodeFamilyName = Literal["surface", "hgp", "bb", "css"]


class CodeConfig(BaseModel):
    """Configuration specifying an algebraic CSS code instance."""

    model_config = ConfigDict(frozen=True)

    family: CodeFamilyName
    preset: str | None = None
    distance: int | None = Field(default=None, ge=3)
    params: dict[str, Any] = Field(default_factory=dict)


class NoiseConfig(BaseModel):
    """Parameterized physical noise channel specification."""

    model_config = ConfigDict(frozen=True)

    noise_type: NoiseType = "depolarizing"
    p: float = Field(ge=0.0, le=1.0)
    eta: float = Field(default=1.0, gt=0.0)
    p_erasure: float = Field(default=0.0, ge=0.0, le=1.0)
    p_crosstalk: float = Field(default=0.0, ge=0.0, le=1.0)
    p_meas: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_channel_params(self) -> NoiseConfig:
        # p_erasure == 0.0 is valid for noiseless G1 sanity circuits.
        return self


class DecoderConfig(BaseModel):
    """Decoder backend selection and hyperparameters."""

    model_config = ConfigDict(frozen=True)

    name: str
    params: dict[str, Any] = Field(default_factory=dict)


class GateResult(BaseModel):
    """Outcome of a deterministic scientific validation gate (G0-G5)."""

    gate: str
    passed: bool
    detail: str
    metrics: dict[str, Any] = Field(default_factory=dict)


class LatencySummary(BaseModel):
    """Per-shot decode latency distribution in microseconds."""

    mean_us: float = Field(ge=0.0)
    p50_us: float = Field(ge=0.0)
    p95_us: float = Field(ge=0.0)
    p99_us: float = Field(ge=0.0)
    p999_us: float | None = Field(default=None, ge=0.0)
    batch_size: int = Field(default=1, ge=1)


class ExperimentRecipe(BaseModel):
    """Typed, reproducible QEC experiment specification (loaded from YAML or Python)."""

    suite_id: str
    code: CodeConfig
    simulation_mode: SimulationMode = "code_capacity"
    basis: Basis = "Z"
    rounds: int = Field(default=1, ge=1)
    noise_sweep: list[NoiseConfig] = Field(min_length=1)
    decoders: list[DecoderConfig] = Field(min_length=1)
    shots_per_point: int = Field(default=1000, ge=1)
    target_failures: int | None = Field(default=None, ge=1)
    max_shots: int | None = Field(default=None, ge=1)
    seed: int = 42
    allow_single_basis: bool = False
    max_reservoir_shots: int = Field(default=200, ge=0)


class RunRecord(BaseModel):
    """Immutable scientific record for a single (code, noise, basis, decoder) benchmark point."""

    run_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    suite_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    git_sha: str = "unknown"
    stim_version: str = "unknown"
    hardware_spec: str = "cpu"
    simulation_mode: SimulationMode
    basis: Basis
    rounds: int = Field(ge=1)
    code_config: CodeConfig
    noise_config: NoiseConfig
    decoder_config: DecoderConfig
    circuit_hash: str
    dem_hash: str
    rng_seed: int
    num_shots: int = Field(ge=1)
    num_logical_errors: int = Field(ge=0)
    logical_error_rate: float = Field(ge=0.0, le=1.0)
    ci_low: float = Field(ge=0.0, le=1.0)
    ci_high: float = Field(ge=0.0, le=1.0)
    is_upper_bound: bool = False
    upper_bound: float | None = Field(default=None, ge=0.0, le=1.0)
    latency: LatencySummary
    bp_convergence_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    syndrome_consistency_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    gate_results: list[GateResult] = Field(default_factory=list)
    validated: bool = False


PrecisionMode = Literal["fp32", "fp16", "int8_ptq", "int8_qat"]
RuntimeBackend = Literal[
    "pytorch_cpu_fp32",
    "onnx_cpu_fp32",
    "onnx_cpu_int8_ptq",
    "onnx_cpu_int8_qat",
    "pytorch_cuda_fp16",
    "torch_compile_fp16",
    "onnx_cuda_fp16",
    "triton_fp16_cudagraph",
    "tensorrt_int8",
    "classical_cpu",
]

QPU_CYCLE_DEADLINES_US: dict[str, float] = {
    "superconducting": 1.0,
    "trapped_ion": 100.0,
    "neutral_atom": 1000.0,
}


class ModelManifest(BaseModel):
    """Metadata and provenance manifest for an exported neural decoder checkpoint."""

    model_id: str
    arch: Literal["equivariant_mpnn", "standard_mpnn"]
    code_config: CodeConfig
    basis: Literal["X", "Z"] = "Z"
    source_code_preset: str | None = None
    precision: PrecisionMode
    hidden_dim: int = Field(ge=4)
    num_iters: int = Field(ge=1)
    num_orbits: int = Field(ge=1)
    num_params: int = Field(ge=1)
    file_size_kb: float = Field(ge=0.0)
    onnx_path: str
    gate_g5: GateResult | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class LatencyProfileRecord(BaseModel):
    """Measured batch-size-1 or batched latency profile with QPU backlog ratios."""

    profile_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    suite_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    code_config: CodeConfig
    decoder_name: str
    precision: PrecisionMode | Literal["classical"]
    runtime: RuntimeBackend
    hardware_spec: str
    batch_size: int = Field(ge=1)
    rounds: int = Field(default=1, ge=1)
    warmup_iters: int = Field(default=20, ge=0)
    measure_iters: int = Field(default=200, ge=1)
    latency: LatencySummary
    throughput_shots_per_sec: float = Field(ge=0.0)
    model_size_kb: float = Field(default=0.0, ge=0.0)
    backlog_ratios: dict[str, float] = Field(default_factory=dict)
    phase_breakdown_us: dict[str, float] = Field(default_factory=dict)


class QuantFlipRecord(BaseModel):
    """Paired FP32 vs. INT8 quantization impact and shot-level flip diagnostics."""

    flip_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    suite_id: str
    code_config: CodeConfig
    noise_config: NoiseConfig
    basis: Literal["X", "Z"] = "Z"
    fp32_model_id: str
    quant_model_id: str
    quant_mode: Literal["int8_ptq", "int8_qat"]
    num_shots: int = Field(ge=1)
    fp32_ler: float = Field(ge=0.0, le=1.0)
    quant_ler: float = Field(ge=0.0, le=1.0)
    delta_ler: float
    compression_ratio: float = Field(gt=0.0)
    fp32_pass_quant_fail: int = Field(ge=0)
    fp32_fail_quant_pass: int = Field(ge=0)
    mean_posterior_drift: float = Field(ge=0.0)
    max_posterior_drift: float = Field(ge=0.0)
    sample_flip_shots: list[dict[str, Any]] = Field(default_factory=list)


class CustomCodeRecord(BaseModel):
    """Persisted user-defined algebraic CSS code registered in the local lab catalog."""

    code_id: str = Field(min_length=2, max_length=64)
    label: str
    code_config: CodeConfig
    n: int = Field(ge=1)
    k: int = Field(ge=1)
    d_nominal: int | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
