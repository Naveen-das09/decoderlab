"""Core Pydantic v2 data contracts shared across CLI, SDK, Store, FastAPI, and MCP."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

SimulationMode = Literal["code_capacity", "phenomenological", "circuit_level"]
Basis = Literal["X", "Z", "CSS"]
NoiseType = Literal["depolarizing", "z_biased", "erasure", "crosstalk"]
CodeFamilyName = Literal["surface", "hgp", "bb"]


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
    gate_results: list[GateResult] = Field(default_factory=list)
    validated: bool = False
