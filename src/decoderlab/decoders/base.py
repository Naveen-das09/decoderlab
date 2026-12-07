"""Unified Decoder plugin interface, capability descriptors, and standardized DecodeResult."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from decoderlab.codes.base import CodeInstance
from decoderlab.noise.circuits import BuiltCircuit
from decoderlab.schemas import SimulationMode


class UnsupportedDecoderError(RuntimeError):
    """Raised when a decoder is invoked on an unsupported code family or simulation mode."""


@dataclass(frozen=True)
class DecoderCapabilities:
    """Declares what code families, simulation modes, and outputs a decoder supports."""

    supported_families: tuple[str, ...]
    supports_erasure: bool
    outputs_physical_correction: bool
    supports_spacetime: bool


@dataclass
class DecodeResult:
    """Standardized batch decoding output across classical and neural backends."""

    observable_preds: np.ndarray
    corrections: np.ndarray | None
    posteriors: np.ndarray | None
    latencies_us: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)


class Decoder(ABC):
    """Abstract base class for pluggable classical and neural QEC decoders."""

    name: str
    capabilities: DecoderCapabilities

    def supports(self, code: CodeInstance, simulation_mode: SimulationMode) -> bool:
        """Return True iff this decoder honestly supports (code, simulation_mode)."""
        if code.family not in self.capabilities.supported_families:
            return False
        return not (simulation_mode != "code_capacity" and not self.capabilities.supports_spacetime)

    @abstractmethod
    def prepare(self, code: CodeInstance, built_circuit: BuiltCircuit) -> None:
        """Compile or bind decoder data structures for the given code and Stim circuit."""

    @abstractmethod
    def decode_batch(
        self,
        syndromes: np.ndarray,
        channel_llrs: np.ndarray | None = None,
        erasure_masks: np.ndarray | None = None,
    ) -> DecodeResult:
        """Decode a batch of syndrome vectors and return predictions + per-shot latencies (µs)."""
