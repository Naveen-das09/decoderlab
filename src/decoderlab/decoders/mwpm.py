"""Minimum-Weight Perfect Matching (MWPM) decoder adapter via PyMatching."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pymatching
from scipy.sparse import csc_matrix

from decoderlab.codes.base import CodeInstance
from decoderlab.decoders.base import (
    Decoder,
    DecoderCapabilities,
    DecodeResult,
    UnsupportedDecoderError,
)
from decoderlab.noise.circuits import BuiltCircuit


class MWPMDecoder(Decoder):
    """PyMatching MWPM adapter supporting static DEM matching and optional erasure reweighting."""

    name = "mwpm"
    capabilities = DecoderCapabilities(
        supported_families=("surface",),
        supports_erasure=True,
        outputs_physical_correction=True,
        supports_spacetime=True,
    )

    def __init__(self, erasure_aware: bool = False) -> None:
        self.erasure_aware = erasure_aware
        self._code: CodeInstance | None = None
        self._built: BuiltCircuit | None = None
        self._matcher: pymatching.Matching | None = None
        self._h_mat: np.ndarray | None = None
        self._l_mat: np.ndarray | None = None

    def prepare(self, code: CodeInstance, built_circuit: BuiltCircuit) -> None:
        if not self.supports(code, built_circuit.simulation_mode):
            raise UnsupportedDecoderError(
                f"MWPM does not support code family '{code.family}' "
                f"(non-decomposable qLDPC hyperedges). Use 'bposd', 'bplsd', or neural decoders."
            )
        self._code = code
        self._built = built_circuit
        if built_circuit.simulation_mode == "code_capacity":
            self._h_mat = code.hz if built_circuit.basis == "Z" else code.hx
            self._l_mat = code.lz if built_circuit.basis == "Z" else code.lx
            self._matcher = pymatching.Matching.from_check_matrix(csc_matrix(self._h_mat))
        else:
            self._h_mat = None
            self._l_mat = None
            dem = built_circuit.circuit.detector_error_model(decompose_errors=True)
            self._matcher = pymatching.Matching.from_detector_error_model(dem)

    def decode_batch(
        self,
        syndromes: np.ndarray,
        channel_llrs: np.ndarray | None = None,
        erasure_masks: np.ndarray | None = None,
    ) -> DecodeResult:
        if self._matcher is None or self._built is None or self._code is None:
            raise RuntimeError("MWPMDecoder.prepare() must be called before decode_batch()")

        syn = np.asarray(syndromes, dtype=np.uint8)
        shots = int(syn.shape[0])
        latencies_us = np.zeros(shots, dtype=np.float64)

        if self._built.simulation_mode == "code_capacity":
            assert self._h_mat is not None and self._l_mat is not None
            corrections = np.zeros((shots, self._code.n), dtype=np.uint8)
            h_csc = csc_matrix(self._h_mat)
            for i in range(shots):
                t0 = time.perf_counter_ns()
                if self.erasure_aware and erasure_masks is not None and np.any(erasure_masks[i]):
                    if channel_llrs is not None:
                        weights = np.clip(channel_llrs[i].astype(np.float64), 0.0, 50.0)
                    else:
                        weights = np.where(erasure_masks[i].astype(bool), 0.0, 1.0)
                    shot_matcher = pymatching.Matching.from_check_matrix(h_csc, weights=weights)
                    corrections[i] = shot_matcher.decode(syn[i]).astype(np.uint8)
                else:
                    corrections[i] = self._matcher.decode(syn[i]).astype(np.uint8)
                latencies_us[i] = (time.perf_counter_ns() - t0) / 1000.0
            obs_preds = (
                (corrections.astype(np.int64) @ self._l_mat.astype(np.int64).T) % 2
            ).astype(np.uint8)
            return DecodeResult(
                observable_preds=obs_preds,
                corrections=corrections,
                posteriors=None,
                latencies_us=latencies_us,
                diagnostics={"erasure_aware": self.erasure_aware},
            )

        # Spacetime DEM decoding (per-shot timing for faithful batch-size-1 latency profile)
        num_obs = int(self._built.circuit.num_observables)
        obs_preds = np.zeros((shots, num_obs), dtype=np.uint8)
        for i in range(shots):
            t0 = time.perf_counter_ns()
            pred = self._matcher.decode(syn[i])
            latencies_us[i] = (time.perf_counter_ns() - t0) / 1000.0
            obs_preds[i] = np.asarray(pred, dtype=np.uint8).reshape(num_obs)

        diag: dict[str, Any] = {"erasure_aware": self.erasure_aware}
        return DecodeResult(
            observable_preds=obs_preds,
            corrections=None,
            posteriors=None,
            latencies_us=latencies_us,
            diagnostics=diag,
        )
