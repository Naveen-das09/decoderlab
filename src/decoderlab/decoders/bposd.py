"""Belief Propagation + OSD and BP + LSD decoder adapters via `ldpc`."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import stim
from ldpc.bplsd_decoder import BpLsdDecoder
from ldpc.bposd_decoder import BpOsdDecoder
from scipy.sparse import csc_matrix

from decoderlab.codes.base import CodeInstance
from decoderlab.decoders.base import Decoder, DecoderCapabilities, DecodeResult
from decoderlab.noise.circuits import BuiltCircuit


def _extract_dem_matrices(
    dem: stim.DetectorErrorModel,
) -> tuple[csc_matrix, np.ndarray, np.ndarray]:
    """Extract (H_dem, L_dem, error_probs) from a Stim DetectorErrorModel."""
    flat = dem.flattened()
    num_det = int(flat.num_detectors)
    num_obs = int(flat.num_observables)
    rows: list[int] = []
    cols: list[int] = []
    obs_rows: list[list[int]] = []
    probs: list[float] = []

    col_idx = 0
    for inst in flat:
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        det_ids: list[int] = []
        obs_ids: list[int] = []
        for target in inst.targets_copy():
            if target.is_relative_detector_id():
                det_ids.append(int(target.val))
            elif target.is_logical_observable_id():
                obs_ids.append(int(target.val))
        if not det_ids and not obs_ids:
            continue
        for d_id in det_ids:
            rows.append(d_id)
            cols.append(col_idx)
        obs_rows.append(obs_ids)
        probs.append(min(max(p, 1e-9), 0.5))
        col_idx += 1

    num_errs = col_idx
    if num_errs == 0:
        empty_h = csc_matrix((num_det, 1), dtype=np.uint8)
        return empty_h, np.zeros((num_obs, 1), dtype=np.uint8), np.array([1e-6], dtype=np.float64)

    data = np.ones(len(rows), dtype=np.uint8)
    h_dem = csc_matrix((data, (rows, cols)), shape=(num_det, num_errs), dtype=np.uint8)
    l_dem = np.zeros((num_obs, num_errs), dtype=np.uint8)
    for c_i, o_list in enumerate(obs_rows):
        for o_id in o_list:
            l_dem[o_id, c_i] ^= 1
    return h_dem, l_dem, np.asarray(probs, dtype=np.float64)


def _llrs_to_probs(llrs: np.ndarray) -> np.ndarray:
    clipped = np.clip(llrs.astype(np.float64), -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(clipped))
    return np.clip(probs, 1e-9, 0.5)


class _BaseLDPCBPDecoder(Decoder):
    """Shared base for BP+OSD and BP+LSD decoders exposing per-shot BP convergence diagnostics."""

    capabilities = DecoderCapabilities(
        supported_families=("surface", "hgp", "bb", "css"),
        supports_erasure=True,
        outputs_physical_correction=True,
        supports_spacetime=True,
    )

    def __init__(
        self,
        *,
        max_iter: int = 30,
        bp_method: str = "ms",
        error_rate: float = 0.02,
    ) -> None:
        self.max_iter = max_iter
        self.bp_method = bp_method
        self.default_error_rate = error_rate
        self._code: CodeInstance | None = None
        self._built: BuiltCircuit | None = None
        self._h_mat: csc_matrix | None = None
        self._l_mat: np.ndarray | None = None
        self._base_probs: np.ndarray | None = None
        self._decoder: Any = None

    def _instantiate(self, h_mat: csc_matrix, channel_probs: np.ndarray) -> Any:
        raise NotImplementedError

    def prepare(self, code: CodeInstance, built_circuit: BuiltCircuit) -> None:
        self._code = code
        self._built = built_circuit
        if built_circuit.simulation_mode == "code_capacity":
            h_dense = code.hz if built_circuit.basis == "Z" else code.hx
            self._h_mat = csc_matrix(h_dense)
            self._l_mat = code.lz if built_circuit.basis == "Z" else code.lx
            self._base_probs = np.full(code.n, self.default_error_rate, dtype=np.float64)
        else:
            dem = built_circuit.circuit.detector_error_model(
                decompose_errors=False, ignore_decomposition_failures=True
            )
            self._h_mat, self._l_mat, self._base_probs = _extract_dem_matrices(dem)
        self._decoder = self._instantiate(self._h_mat, self._base_probs)

    def decode_batch(
        self,
        syndromes: np.ndarray,
        channel_llrs: np.ndarray | None = None,
        erasure_masks: np.ndarray | None = None,
    ) -> DecodeResult:
        if (
            self._decoder is None
            or self._h_mat is None
            or self._l_mat is None
            or self._built is None
        ):
            raise RuntimeError(f"{self.__class__.__name__}.prepare() must be called first")

        syn = np.asarray(syndromes, dtype=np.uint8)
        shots = int(syn.shape[0])
        num_vars = int(self._h_mat.shape[1])
        corrections = np.zeros((shots, num_vars), dtype=np.uint8)
        latencies_us = np.zeros(shots, dtype=np.float64)
        bp_converged: list[bool] = []
        bp_iterations: list[int] = []

        use_per_shot_llrs = (
            self._built.simulation_mode == "code_capacity"
            and channel_llrs is not None
            and channel_llrs.shape == (shots, num_vars)
        )

        for i in range(shots):
            t0 = time.perf_counter_ns()
            if use_per_shot_llrs and channel_llrs is not None:
                shot_probs = _llrs_to_probs(channel_llrs[i])
                self._decoder.update_channel_probs(shot_probs)
            corr = self._decoder.decode(syn[i])
            latencies_us[i] = (time.perf_counter_ns() - t0) / 1000.0
            corrections[i] = np.asarray(corr, dtype=np.uint8)
            bp_converged.append(bool(self._decoder.converge))
            bp_iterations.append(int(self._decoder.iter))

        obs_preds = ((corrections.astype(np.int64) @ self._l_mat.astype(np.int64).T) % 2).astype(
            np.uint8
        )
        phys_corr = corrections if self._built.simulation_mode == "code_capacity" else None
        return DecodeResult(
            observable_preds=obs_preds,
            corrections=phys_corr,
            posteriors=None,
            latencies_us=latencies_us,
            diagnostics={
                "bp_converged": bp_converged,
                "bp_iterations": bp_iterations,
                "bp_convergence_rate": float(np.mean(bp_converged)) if shots > 0 else 1.0,
            },
        )


class BPOSDDecoder(_BaseLDPCBPDecoder):
    """Belief Propagation + Ordered Statistics Decoding (BP+OSD) via `ldpc`."""

    name = "bposd"

    def __init__(
        self,
        *,
        max_iter: int = 30,
        bp_method: str = "ms",
        osd_method: str = "osd_0",
        osd_order: int = 0,
        error_rate: float = 0.02,
    ) -> None:
        super().__init__(max_iter=max_iter, bp_method=bp_method, error_rate=error_rate)
        self.osd_method = osd_method
        self.osd_order = osd_order

    def _instantiate(self, h_mat: csc_matrix, channel_probs: np.ndarray) -> Any:
        return BpOsdDecoder(
            h_mat,
            channel_probs=channel_probs,
            max_iter=self.max_iter,
            bp_method=self.bp_method,
            ms_scaling_factor=0.625,
            osd_method=self.osd_method,
            osd_order=self.osd_order,
        )


class BPLSDDecoder(_BaseLDPCBPDecoder):
    """Belief Propagation + Localized Statistics Decoding (BP+LSD) via `ldpc`."""

    name = "bplsd"

    def __init__(
        self,
        *,
        max_iter: int = 30,
        bp_method: str = "ms",
        lsd_method: str = "lsd_0",
        lsd_order: int = 0,
        error_rate: float = 0.02,
    ) -> None:
        super().__init__(max_iter=max_iter, bp_method=bp_method, error_rate=error_rate)
        self.lsd_method = lsd_method
        self.lsd_order = lsd_order

    def _instantiate(self, h_mat: csc_matrix, channel_probs: np.ndarray) -> Any:
        return BpLsdDecoder(
            h_mat,
            channel_probs=channel_probs,
            max_iter=self.max_iter,
            bp_method=self.bp_method,
            ms_scaling_factor=0.625,
            lsd_method=self.lsd_method,
            lsd_order=self.lsd_order,
        )
