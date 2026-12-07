"""PyTorch-free ONNX Runtime CPU/GPU neural decoder with optional fast OSD-0 post-processing."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from ldpc.bposd_decoder import BpOsdDecoder
from scipy.sparse import csc_matrix

from decoderlab.codes.base import CodeInstance
from decoderlab.decoders.base import (
    Decoder,
    DecoderCapabilities,
    DecodeResult,
    UnsupportedDecoderError,
)
from decoderlab.noise.circuits import BuiltCircuit
from decoderlab.schemas import SimulationMode


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x.astype(np.float64), -30.0, 30.0)
    return (1.0 / (1.0 + np.exp(-clipped))).astype(np.float32)


class ONNXNeuralDecoder(Decoder):
    """PyTorch-free ONNX Runtime decoder (`equivariant_mpnn` and `equivariant_mpnn_osd`)."""

    capabilities = DecoderCapabilities(
        supported_families=("surface", "hgp", "bb"),
        supports_erasure=True,
        outputs_physical_correction=True,
        supports_spacetime=False,
    )

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        use_osd: bool = False,
        osd_order: int = 0,
        providers: list[str] | None = None,
        intra_op_threads: int = 1,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.use_osd = use_osd
        self.osd_order = osd_order
        self.name = "equivariant_mpnn_osd" if use_osd else "equivariant_mpnn"
        self.providers = providers or ["CPUExecutionProvider"]
        self.intra_op_threads = intra_op_threads

        self._session: ort.InferenceSession | None = None
        self._code: CodeInstance | None = None
        self._built: BuiltCircuit | None = None
        self._l_mat: np.ndarray | None = None
        self._osd_decoder: Any = None

    def supports(self, code: CodeInstance, simulation_mode: SimulationMode) -> bool:
        if not super().supports(code, simulation_mode):
            return False
        return self.onnx_path.exists()

    def prepare(self, code: CodeInstance, built_circuit: BuiltCircuit) -> None:
        if built_circuit.simulation_mode != "code_capacity":
            raise UnsupportedDecoderError(
                f"{self.name} in v1 supports 'code_capacity' CSS graphs, not "
                f"'{built_circuit.simulation_mode}'."
            )
        if not self.onnx_path.exists():
            raise UnsupportedDecoderError(
                f"Static ONNX checkpoint not found at '{self.onnx_path}' for code '{code.name}'."
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.intra_op_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.onnx_path), sess_options=opts, providers=self.providers
        )

        # Verify static ONNX tensor shapes match this exact code topology
        h_mat = code.hz if built_circuit.basis == "Z" else code.hx
        in_syn_shape = self._session.get_inputs()[0].shape
        in_llr_shape = self._session.get_inputs()[1].shape
        if in_syn_shape[1] != int(h_mat.shape[0]) or in_llr_shape[1] != code.n:
            raise UnsupportedDecoderError(
                f"Static ONNX model expects (M={in_syn_shape[1]}, N={in_llr_shape[1]}), "
                f"incompatible with '{code.name}' (M={h_mat.shape[0]}, N={code.n})."
            )

        self._code = code
        self._built = built_circuit
        self._l_mat = code.lz if built_circuit.basis == "Z" else code.lx
        if self.use_osd:
            self._osd_decoder = BpOsdDecoder(
                csc_matrix(h_mat),
                error_rate=0.02,
                max_iter=5,
                bp_method="ms",
                osd_method="osd_0" if self.osd_order == 0 else "osd_cs",
                osd_order=self.osd_order,
            )

    def decode_batch(
        self,
        syndromes: np.ndarray,
        channel_llrs: np.ndarray | None = None,
        erasure_masks: np.ndarray | None = None,
    ) -> DecodeResult:
        if self._session is None or self._code is None or self._l_mat is None:
            raise RuntimeError("ONNXNeuralDecoder.prepare() must be called before decode_batch()")

        syn = np.asarray(syndromes, dtype=np.float32)
        shots = int(syn.shape[0])
        if channel_llrs is None:
            llrs = np.full((shots, self._code.n), 3.0, dtype=np.float32)
        else:
            llrs = np.asarray(channel_llrs, dtype=np.float32)
        if erasure_masks is not None:
            llrs = np.where(np.asarray(erasure_masks, dtype=bool), 0.0, llrs).astype(np.float32)

        posteriors = np.zeros((shots, self._code.n), dtype=np.float32)
        corrections = np.zeros((shots, self._code.n), dtype=np.uint8)
        latencies_us = np.zeros(shots, dtype=np.float64)
        syn_u8 = np.asarray(syndromes, dtype=np.uint8)

        # Measure per-shot batch-size-1 streaming latency accurately
        for i in range(shots):
            t0 = time.perf_counter_ns()
            logits = self._session.run(
                None,
                {"syndrome": syn[i : i + 1], "channel_llrs": llrs[i : i + 1]},
            )[0][0]
            prob = _sigmoid(logits)
            posteriors[i] = prob
            if self.use_osd and self._osd_decoder is not None:
                self._osd_decoder.update_channel_probs(np.clip(prob.astype(np.float64), 1e-6, 0.5))
                corrections[i] = np.asarray(self._osd_decoder.decode(syn_u8[i]), dtype=np.uint8)
            else:
                corrections[i] = (prob > 0.5).astype(np.uint8)
            latencies_us[i] = (time.perf_counter_ns() - t0) / 1000.0

        obs_preds = ((corrections.astype(np.int64) @ self._l_mat.astype(np.int64).T) % 2).astype(
            np.uint8
        )
        return DecodeResult(
            observable_preds=obs_preds,
            corrections=corrections,
            posteriors=posteriors,
            latencies_us=latencies_us,
            diagnostics={
                "onnx_path": str(self.onnx_path),
                "use_osd": self.use_osd,
                "providers": self.providers,
            },
        )
