"""PyTorch-free ONNX Runtime CPU neural decoder (pure hard-decision and hybrid +OSD modes)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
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


class ONNXNeuralDecoder(Decoder):
    """Executes static-shape FP32 or INT8-QDQ ONNX neural decoders on CPU via onnxruntime."""

    capabilities = DecoderCapabilities(
        supported_families=("surface", "hgp", "bb", "css"),
        supports_erasure=True,
        outputs_physical_correction=True,
        supports_spacetime=False,
    )

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        use_osd: bool = False,
        enforce_syndrome: bool = False,
        osd_order: int = 0,
        precision: str = "fp32",
        num_threads: int = 1,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.use_osd = use_osd
        self.enforce_syndrome = enforce_syndrome or use_osd
        self.osd_order = osd_order
        self.precision = precision
        self.num_threads = num_threads
        self.name = "equivariant_mpnn_osd" if use_osd else "equivariant_mpnn"

        self._session: Any = None
        self._code: CodeInstance | None = None
        self._built: BuiltCircuit | None = None
        self._h_mat: np.ndarray | None = None
        self._l_mat: np.ndarray | None = None
        self._osd_decoder: Any = None

    def prepare(self, code: CodeInstance, built_circuit: BuiltCircuit) -> None:
        if not self.supports(code, built_circuit.simulation_mode):
            raise UnsupportedDecoderError(
                f"{self.name} supports code_capacity CSS graphs in v1, "
                f"not simulation_mode='{built_circuit.simulation_mode}'."
            )
        if not self.onnx_path.exists():
            raise UnsupportedDecoderError(f"ONNX checkpoint not found: {self.onnx_path}")

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        h_mat = code.hz if built_circuit.basis == "Z" else code.hx
        l_mat = code.lz if built_circuit.basis == "Z" else code.lx
        exp_m = int(h_mat.shape[0])
        exp_n = code.n
        syn_shape = self._session.get_inputs()[0].shape
        llr_shape = self._session.get_inputs()[1].shape
        if syn_shape[1] != exp_m or llr_shape[1] != exp_n:
            raise UnsupportedDecoderError(
                f"Static ONNX checkpoint expects (M={syn_shape[1]}, N={llr_shape[1]}), "
                f"but code '{code.name}' has (M={exp_m}, N={exp_n})."
            )

        self._code = code
        self._built = built_circuit
        self._h_mat = h_mat
        self._l_mat = l_mat
        if self.use_osd or self.enforce_syndrome:
            self._osd_decoder = BpOsdDecoder(
                csc_matrix(h_mat),
                channel_probs=np.full(exp_n, 0.02, dtype=np.float64),
                max_iter=0,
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
        if (
            self._session is None
            or self._code is None
            or self._h_mat is None
            or self._l_mat is None
        ):
            raise RuntimeError("ONNXNeuralDecoder.prepare() must be called before decode_batch()")

        syn = np.asarray(syndromes, dtype=np.float32)
        shots = int(syn.shape[0])
        n = self._code.n
        if channel_llrs is None:
            llrs = np.full((shots, n), 3.0, dtype=np.float32)
        else:
            llrs = np.asarray(channel_llrs, dtype=np.float32)

        posteriors = np.zeros((shots, n), dtype=np.float32)
        corrections = np.zeros((shots, n), dtype=np.uint8)
        latencies_us = np.zeros(shots, dtype=np.float64)
        osd_fallbacks = 0
        syn_u8 = np.asarray(syndromes, dtype=np.uint8)
        h_int = self._h_mat.astype(np.int64)

        for i in range(shots):
            s_i = syn[i : i + 1]
            l_i = llrs[i : i + 1]
            t0 = time.perf_counter_ns()
            logits = self._session.run(["logits"], {"syndrome": s_i, "channel_llrs": l_i})[0][0]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
            if self.use_osd and self._osd_decoder is not None:
                osd_probs = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
                self._osd_decoder.update_channel_probs(osd_probs)
                corr = np.asarray(self._osd_decoder.decode(syn_u8[i]), dtype=np.uint8)
                osd_fallbacks += 1
            else:
                corr = (probs >= 0.5).astype(np.uint8)
                if self.enforce_syndrome and self._osd_decoder is not None:
                    pred_syn = (h_int @ corr.astype(np.int64)) % 2
                    if not np.array_equal(pred_syn, syn_u8[i]):
                        osd_probs = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
                        self._osd_decoder.update_channel_probs(osd_probs)
                        corr = np.asarray(self._osd_decoder.decode(syn_u8[i]), dtype=np.uint8)
                        osd_fallbacks += 1
            latencies_us[i] = (time.perf_counter_ns() - t0) / 1000.0
            posteriors[i] = probs.astype(np.float32)
            corrections[i] = corr

        check_syns = (corrections.astype(np.int64) @ h_int.T) % 2
        syndrome_consistent = float(np.mean(np.all(check_syns == syn_u8, axis=1)))
        obs_preds = ((corrections.astype(np.int64) @ self._l_mat.astype(np.int64).T) % 2).astype(
            np.uint8
        )
        return DecodeResult(
            observable_preds=obs_preds,
            corrections=corrections,
            posteriors=posteriors,
            latencies_us=latencies_us,
            diagnostics={
                "precision": self.precision,
                "use_osd": self.use_osd,
                "enforce_syndrome": self.enforce_syndrome,
                "syndrome_consistency_rate": syndrome_consistent,
                "osd_fallback_rate": float(osd_fallbacks / max(1, shots)),
                "onnx_path": str(self.onnx_path),
            },
        )
