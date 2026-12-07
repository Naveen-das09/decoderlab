"""Static-shape ONNX export (FP32) and calibrated INT8 QDQ quantization for neural QEC decoders."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from decoderlab.schemas import ModelManifest


class _SyndromeCalibrationReader(CalibrationDataReader):
    """Feeds held-out (syndrome, channel_llrs) calibration batches to ONNX static quantizer."""

    def __init__(
        self,
        syndromes: np.ndarray,
        channel_llrs: np.ndarray,
        batch_size: int = 1,
    ) -> None:
        self._syn = np.asarray(syndromes, dtype=np.float32)
        self._llr = np.asarray(channel_llrs, dtype=np.float32)
        self._batch_size = max(1, batch_size)
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= self._syn.shape[0]:
            return None
        end = min(self._index + self._batch_size, self._syn.shape[0])
        batch = {
            "syndrome": self._syn[self._index : end],
            "channel_llrs": self._llr[self._index : end],
        }
        self._index = end
        return batch

    def rewind(self) -> None:
        self._index = 0


def export_model_to_onnx(
    model: Any,
    output_path: Path | str,
    *,
    opset_version: int = 17,
) -> Path:
    """Export an EquivariantMPNN or StandardMPNN checkpoint to clean ONNX (dynamic batch dim)."""
    import torch

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    prev_qat = getattr(model, "qat_active", False)
    model.qat_active = False
    model.eval()
    model_cpu = model.cpu()

    dummy_syn = torch.zeros((1, int(model_cpu.num_checks)), dtype=torch.float32)
    dummy_llr = torch.full((1, int(model_cpu.num_data)), 2.5, dtype=torch.float32)

    try:
        torch.onnx.export(
            model_cpu,
            (dummy_syn, dummy_llr),
            str(out),
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=["syndrome", "channel_llrs"],
            output_names=["logits"],
            dynamic_axes={
                "syndrome": {0: "batch_size"},
                "channel_llrs": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            dynamo=False,
        )
    finally:
        model.qat_active = prev_qat

    onnx_model = onnx.load(str(out))
    onnx.checker.check_model(onnx_model)
    return out


def quantize_onnx_static_int8(
    fp32_onnx_path: Path | str,
    output_path: Path | str,
    calibration_syndromes: np.ndarray,
    calibration_llrs: np.ndarray,
    *,
    quant_format: QuantFormat = QuantFormat.QOperator,
) -> Path:
    """Apply pre-processing + calibrated static INT8 quantization over MatMul/Gemm layers."""
    src = Path(fp32_onnx_path)
    dst = Path(output_path)
    dst.parent.mkdir(parents=True, exist_ok=True)

    reader = _SyndromeCalibrationReader(calibration_syndromes, calibration_llrs, batch_size=1)
    with tempfile.TemporaryDirectory() as tmpdir:
        prep_path = Path(tmpdir) / "prep.onnx"
        quant_pre_process(str(src), str(prep_path), skip_symbolic_shape=True)
        quantize_static(
            model_input=str(prep_path),
            model_output=str(dst),
            calibration_data_reader=reader,
            quant_format=quant_format,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=False,
        )
    return dst


def save_model_manifest(manifest: ModelManifest, path: Path | str) -> Path:
    """Persist a ModelManifest JSON next to exported ONNX weights."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return out


def load_model_manifest(path: Path | str) -> ModelManifest:
    """Load a ModelManifest JSON."""
    return ModelManifest.model_validate_json(Path(path).read_text(encoding="utf-8"))
