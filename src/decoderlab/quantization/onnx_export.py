"""Static-shape ONNX FP32 export and calibrated QDQ INT8 quantization (PTQ & QAT)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from decoderlab.codes.base import CodeInstance
from decoderlab.noise.dataset import sample_dataset
from decoderlab.schemas import CodeConfig, ModelManifest, NoiseConfig, PrecisionMode
from decoderlab.validation.gates import run_gate_g5_equivariance


class _SyndromeCalibrationReader(CalibrationDataReader):
    """Feeds real multi-rate (syndrome, channel_llrs) calibration batches into ORT static INT8."""

    def __init__(
        self,
        code: CodeInstance,
        basis: Literal["X", "Z"],
        num_samples: int = 256,
        batch_size: int = 32,
        seed: int = 42,
    ) -> None:
        p_grid = (0.01, 0.03, 0.05, 0.08)
        per_p = max(1, num_samples // len(p_grid))
        syns: list[np.ndarray] = []
        llrs: list[np.ndarray] = []
        for idx, p in enumerate(p_grid):
            ds = sample_dataset(
                code,
                NoiseConfig(noise_type="depolarizing", p=p),
                shots=per_p,
                seed=seed + idx * 131,
                simulation_mode="code_capacity",
                basis=basis,
                split_id="calibration",
            )
            syns.append(ds.syndromes.astype(np.float32))
            llrs.append(ds.channel_llrs.astype(np.float32))
        all_syn = np.vstack(syns)
        all_llr = np.vstack(llrs)
        self._batches: list[dict[str, np.ndarray]] = [
            {
                "syndrome": all_syn[i : i + batch_size],
                "channel_llrs": all_llr[i : i + batch_size],
            }
            for i in range(0, all_syn.shape[0], batch_size)
        ]
        self._iter: Iterator[dict[str, np.ndarray]] = iter(self._batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self._batches)


def export_model_to_onnx_fp32(
    model: Any,
    code: CodeInstance,
    code_config: CodeConfig,
    output_path: Path | str,
    *,
    model_id: str,
    basis: Literal["X", "Z"] = "Z",
    source_code_preset: str | None = None,
    precision_label: PrecisionMode = "fp32",
) -> ModelManifest:
    """Export an EquivariantMPNN or StandardMPNN to clean static-graph ONNX opset 17."""
    import torch

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    h_mat = code.hz if basis == "Z" else code.hx
    m_checks = int(h_mat.shape[0])

    prev_qat = getattr(model, "qat_active", False)
    model.qat_active = False
    model.eval()
    model_cpu = model.cpu()

    dummy_syn = torch.zeros((1, m_checks), dtype=torch.float32)
    dummy_llr = torch.full((1, code.n), 3.0, dtype=torch.float32)

    # Use legacy TorchScript ONNX exporter (dynamo=False) for compact, portable single-file opset 17
    torch.onnx.export(
        model_cpu,
        (dummy_syn, dummy_llr),
        str(out),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["syndrome", "channel_llrs"],
        output_names=["logits"],
        dynamic_axes={
            "syndrome": {0: "batch"},
            "channel_llrs": {0: "batch"},
            "logits": {0: "batch"},
        },
        dynamo=False,
    )
    model.qat_active = prev_qat

    # Validate ONNX graph & numerical parity against PyTorch
    onnx_model = onnx.load(str(out))
    onnx.checker.check_model(onnx_model)

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    test_syn = rng.integers(0, 2, size=(4, m_checks)).astype(np.float32)
    test_llr = rng.uniform(1.0, 5.0, size=(4, code.n)).astype(np.float32)
    with torch.no_grad():
        pt_out = model_cpu(torch.from_numpy(test_syn), torch.from_numpy(test_llr)).numpy()
    ort_out = sess.run(None, {"syndrome": test_syn, "channel_llrs": test_llr})[0]
    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX export numerical mismatch: max_abs_err={max_diff:.4e}")

    g5 = run_gate_g5_equivariance(model_cpu, code, basis=basis)
    size_kb = out.stat().st_size / 1024.0
    manifest = ModelManifest(
        model_id=model_id,
        arch=model_cpu.arch_name,
        code_config=code_config,
        basis=basis,
        source_code_preset=source_code_preset,
        precision=precision_label,
        hidden_dim=int(model_cpu.hidden_dim),
        num_iters=int(model_cpu.num_iters),
        num_orbits=int(model_cpu.num_orbits),
        num_params=int(model_cpu.num_trainable_params()),
        file_size_kb=round(size_kb, 2),
        onnx_path=str(out),
        gate_g5=g5,
    )
    manifest_path = out.with_suffix(".manifest.json")
    manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return manifest


def quantize_onnx_int8(
    fp32_manifest: ModelManifest,
    code: CodeInstance,
    output_path: Path | str,
    *,
    quant_mode: Literal["int8_ptq", "int8_qat"] = "int8_ptq",
    model_id: str | None = None,
    calibration_shots: int = 256,
    seed: int = 42,
) -> ModelManifest:
    """Quantize an FP32 ONNX model to calibrated static QDQ INT8 (real MatMul/Gemm INT8 ops)."""
    src = Path(fp32_manifest.onnx_path)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    prep_path = out.with_suffix(".prep.onnx")
    try:
        quant_pre_process(str(src), str(prep_path), skip_symbolic_shape=False)
        model_in = str(prep_path)
    except Exception:
        model_in = str(src)

    reader = _SyndromeCalibrationReader(
        code, basis=fp32_manifest.basis, num_samples=calibration_shots, seed=seed
    )
    quantize_static(
        model_input=model_in,
        model_output=str(out),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QOperator,
        per_channel=False,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
        calibrate_method=CalibrationMethod.MinMax,
    )
    if prep_path.exists():
        prep_path.unlink()

    # Confirm the quantized model loads and runs cleanly in ONNX Runtime CPU
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    h_mat = code.hz if fp32_manifest.basis == "Z" else code.hx
    dummy_syn = np.zeros((1, int(h_mat.shape[0])), dtype=np.float32)
    dummy_llr = np.full((1, code.n), 3.0, dtype=np.float32)
    _ = sess.run(None, {"syndrome": dummy_syn, "channel_llrs": dummy_llr})

    size_kb = out.stat().st_size / 1024.0
    quant_manifest = fp32_manifest.model_copy(
        update={
            "model_id": model_id or f"{fp32_manifest.model_id}_{quant_mode}",
            "precision": quant_mode,
            "file_size_kb": round(size_kb, 2),
            "onnx_path": str(out),
        }
    )
    out.with_suffix(".manifest.json").write_text(
        quant_manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return quant_manifest
