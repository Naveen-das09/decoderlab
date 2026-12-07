"""Tests for static ONNX FP32/INT8 quantization, ONNXNeuralDecoder, and flip diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from decoderlab.codes.registry import build_code
from decoderlab.decoders.base import UnsupportedDecoderError
from decoderlab.decoders.neural_onnx import ONNXNeuralDecoder
from decoderlab.decoders.registry import build_decoder
from decoderlab.models.train import TrainConfig, train_mpnn
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.quantization.flips import analyze_quantization_flips
from decoderlab.quantization.onnx_export import export_model_to_onnx_fp32, quantize_onnx_int8
from decoderlab.schemas import CodeConfig, DecoderConfig, NoiseConfig


def test_onnx_fp32_int8_export_compression_and_flip_diagnostics(tmp_path: Path) -> None:
    cfg_code = CodeConfig(family="bb", preset="bb18")
    bb18 = build_code(cfg_code)

    train_cfg = TrainConfig(
        arch="equivariant_mpnn",
        hidden_dim=32,
        num_iters=3,
        train_shots=600,
        val_shots=150,
        epochs=5,
        batch_size=64,
        p_values=(0.02, 0.05),
        seed=42,
    )
    model_fp32, _ = train_mpnn(bb18, basis="Z", config=train_cfg)

    fp32_path = tmp_path / "bb18_fp32.onnx"
    fp32_manifest = export_model_to_onnx_fp32(
        model_fp32, bb18, cfg_code, fp32_path, model_id="bb18_equiv_fp32"
    )
    assert fp32_path.exists()
    assert fp32_manifest.gate_g5 is not None and fp32_manifest.gate_g5.passed is True

    int8_path = tmp_path / "bb18_int8_ptq.onnx"
    int8_manifest = quantize_onnx_int8(
        fp32_manifest,
        bb18,
        int8_path,
        quant_mode="int8_ptq",
        calibration_shots=128,
    )
    assert int8_path.exists()
    # Genuine INT8 weight compression over FP32
    assert int8_manifest.file_size_kb < fp32_manifest.file_size_kb

    # Decode via PyTorch-free ONNXNeuralDecoder (both pure and +OSD)
    noise = NoiseConfig(noise_type="depolarizing", p=0.03)
    ds = sample_dataset(bb18, noise, shots=100, seed=99, simulation_mode="code_capacity", basis="Z")
    fp32_dec = build_decoder(
        DecoderConfig(name="equivariant_mpnn", params={"onnx_path": str(fp32_path)})
    )
    int8_dec = build_decoder(
        DecoderConfig(name="equivariant_mpnn", params={"onnx_path": str(int8_path)})
    )
    osd_dec = build_decoder(
        DecoderConfig(name="equivariant_mpnn_osd", params={"onnx_path": str(int8_path)})
    )

    flip_rec = analyze_quantization_flips(
        suite_id="quant_test",
        code=bb18,
        code_config=cfg_code,
        noise_config=noise,
        dataset=ds,
        fp32_decoder=fp32_dec,
        quant_decoder=int8_dec,
        fp32_manifest=fp32_manifest,
        quant_manifest=int8_manifest,
    )
    assert flip_rec.compression_ratio > 1.5
    assert flip_rec.num_shots == 100
    assert len(flip_rec.sample_flip_shots) > 0

    built = build_stim_circuit(bb18, noise, simulation_mode="code_capacity", basis="Z")
    osd_dec.prepare(bb18, built)
    res_osd = osd_dec.decode_batch(ds.syndromes, channel_llrs=ds.channel_llrs)
    assert res_osd.corrections is not None
    # OSD-0 guarantees syndrome consistency H c^T == s (mod 2)
    assert np.array_equal((res_osd.corrections @ bb18.hz.T) % 2, ds.syndromes)

    # Shape mismatch on wrong code cleanly raises UnsupportedDecoderError
    bb72 = build_code(CodeConfig(family="bb", preset="bb72"))
    built72 = build_stim_circuit(bb72, noise, simulation_mode="code_capacity", basis="Z")
    wrong_dec = ONNXNeuralDecoder(fp32_path)
    with pytest.raises(UnsupportedDecoderError):
        wrong_dec.prepare(bb72, built72)
