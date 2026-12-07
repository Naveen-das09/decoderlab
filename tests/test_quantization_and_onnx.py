"""Tests for ONNX FP32/INT8 export, CPU neural decoding, OSD mode, and flip diagnostics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from decoderlab.codes.registry import build_code
from decoderlab.decoders.base import UnsupportedDecoderError
from decoderlab.decoders.registry import build_decoder
from decoderlab.models.train import TrainConfig, train_mpnn
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.quantization.flips import analyze_quantization_flips
from decoderlab.quantization.onnx_export import export_model_to_onnx, quantize_onnx_static_int8
from decoderlab.schemas import CodeConfig, DecoderConfig, NoiseConfig


def test_onnx_fp32_and_int8_export_decode_and_flip_analysis(tmp_path: Path) -> None:
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    cfg = TrainConfig(
        arch="equivariant_mpnn",
        hidden_dim=32,
        num_iters=3,
        train_shots=320,
        val_shots=80,
        epochs=3,
        batch_size=64,
        p_values=(0.02, 0.05),
        seed=42,
    )
    model_fp32, _ = train_mpnn(bb18, basis="Z", config=cfg)

    fp32_path = export_model_to_onnx(model_fp32, tmp_path / "bb18_fp32.onnx")
    assert fp32_path.exists()

    noise = NoiseConfig(noise_type="depolarizing", p=0.04)
    cal_ds = sample_dataset(bb18, noise, shots=64, seed=101, simulation_mode="code_capacity")
    int8_path = quantize_onnx_static_int8(
        fp32_path, tmp_path / "bb18_int8_ptq.onnx", cal_ds.syndromes, cal_ds.channel_llrs
    )
    assert int8_path.exists()

    fp32_kb = fp32_path.stat().st_size / 1024.0
    int8_kb = int8_path.stat().st_size / 1024.0
    # True INT8 quantization compresses weight storage cleanly
    assert int8_kb < fp32_kb

    built = build_stim_circuit(bb18, noise, simulation_mode="code_capacity", basis="Z")
    eval_ds = sample_dataset(bb18, noise, shots=50, seed=202, simulation_mode="code_capacity")

    dec_fp32 = build_decoder(
        DecoderConfig(
            name="equivariant_mpnn", params={"onnx_path": str(fp32_path), "precision": "fp32"}
        )
    )
    dec_int8 = build_decoder(
        DecoderConfig(
            name="equivariant_mpnn", params={"onnx_path": str(int8_path), "precision": "int8_ptq"}
        )
    )
    dec_osd = build_decoder(
        DecoderConfig(
            name="equivariant_mpnn_osd",
            params={"onnx_path": str(int8_path), "precision": "int8_ptq"},
        )
    )
    dec_fp32.prepare(bb18, built)
    dec_int8.prepare(bb18, built)
    dec_osd.prepare(bb18, built)

    res_fp32 = dec_fp32.decode_batch(eval_ds.syndromes, channel_llrs=eval_ds.channel_llrs)
    res_int8 = dec_int8.decode_batch(eval_ds.syndromes, channel_llrs=eval_ds.channel_llrs)
    res_osd = dec_osd.decode_batch(eval_ds.syndromes, channel_llrs=eval_ds.channel_llrs)

    assert res_fp32.posteriors is not None and res_int8.posteriors is not None
    assert res_osd.corrections is not None
    # OSD-0 guarantees syndrome-consistent corrections: H_z @ C^T == s (mod 2)
    syn_check = (res_osd.corrections.astype(np.int64) @ bb18.hz.astype(np.int64).T) % 2
    assert np.array_equal(syn_check, eval_ds.syndromes)

    flip_rec = analyze_quantization_flips(
        suite_id="test_quant",
        code_config=CodeConfig(family="bb", preset="bb18"),
        noise_config=noise,
        basis="Z",
        fp32_model_id="bb18_fp32",
        quant_model_id="bb18_int8_ptq",
        quant_mode="int8_ptq",
        dataset=eval_ds,
        fp32_result=res_fp32,
        quant_result=res_int8,
        fp32_size_kb=fp32_kb,
        quant_size_kb=int8_kb,
    )
    assert flip_rec.compression_ratio > 1.0
    assert flip_rec.mean_posterior_drift >= 0.0

    # Static ONNX shape mismatch raises UnsupportedDecoderError cleanly
    bb72 = build_code(CodeConfig(family="bb", preset="bb72"))
    built72 = build_stim_circuit(bb72, noise, simulation_mode="code_capacity", basis="Z")
    with pytest.raises(UnsupportedDecoderError, match="Static ONNX checkpoint expects"):
        dec_fp32.prepare(bb72, built72)
