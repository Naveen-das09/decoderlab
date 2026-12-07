"""Paired FP32 vs. INT8 quantization-flip and posterior-drift diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from decoderlab.codes.base import CodeInstance
from decoderlab.decoders.base import Decoder
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import SampledDataset
from decoderlab.schemas import CodeConfig, ModelManifest, NoiseConfig, QuantFlipRecord


def analyze_quantization_flips(
    *,
    suite_id: str,
    code: CodeInstance,
    code_config: CodeConfig,
    noise_config: NoiseConfig,
    dataset: SampledDataset,
    fp32_decoder: Decoder,
    quant_decoder: Decoder,
    fp32_manifest: ModelManifest,
    quant_manifest: ModelManifest,
    max_sample_flips: int = 25,
) -> QuantFlipRecord:
    """Compare FP32 and INT8 decoders on identical shots to isolate quantization-induced flips."""
    if quant_manifest.precision not in ("int8_ptq", "int8_qat"):
        raise ValueError(f"Expected int8_ptq or int8_qat manifest, got {quant_manifest.precision}")

    built = build_stim_circuit(
        code,
        noise_config,
        simulation_mode="code_capacity",
        basis=dataset.basis,
        rounds=1,
    )
    fp32_decoder.prepare(code, built)
    quant_decoder.prepare(code, built)

    res_fp32 = fp32_decoder.decode_batch(
        dataset.syndromes, channel_llrs=dataset.channel_llrs, erasure_masks=dataset.erasure_masks
    )
    res_q = quant_decoder.decode_batch(
        dataset.syndromes, channel_llrs=dataset.channel_llrs, erasure_masks=dataset.erasure_masks
    )

    err_fp32 = np.any(res_fp32.observable_preds != dataset.observables, axis=1)
    err_q = np.any(res_q.observable_preds != dataset.observables, axis=1)
    num_shots = int(dataset.syndromes.shape[0])
    fp32_ler = float(np.mean(err_fp32))
    quant_ler = float(np.mean(err_q))

    fp32_pass_q_fail = int(np.sum((~err_fp32) & err_q))
    fp32_fail_q_pass = int(np.sum(err_fp32 & (~err_q)))

    if res_fp32.posteriors is not None and res_q.posteriors is not None:
        drift = np.abs(res_fp32.posteriors - res_q.posteriors)
        mean_drift = float(np.mean(drift))
        max_drift = float(np.max(drift))
    else:
        drift = np.zeros((num_shots, code.n), dtype=np.float32)
        mean_drift = 0.0
        max_drift = 0.0

    # Prioritize shots where FP32 passed and INT8 failed, then other disagreements, then top drift
    flip_indices = np.flatnonzero((~err_fp32) & err_q).tolist()
    flip_indices += np.flatnonzero(err_fp32 & (~err_q)).tolist()
    if len(flip_indices) < max_sample_flips:
        top_drift_idx = np.argsort(-np.max(drift, axis=1)).tolist()
        for idx in top_drift_idx:
            if idx not in flip_indices:
                flip_indices.append(int(idx))
            if len(flip_indices) >= max_sample_flips:
                break

    samples: list[dict[str, Any]] = []
    for idx in flip_indices[:max_sample_flips]:
        entry: dict[str, Any] = {
            "shot_id": int(idx),
            "syndrome": dataset.syndromes[idx].astype(int).tolist(),
            "error": dataset.errors[idx].astype(int).tolist()
            if dataset.errors is not None
            else None,
            "fp32_logical_error": bool(err_fp32[idx]),
            "quant_logical_error": bool(err_q[idx]),
            "max_shot_drift": float(np.max(drift[idx])),
            "fp32_posteriors": (
                np.round(res_fp32.posteriors[idx], 4).tolist()
                if res_fp32.posteriors is not None
                else None
            ),
            "quant_posteriors": (
                np.round(res_q.posteriors[idx], 4).tolist()
                if res_q.posteriors is not None
                else None
            ),
        }
        samples.append(entry)

    compression = fp32_manifest.file_size_kb / max(quant_manifest.file_size_kb, 1e-6)
    return QuantFlipRecord(
        suite_id=suite_id,
        code_config=code_config,
        noise_config=noise_config,
        basis=dataset.basis,
        fp32_model_id=fp32_manifest.model_id,
        quant_model_id=quant_manifest.model_id,
        quant_mode=quant_manifest.precision,
        num_shots=num_shots,
        fp32_ler=fp32_ler,
        quant_ler=quant_ler,
        delta_ler=quant_ler - fp32_ler,
        compression_ratio=round(compression, 3),
        fp32_pass_quant_fail=fp32_pass_q_fail,
        fp32_fail_quant_pass=fp32_fail_q_pass,
        mean_posterior_drift=mean_drift,
        max_posterior_drift=max_drift,
        sample_flip_shots=samples,
    )
