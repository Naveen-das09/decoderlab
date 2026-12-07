"""Paired FP32 vs. INT8 quantization-flip and posterior-drift diagnostics."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from decoderlab.decoders.base import DecodeResult
from decoderlab.noise.dataset import SampledDataset
from decoderlab.schemas import CodeConfig, NoiseConfig, QuantFlipRecord


def analyze_quantization_flips(
    *,
    suite_id: str,
    code_config: CodeConfig,
    noise_config: NoiseConfig,
    basis: Literal["X", "Z"],
    fp32_model_id: str,
    quant_model_id: str,
    quant_mode: Literal["int8_ptq", "int8_qat"],
    dataset: SampledDataset,
    fp32_result: DecodeResult,
    quant_result: DecodeResult,
    fp32_size_kb: float,
    quant_size_kb: float,
    max_flip_shots: int = 30,
) -> QuantFlipRecord:
    """Compare FP32 and INT8 decoder outputs on identical shots to isolate quantization flips."""
    obs = dataset.observables
    num_shots = int(obs.shape[0])
    fp32_fail = np.any(fp32_result.observable_preds != obs, axis=1)
    quant_fail = np.any(quant_result.observable_preds != obs, axis=1)

    fp32_ler = float(np.mean(fp32_fail))
    quant_ler = float(np.mean(quant_fail))
    fp32_pass_quant_fail = int(np.sum((~fp32_fail) & quant_fail))
    fp32_fail_quant_pass = int(np.sum(fp32_fail & (~quant_fail)))

    if fp32_result.posteriors is not None and quant_result.posteriors is not None:
        drift = np.abs(fp32_result.posteriors - quant_result.posteriors)
        mean_drift = float(np.mean(drift))
        max_drift = float(np.max(drift))
    else:
        drift = None
        mean_drift = 0.0
        max_drift = 0.0

    # Capture concrete flip shots (prioritizing regressions: FP32 pass -> INT8 fail)
    regress_idx = np.flatnonzero((~fp32_fail) & quant_fail).tolist()
    improve_idx = np.flatnonzero(fp32_fail & (~quant_fail)).tolist()
    chosen = (regress_idx + improve_idx)[:max_flip_shots]

    sample_shots: list[dict[str, Any]] = []
    for idx in chosen:
        entry: dict[str, Any] = {
            "shot_id": int(idx),
            "syndrome": dataset.syndromes[idx].astype(int).tolist(),
            "observable_true": obs[idx].astype(int).tolist(),
            "fp32_logical_error": bool(fp32_fail[idx]),
            "quant_logical_error": bool(quant_fail[idx]),
            "flip_type": "regression"
            if (not fp32_fail[idx] and quant_fail[idx])
            else "improvement",
        }
        if dataset.errors is not None:
            entry["error"] = dataset.errors[idx].astype(int).tolist()
            entry["error_weight"] = int(np.sum(dataset.errors[idx]))
        if fp32_result.corrections is not None:
            entry["fp32_correction"] = fp32_result.corrections[idx].astype(int).tolist()
        if quant_result.corrections is not None:
            entry["quant_correction"] = quant_result.corrections[idx].astype(int).tolist()
        if (
            drift is not None
            and fp32_result.posteriors is not None
            and quant_result.posteriors is not None
        ):
            entry["fp32_posteriors"] = np.round(fp32_result.posteriors[idx], 4).tolist()
            entry["quant_posteriors"] = np.round(quant_result.posteriors[idx], 4).tolist()
            entry["max_shot_drift"] = float(np.max(drift[idx]))
        sample_shots.append(entry)

    compression = fp32_size_kb / max(quant_size_kb, 1e-6)
    return QuantFlipRecord(
        suite_id=suite_id,
        code_config=code_config,
        noise_config=noise_config,
        basis=basis,
        fp32_model_id=fp32_model_id,
        quant_model_id=quant_model_id,
        quant_mode=quant_mode,
        num_shots=num_shots,
        fp32_ler=fp32_ler,
        quant_ler=quant_ler,
        delta_ler=quant_ler - fp32_ler,
        compression_ratio=compression,
        fp32_pass_quant_fail=fp32_pass_quant_fail,
        fp32_fail_quant_pass=fp32_fail_quant_pass,
        mean_posterior_drift=mean_drift,
        max_posterior_drift=max_drift,
        sample_flip_shots=sample_shots,
    )
