"""Batch-1 and batched latency profiler with QPU real-time backlog feasibility ratios."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import Literal

import numpy as np

from decoderlab.codes.registry import build_code
from decoderlab.decoders.registry import build_decoder
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.schemas import (
    QPU_CYCLE_DEADLINES_US,
    CodeConfig,
    DecoderConfig,
    LatencyProfileRecord,
    NoiseConfig,
    PrecisionMode,
    RuntimeBackend,
    SimulationMode,
)
from decoderlab.validation.stats import summarize_latencies


def compute_backlog_ratios(p99_us: float, rounds: int = 1) -> dict[str, float]:
    """Compute amortized backlog feasibility ratio tau_p99 / (rounds * tau_cycle) per QPU class."""
    r = max(1, rounds)
    return {
        qpu: round(float(p99_us) / (r * deadline_us), 4)
        for qpu, deadline_us in QPU_CYCLE_DEADLINES_US.items()
    }


def benchmark_onnx_latency(
    *,
    suite_id: str,
    code_config: CodeConfig,
    onnx_path: Path | str,
    precision: PrecisionMode,
    num_checks: int,
    num_data: int,
    decoder_name: str = "equivariant_mpnn",
    batch_size: int = 1,
    warmup_iters: int = 20,
    measure_iters: int = 150,
    num_threads: int = 1,
    seed: int = 42,
) -> LatencyProfileRecord:
    """Profile ONNX Runtime CPU inference at batch_size=1 or batched throughput."""
    import onnxruntime as ort

    path = Path(onnx_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])

    rng = np.random.default_rng(seed)
    syn = rng.integers(0, 2, size=(batch_size, num_checks)).astype(np.float32)
    llrs = rng.uniform(1.0, 5.0, size=(batch_size, num_data)).astype(np.float32)
    feed = {"syndrome": syn, "channel_llrs": llrs}

    for _ in range(warmup_iters):
        session.run(["logits"], feed)

    per_call_us = np.zeros(measure_iters, dtype=np.float64)
    pre_us = np.zeros(measure_iters, dtype=np.float64)
    inf_us = np.zeros(measure_iters, dtype=np.float64)
    post_us = np.zeros(measure_iters, dtype=np.float64)
    for i in range(measure_iters):
        t0 = time.perf_counter_ns()
        feed_i = {"syndrome": np.ascontiguousarray(syn), "channel_llrs": np.ascontiguousarray(llrs)}
        t1 = time.perf_counter_ns()
        logits = session.run(["logits"], feed_i)[0]
        t2 = time.perf_counter_ns()
        _ = (logits >= 0.0).astype(np.uint8)
        t3 = time.perf_counter_ns()
        pre_us[i] = (t1 - t0) / 1000.0
        inf_us[i] = (t2 - t1) / 1000.0
        post_us[i] = (t3 - t2) / 1000.0
        per_call_us[i] = (t3 - t0) / 1000.0

    lat = summarize_latencies(per_call_us, batch_size=batch_size)
    mean_sec = max(lat.mean_us * 1e-6, 1e-12)
    throughput = float(batch_size / mean_sec)

    runtime_map: dict[PrecisionMode, RuntimeBackend] = {
        "fp32": "onnx_cpu_fp32",
        "fp16": "onnx_cpu_fp32",
        "int8_ptq": "onnx_cpu_int8_ptq",
        "int8_qat": "onnx_cpu_int8_qat",
    }
    return LatencyProfileRecord(
        suite_id=suite_id,
        code_config=code_config,
        decoder_name=decoder_name,
        precision=precision,
        runtime=runtime_map[precision],
        hardware_spec=f"cpu-{platform.machine()}-{num_threads}t",
        batch_size=batch_size,
        rounds=1,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        latency=lat,
        throughput_shots_per_sec=throughput,
        model_size_kb=path.stat().st_size / 1024.0,
        backlog_ratios=compute_backlog_ratios(lat.p99_us, rounds=1),
        phase_breakdown_us={
            "preprocess_mean_us": round(float(np.mean(pre_us)), 3),
            "inference_mean_us": round(float(np.mean(inf_us)), 3),
            "postprocess_mean_us": round(float(np.mean(post_us)), 3),
            "total_p99_us": round(lat.p99_us, 3),
        },
    )


def benchmark_classical_latency(
    *,
    suite_id: str,
    code_config: CodeConfig,
    noise_config: NoiseConfig,
    decoder_config: DecoderConfig,
    simulation_mode: SimulationMode = "code_capacity",
    basis: Literal["X", "Z"] = "Z",
    rounds: int = 1,
    warmup_iters: int = 10,
    measure_iters: int = 100,
    seed: int = 42,
) -> LatencyProfileRecord:
    """Profile batch-size-1 CPU decode latency for MWPM, BP+OSD, or BP+LSD."""
    code = build_code(code_config)
    built = build_stim_circuit(
        code, noise_config, simulation_mode=simulation_mode, basis=basis, rounds=rounds
    )
    decoder = build_decoder(decoder_config)
    decoder.prepare(code, built)

    total = warmup_iters + measure_iters
    ds = sample_dataset(
        code,
        noise_config,
        shots=total,
        seed=seed,
        simulation_mode=simulation_mode,
        basis=basis,
        rounds=rounds,
    )
    res = decoder.decode_batch(
        ds.syndromes, channel_llrs=ds.channel_llrs, erasure_masks=ds.erasure_masks
    )
    measured = res.latencies_us[warmup_iters:]
    lat = summarize_latencies(measured, batch_size=1)
    throughput = float(1.0 / max(lat.mean_us * 1e-6, 1e-12))

    return LatencyProfileRecord(
        suite_id=suite_id,
        code_config=code_config,
        decoder_name=decoder_config.name,
        precision="classical",
        runtime="classical_cpu",
        hardware_spec=f"cpu-{platform.machine()}",
        batch_size=1,
        rounds=built.rounds,
        warmup_iters=warmup_iters,
        measure_iters=measure_iters,
        latency=lat,
        throughput_shots_per_sec=throughput,
        model_size_kb=0.0,
        backlog_ratios=compute_backlog_ratios(lat.p99_us, rounds=built.rounds),
        phase_breakdown_us={
            "preprocess_mean_us": 0.0,
            "inference_mean_us": round(lat.mean_us, 3),
            "postprocess_mean_us": 0.0,
            "total_p99_us": round(lat.p99_us, 3),
        },
    )
