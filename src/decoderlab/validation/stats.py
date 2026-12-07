"""Exact QEC statistical estimators: Wilson intervals, zero-failure bounds, and latency stats."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from decoderlab.schemas import LatencySummary


def wilson_ci(failures: int, shots: int, confidence: float = 0.95) -> tuple[float, float]:
    """Compute exact Wilson score confidence interval clamped cleanly to [0.0, 1.0]."""
    if shots <= 0:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if failures < 0 or failures > shots:
        raise ValueError(f"failures must satisfy 0 <= failures <= shots ({shots}), got {failures}")

    p_hat = failures / shots
    z = float(norm.ppf(1.0 - (1.0 - confidence) / 2.0))
    z2 = z * z
    denom = 1.0 + z2 / shots
    center = (p_hat + z2 / (2.0 * shots)) / denom
    margin = (z / denom) * math.sqrt((p_hat * (1.0 - p_hat)) / shots + z2 / (4.0 * shots * shots))
    lo = max(0.0, center - margin)
    hi = min(1.0, center + margin)
    if failures == 0:
        lo = 0.0
    if failures == shots:
        hi = 1.0
    return lo, hi


def zero_failure_upper_bound(shots: int, confidence: float = 0.95) -> float:
    """One-sided exact upper bound when 0 failures are observed: -ln(1 - confidence) / shots."""
    if shots <= 0:
        raise ValueError(f"shots must be >= 1, got {shots}")
    return min(1.0, -math.log(1.0 - confidence) / shots)


def combined_css_ler(p_x: float, p_z: float) -> float:
    """Combined CSS block logical error rate from independent X- and Z-memory error rates."""
    px = float(np.clip(p_x, 0.0, 1.0))
    pz = float(np.clip(p_z, 0.0, 1.0))
    return float(1.0 - (1.0 - px) * (1.0 - pz))


def summarize_latencies(latencies_us: np.ndarray, batch_size: int = 1) -> LatencySummary:
    """Summarize per-shot microsecond decode latencies into mean and tail percentiles."""
    arr = np.asarray(latencies_us, dtype=np.float64)
    if arr.size == 0:
        return LatencySummary(
            mean_us=0.0, p50_us=0.0, p95_us=0.0, p99_us=0.0, p999_us=0.0, batch_size=batch_size
        )
    return LatencySummary(
        mean_us=float(np.mean(arr)),
        p50_us=float(np.percentile(arr, 50)),
        p95_us=float(np.percentile(arr, 95)),
        p99_us=float(np.percentile(arr, 99)),
        p999_us=float(np.percentile(arr, 99.9)),
        batch_size=batch_size,
    )
