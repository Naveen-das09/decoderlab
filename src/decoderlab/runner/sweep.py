"""End-to-end experiment recipe executor with G0-G3 gates and dual-basis Z-bias support."""

from __future__ import annotations

import platform
import subprocess
from typing import Any, Literal

import numpy as np
import stim

from decoderlab.codes.registry import build_code
from decoderlab.decoders.registry import build_decoder
from decoderlab.noise.circuits import build_stim_circuit, expand_bases_for_noise
from decoderlab.noise.dataset import SampledDataset, sample_dataset
from decoderlab.schemas import (
    DecoderConfig,
    ExperimentRecipe,
    GateResult,
    LatencySummary,
    NoiseConfig,
    RunRecord,
)
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g0, run_gate_g1, run_gate_g3
from decoderlab.validation.stats import combined_css_ler, summarize_latencies


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL, text=True
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _build_shot_reservoir(
    ds: SampledDataset,
    obs_preds: np.ndarray,
    corrections: np.ndarray | None,
    latencies_us: np.ndarray,
    diagnostics: dict[str, Any],
    max_shots: int,
) -> list[dict[str, Any]]:
    """Curate up to `max_shots` shots prioritizing logical failures for debugger deep-linking."""
    if max_shots <= 0:
        return []
    logical_errors = np.any(obs_preds != ds.observables, axis=1)
    fail_indices = np.flatnonzero(logical_errors).tolist()
    pass_indices = np.flatnonzero(~logical_errors).tolist()
    chosen = (fail_indices + pass_indices)[:max_shots]

    bp_conv = diagnostics.get("bp_converged")
    bp_iters = diagnostics.get("bp_iterations")
    mode = "code_capacity" if ds.simulation_mode == "code_capacity" else "spacetime"

    reservoir: list[dict[str, Any]] = []
    for idx in chosen:
        entry: dict[str, Any] = {
            "shot_id": int(idx),
            "mode": mode,
            "basis": ds.basis,
            "logical_error": bool(logical_errors[idx]),
            "syndrome": ds.syndromes[idx].astype(int).tolist(),
            "observable_true": ds.observables[idx].astype(int).tolist(),
            "observable_pred": obs_preds[idx].astype(int).tolist(),
            "latency_us": float(latencies_us[idx]),
        }
        if mode == "code_capacity" and ds.errors is not None:
            entry["error"] = ds.errors[idx].astype(int).tolist()
            entry["error_weight"] = int(np.sum(ds.errors[idx]))
            if ds.erasure_masks is not None:
                entry["erasure_mask"] = ds.erasure_masks[idx].astype(int).tolist()
        if corrections is not None:
            entry["correction"] = corrections[idx].astype(int).tolist()
        if bp_conv is not None:
            entry["bp_converged"] = bool(bp_conv[idx])
        if bp_iters is not None:
            entry["bp_iterations"] = int(bp_iters[idx])
        reservoir.append(entry)
    return reservoir


def _make_css_combined_record(
    recipe: ExperimentRecipe,
    noise: NoiseConfig,
    dec_cfg: DecoderConfig,
    rec_x: RunRecord,
    rec_z: RunRecord,
    git_sha: str,
    hw_spec: str,
) -> RunRecord:
    p_comb = combined_css_ler(rec_x.logical_error_rate, rec_z.logical_error_rate)
    ci_lo = combined_css_ler(rec_x.ci_low, rec_z.ci_low)
    ci_hi = combined_css_ler(rec_x.ci_high, rec_z.ci_high)
    is_ub = rec_x.is_upper_bound and rec_z.is_upper_bound
    ub = combined_css_ler(rec_x.upper_bound or 0.0, rec_z.upper_bound or 0.0) if is_ub else None
    lat = LatencySummary(
        mean_us=rec_x.latency.mean_us + rec_z.latency.mean_us,
        p50_us=rec_x.latency.p50_us + rec_z.latency.p50_us,
        p95_us=rec_x.latency.p95_us + rec_z.latency.p95_us,
        p99_us=rec_x.latency.p99_us + rec_z.latency.p99_us,
        p999_us=(rec_x.latency.p999_us or 0.0) + (rec_z.latency.p999_us or 0.0),
        batch_size=1,
    )
    return RunRecord(
        suite_id=recipe.suite_id,
        git_sha=git_sha,
        stim_version=stim.__version__,
        hardware_spec=hw_spec,
        simulation_mode=recipe.simulation_mode,
        basis="CSS",
        rounds=1 if recipe.simulation_mode == "code_capacity" else recipe.rounds,
        code_config=recipe.code,
        noise_config=noise,
        decoder_config=dec_cfg,
        circuit_hash=f"{rec_x.circuit_hash}+{rec_z.circuit_hash}",
        dem_hash=f"{rec_x.dem_hash}+{rec_z.dem_hash}",
        rng_seed=recipe.seed,
        num_shots=min(rec_x.num_shots, rec_z.num_shots),
        num_logical_errors=rec_x.num_logical_errors + rec_z.num_logical_errors,
        logical_error_rate=p_comb,
        ci_low=ci_lo,
        ci_high=ci_hi,
        is_upper_bound=is_ub,
        upper_bound=ub,
        latency=lat,
        bp_convergence_rate=(
            0.5 * (rec_x.bp_convergence_rate + rec_z.bp_convergence_rate)
            if rec_x.bp_convergence_rate is not None and rec_z.bp_convergence_rate is not None
            else None
        ),
        gate_results=rec_x.gate_results,
        validated=rec_x.validated and rec_z.validated,
    )


def run_experiment_recipe(recipe: ExperimentRecipe, store: RunStore) -> list[RunRecord]:
    """Execute a full validated QEC sweep recipe and persist runs + shot reservoirs."""
    code = build_code(recipe.code)
    gate_g0 = run_gate_g0(code)
    if not gate_g0.passed:
        raise ValueError(f"Aborted recipe: Gate G0 failed — {gate_g0.detail}")

    git_sha = _current_git_sha()
    hw_spec = f"cpu-{platform.machine()}"
    all_records: list[RunRecord] = []

    for noise_idx, noise in enumerate(recipe.noise_sweep):
        bases: list[Literal["X", "Z"]] = expand_bases_for_noise(
            noise, recipe.basis, allow_single_basis=recipe.allow_single_basis
        )
        per_decoder_basis: dict[str, dict[str, RunRecord]] = {}

        for basis in bases:
            # Gate G1 noiseless check for this (code, mode, basis, rounds)
            noiseless = build_stim_circuit(
                code,
                NoiseConfig(noise_type="depolarizing", p=0.0),
                simulation_mode=recipe.simulation_mode,
                basis=basis,
                rounds=recipe.rounds,
            )
            gate_g1 = run_gate_g1(code, noiseless, shots=32)

            built = build_stim_circuit(
                code,
                noise,
                simulation_mode=recipe.simulation_mode,
                basis=basis,
                rounds=recipe.rounds,
            )
            point_seed = recipe.seed + noise_idx * 1009 + (0 if basis == "Z" else 503)
            ds = sample_dataset(
                code,
                noise,
                shots=recipe.shots_per_point,
                seed=point_seed,
                simulation_mode=recipe.simulation_mode,
                basis=basis,
                rounds=recipe.rounds,
                split_id="eval",
            )

            for dec_cfg in recipe.decoders:
                decoder = build_decoder(dec_cfg)
                if not decoder.supports(code, recipe.simulation_mode):
                    continue
                decoder.prepare(code, built)
                res = decoder.decode_batch(
                    ds.syndromes,
                    channel_llrs=ds.channel_llrs,
                    erasure_masks=ds.erasure_masks,
                )
                logical_errors = np.any(res.observable_preds != ds.observables, axis=1)
                num_fail = int(np.sum(logical_errors))
                total_shots = int(ds.syndromes.shape[0])
                latencies_all = [res.latencies_us]

                # Adaptive sampling: draw additional deterministic batches until target_failures
                if (
                    recipe.target_failures is not None
                    and recipe.max_shots is not None
                    and recipe.max_shots > total_shots
                ):
                    extra_round = 1
                    while num_fail < recipe.target_failures and total_shots < recipe.max_shots:
                        batch_n = min(recipe.shots_per_point, recipe.max_shots - total_shots)
                        extra_ds = sample_dataset(
                            code,
                            noise,
                            shots=batch_n,
                            seed=point_seed + extra_round * 7919,
                            simulation_mode=recipe.simulation_mode,
                            basis=basis,
                            rounds=recipe.rounds,
                            split_id="eval",
                        )
                        extra_res = decoder.decode_batch(
                            extra_ds.syndromes,
                            channel_llrs=extra_ds.channel_llrs,
                            erasure_masks=extra_ds.erasure_masks,
                        )
                        extra_fail = int(
                            np.sum(
                                np.any(extra_res.observable_preds != extra_ds.observables, axis=1)
                            )
                        )
                        num_fail += extra_fail
                        total_shots += batch_n
                        latencies_all.append(extra_res.latencies_us)
                        extra_round += 1

                combined_lat = (
                    np.concatenate(latencies_all) if len(latencies_all) > 1 else latencies_all[0]
                )
                syn_rate: float | None = res.diagnostics.get("syndrome_consistency_rate")
                if (
                    syn_rate is None
                    and recipe.simulation_mode == "code_capacity"
                    and res.corrections is not None
                ):
                    h_chk = code.hz if basis == "Z" else code.hx
                    pred_syn = (res.corrections.astype(np.int64) @ h_chk.astype(np.int64).T) % 2
                    syn_rate = float(np.mean(np.all(pred_syn == ds.syndromes, axis=1)))

                g3 = run_gate_g3(num_fail, total_shots)
                gates: list[GateResult] = [gate_g0, gate_g1, g3["gate"]]
                validated = all(g.passed for g in gates)

                record = RunRecord(
                    suite_id=recipe.suite_id,
                    git_sha=git_sha,
                    stim_version=stim.__version__,
                    hardware_spec=hw_spec,
                    simulation_mode=recipe.simulation_mode,
                    basis=basis,
                    rounds=built.rounds,
                    code_config=recipe.code,
                    noise_config=noise,
                    decoder_config=dec_cfg,
                    circuit_hash=built.circuit_hash,
                    dem_hash=built.dem_hash,
                    rng_seed=point_seed,
                    num_shots=total_shots,
                    num_logical_errors=num_fail,
                    logical_error_rate=g3["logical_error_rate"],
                    ci_low=g3["ci_low"],
                    ci_high=g3["ci_high"],
                    is_upper_bound=g3["is_upper_bound"],
                    upper_bound=g3["upper_bound"],
                    latency=summarize_latencies(combined_lat, batch_size=1),
                    bp_convergence_rate=res.diagnostics.get("bp_convergence_rate"),
                    syndrome_consistency_rate=syn_rate,
                    gate_results=gates,
                    validated=validated,
                )
                reservoir = _build_shot_reservoir(
                    ds,
                    res.observable_preds,
                    res.corrections,
                    res.latencies_us,
                    res.diagnostics,
                    recipe.max_reservoir_shots,
                )
                store.save_run(record, shot_reservoir=reservoir)
                all_records.append(record)
                per_decoder_basis.setdefault(dec_cfg.model_dump_json(), {})[basis] = record

        # Emit combined CSS record whenever both X and Z ran for a decoder at this noise point
        if set(bases) == {"X", "Z"}:
            for dec_cfg in recipe.decoders:
                pair = per_decoder_basis.get(dec_cfg.model_dump_json(), {})
                if "X" in pair and "Z" in pair:
                    css_rec = _make_css_combined_record(
                        recipe, noise, dec_cfg, pair["X"], pair["Z"], git_sha, hw_spec
                    )
                    store.save_run(css_rec, shot_reservoir=None)
                    all_records.append(css_rec)

    return all_records
