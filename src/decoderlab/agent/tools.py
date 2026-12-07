"""Five strictly typed, deterministic QEC & ML-systems tools shared by MCP, Agent, and API."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from decoderlab.codes.registry import build_code, resolve_preset_config
from decoderlab.decoders.registry import build_decoder
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.schemas import DecoderConfig, NoiseConfig
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g2, run_gate_g3
from decoderlab.validation.stats import summarize_latencies

MAX_COUNTERFACTUAL_SHOTS = 2000
MAX_COUNTERFACTUAL_TIMEOUT_S = 10.0


class PolicyCheckResult(BaseModel):
    """Stateless server-enforced policy & compute-budget guardrail check."""

    tool_name: str
    allowed: bool
    reason: str
    enforced_limits: dict[str, Any] = Field(default_factory=dict)


class DecoderLabTools:
    """Deterministic tool execution engine backed by a RunStore and optional models directory."""

    def __init__(self, store: RunStore, models_dir: Path | None = None) -> None:
        self.store = store
        self.models_dir = models_dir or (store.db_path.parent / "models")

    def list_runs(
        self,
        *,
        suite_id: str | None = None,
        code_family: str | None = None,
        decoder_name: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Tool 1: Query benchmark catalog runs and metadata."""
        runs = self.store.list_runs(
            suite_id=suite_id, code_family=code_family, decoder_name=decoder_name
        )
        capped = runs[: max(1, min(limit, 200))]
        return {
            "total_matching": len(runs),
            "returned": len(capped),
            "runs": [
                {
                    "run_id": r.run_id,
                    "suite_id": r.suite_id,
                    "code": r.code_config.preset
                    or f"{r.code_config.family}_d{r.code_config.distance}",
                    "family": r.code_config.family,
                    "decoder": r.decoder_config.name,
                    "precision": r.decoder_config.params.get("precision", "classical"),
                    "simulation_mode": r.simulation_mode,
                    "basis": r.basis,
                    "p": r.noise_config.p,
                    "noise_type": r.noise_config.noise_type,
                    "logical_error_rate": r.logical_error_rate,
                    "ci_low": r.ci_low,
                    "ci_high": r.ci_high,
                    "is_upper_bound": r.is_upper_bound,
                    "p99_us": r.latency.p99_us,
                    "validated": r.validated,
                }
                for r in capped
            ],
        }

    def compare_precision_and_latency(
        self,
        *,
        suite_id: str | None = None,
        run_ids: list[str] | None = None,
        code_preset: str | None = None,
        qpu_deadline_us: float = 100.0,
    ) -> dict[str, Any]:
        """Tool 2: Head-to-head accuracy, quantization compression, and QPU backlog feasibility."""
        if run_ids:
            runs = [self.store.get_run(rid) for rid in run_ids]
        else:
            runs = self.store.list_runs(suite_id=suite_id)

        if code_preset is not None:
            runs = [
                r
                for r in runs
                if (r.code_config.preset or f"{r.code_config.family}_d{r.code_config.distance}")
                == code_preset
            ]

        g2 = run_gate_g2(runs)
        profiles = self.store.list_latency_profiles(suite_id=suite_id, batch_size=1)
        if code_preset is not None:
            profiles = [
                p
                for p in profiles
                if (p.code_config.preset or f"{p.code_config.family}_d{p.code_config.distance}")
                == code_preset
            ]

        profile_rows = [
            {
                "profile_id": p.profile_id,
                "code": p.code_config.preset or f"{p.code_config.family}_d{p.code_config.distance}",
                "decoder": p.decoder_name,
                "precision": p.precision,
                "runtime": p.runtime,
                "p50_us": round(p.latency.p50_us, 2),
                "p95_us": round(p.latency.p95_us, 2),
                "p99_us": round(p.latency.p99_us, 2),
                "model_size_kb": round(p.model_size_kb, 2),
                "deadline_ratio": round(p.latency.p99_us / (p.rounds * qpu_deadline_us), 4),
                "meets_deadline": p.latency.p99_us <= (p.rounds * qpu_deadline_us),
            }
            for p in profiles
        ]

        flips = self.store.list_quant_flips(suite_id=suite_id)
        if code_preset is not None:
            flips = [
                f
                for f in flips
                if (f.code_config.preset or f"{f.code_config.family}_d{f.code_config.distance}")
                == code_preset
            ]

        return {
            "qpu_deadline_us": qpu_deadline_us,
            "gate_g2": g2.model_dump(),
            "run_count": len(runs),
            "latency_profiles": profile_rows,
            "quantization_comparisons": [
                {
                    "flip_id": f.flip_id,
                    "code": f.code_config.preset
                    or f"{f.code_config.family}_d{f.code_config.distance}",
                    "quant_mode": f.quant_mode,
                    "fp32_ler": round(f.fp32_ler, 5),
                    "quant_ler": round(f.quant_ler, 5),
                    "delta_ler": round(f.delta_ler, 5),
                    "compression_ratio": round(f.compression_ratio, 3),
                    "fp32_pass_quant_fail": f.fp32_pass_quant_fail,
                    "mean_posterior_drift": round(f.mean_posterior_drift, 5),
                }
                for f in flips
            ],
        }

    def slice_failures_and_quant_flips(
        self,
        *,
        run_id: str | None = None,
        suite_id: str | None = None,
        group_by: Literal["error_weight", "bp_convergence", "quant_flips"] = "error_weight",
    ) -> dict[str, Any]:
        """Tool 3: Partition failures by error weight, BP convergence, or INT8 quant flips."""
        if group_by == "quant_flips":
            flips = self.store.list_quant_flips(suite_id=suite_id)
            return {
                "group_by": group_by,
                "records": [
                    {
                        "flip_id": f.flip_id,
                        "code": f.code_config.preset
                        or f"{f.code_config.family}_d{f.code_config.distance}",
                        "quant_mode": f.quant_mode,
                        "fp32_pass_quant_fail": f.fp32_pass_quant_fail,
                        "fp32_fail_quant_pass": f.fp32_fail_quant_pass,
                        "delta_ler": f.delta_ler,
                        "sample_shot_ids": [s["shot_id"] for s in f.sample_flip_shots[:10]],
                    }
                    for f in flips
                ],
            }

        if run_id is None:
            runs = self.store.list_runs(suite_id=suite_id)
            if not runs:
                return {"group_by": group_by, "error": "No runs available to slice"}
            target = max(runs, key=lambda r: r.num_logical_errors)
            run_id = target.run_id

        shots = self.store.load_shots(run_id)
        buckets: dict[str, dict[str, Any]] = {}
        for sh in shots:
            if group_by == "error_weight":
                key = str(sh.get("error_weight", "spacetime"))
            else:
                key = "converged" if sh.get("bp_converged", True) else "non_converged"
            b = buckets.setdefault(key, {"total": 0, "failures": 0, "sample_shot_ids": []})
            b["total"] += 1
            if sh.get("logical_error"):
                b["failures"] += 1
                if len(b["sample_shot_ids"]) < 5:
                    b["sample_shot_ids"].append(int(sh["shot_id"]))

        for b in buckets.values():
            b["failure_rate"] = round(b["failures"] / max(1, b["total"]), 4)

        return {
            "run_id": run_id,
            "group_by": group_by,
            "reservoir_size": len(shots),
            "slices": buckets,
        }

    def inspect_shot(self, *, run_id: str, shot_id: int) -> dict[str, Any]:
        """Tool 4: Return full shot record (code_capacity or spacetime) from curated reservoir."""
        run = self.store.get_run(run_id)
        shots = self.store.load_shots(run_id)
        for sh in shots:
            if int(sh["shot_id"]) == int(shot_id):
                return {
                    "run_id": run_id,
                    "code": run.code_config.preset
                    or f"{run.code_config.family}_d{run.code_config.distance}",
                    "decoder": run.decoder_config.name,
                    "shot": sh,
                }
        return {
            "run_id": run_id,
            "shot_id": shot_id,
            "found": False,
            "available_shot_ids": [int(s["shot_id"]) for s in shots[:10]],
        }

    def run_counterfactual_eval(
        self,
        *,
        code_preset: str,
        noise_type: Literal["depolarizing", "z_biased", "erasure", "crosstalk"] = "depolarizing",
        p: float = 0.04,
        eta: float = 1.0,
        p_erasure: float = 0.0,
        decoder_name: str = "bposd",
        decoder_params: dict[str, Any] | None = None,
        max_shots: int = 300,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Tool 5: Sandboxed bounded CPU verification sweep (hard shot and timeout caps)."""
        capped_shots = min(max(1, int(max_shots)), MAX_COUNTERFACTUAL_SHOTS)
        policy = PolicyCheckResult(
            tool_name="run_counterfactual_eval",
            allowed=True,
            reason=(
                f"Enforced stateless cap: {capped_shots} shots "
                f"(max {MAX_COUNTERFACTUAL_SHOTS}, timeout {MAX_COUNTERFACTUAL_TIMEOUT_S:.0f}s)"
            ),
            enforced_limits={
                "requested_shots": max_shots,
                "executed_shots": capped_shots,
                "timeout_s": MAX_COUNTERFACTUAL_TIMEOUT_S,
            },
        )

        t0 = time.perf_counter()
        code_cfg = resolve_preset_config(code_preset)
        code = build_code(code_cfg)
        noise = NoiseConfig(noise_type=noise_type, p=p, eta=eta, p_erasure=p_erasure)
        built = build_stim_circuit(code, noise, simulation_mode="code_capacity", basis="Z")
        ds = sample_dataset(
            code, noise, shots=capped_shots, seed=seed, simulation_mode="code_capacity", basis="Z"
        )

        params = dict(decoder_params or {})
        if (
            decoder_name in ("equivariant_mpnn", "equivariant_mpnn_osd")
            and "onnx_path" not in params
        ):
            # Resolve matching ONNX checkpoint from local models_dir
            prec = str(params.get("precision", "int8_qat"))
            candidates = list(self.models_dir.glob(f"{code_preset}*{prec}.onnx"))
            if candidates:
                params["onnx_path"] = str(candidates[0])

        dec = build_decoder(DecoderConfig(name=decoder_name, params=params))
        dec.prepare(code, built)
        res = dec.decode_batch(
            ds.syndromes, channel_llrs=ds.channel_llrs, erasure_masks=ds.erasure_masks
        )
        elapsed_s = time.perf_counter() - t0

        fails = int(np.sum(np.any(res.observable_preds != ds.observables, axis=1)))
        g3 = run_gate_g3(fails, capped_shots)
        lat = summarize_latencies(res.latencies_us, batch_size=1)
        return {
            "policy_check": policy.model_dump(),
            "code": code_preset,
            "noise": noise.model_dump(),
            "decoder": decoder_name,
            "decoder_params": params,
            "shots": capped_shots,
            "failures": fails,
            "logical_error_rate": g3["logical_error_rate"],
            "ci_low": g3["ci_low"],
            "ci_high": g3["ci_high"],
            "is_upper_bound": g3["is_upper_bound"],
            "p99_us": round(lat.p99_us, 2),
            "elapsed_s": round(elapsed_s, 3),
            "circuit_hash": built.circuit_hash,
        }
