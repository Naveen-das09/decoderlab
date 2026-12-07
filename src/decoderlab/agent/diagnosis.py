"""Stateless Deployment-Budget & Precision Diagnosis Agent (deterministic + BYOK LLM modes)."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from decoderlab.agent.tools import DecoderLabTools
from decoderlab.agent.verifier import CitationVerificationResult, verify_report_citations

MAX_AGENT_STEPS = 8


class ToolTraceStep(BaseModel):
    """Single auditable step inside an agent execution trace."""

    step_index: int
    tool_name: str
    arguments: dict[str, Any]
    output: dict[str, Any]
    duration_ms: float
    policy_status: Literal["allowed", "capped", "blocked"] = "allowed"


class CitationRef(BaseModel):
    """Typed citation referencing an exact artifact returned by a tool call."""

    type: Literal["run_id", "profile_id", "flip_id", "shot_id"]
    id: str
    label: str = ""


class DiagnosisFinding(BaseModel):
    """Grounded technical finding backed by explicit tool citations."""

    title: str
    severity: Literal["info", "warning", "critical"]
    evidence: str
    citations: list[CitationRef] = Field(default_factory=list)


class DiagnosisReport(BaseModel):
    """Structured, citation-verified output from DecoderLab's Deployment-Budget Diagnosis Agent."""

    trace_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    suite_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    goal: str
    code_preset: str
    qpu_deadline_us: float
    provider: str
    summary: str
    findings: list[DiagnosisFinding] = Field(default_factory=list)
    counterfactual_verifications: list[dict[str, Any]] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    tool_trace: list[ToolTraceStep] = Field(default_factory=list)
    citation_verification: CitationVerificationResult


class DiagnosisAgent:
    """Stateless bounded tool-calling agent (max 8 steps) over DecoderLab's 5 typed tools."""

    def __init__(self, tools: DecoderLabTools, *, max_steps: int = MAX_AGENT_STEPS) -> None:
        self.tools = tools
        self.max_steps = min(max(1, max_steps), MAX_AGENT_STEPS)

    def _call_tool(
        self,
        trace: list[ToolTraceStep],
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        if len(trace) >= self.max_steps:
            raise RuntimeError(f"Agent exceeded hard step budget ({self.max_steps} steps)")

        t0 = time.perf_counter()
        fn = getattr(self.tools, tool_name)
        output: dict[str, Any] = fn(**arguments)
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        policy_status: Literal["allowed", "capped", "blocked"] = "allowed"
        if "policy_check" in output:
            limits = output["policy_check"].get("enforced_limits", {})
            if limits.get("requested_shots", 0) > limits.get("executed_shots", 0):
                policy_status = "capped"

        trace.append(
            ToolTraceStep(
                step_index=len(trace) + 1,
                tool_name=tool_name,
                arguments=arguments,
                output=output,
                duration_ms=dur_ms,
                policy_status=policy_status,
            )
        )
        return output

    def run_diagnosis(
        self,
        *,
        suite_id: str,
        code_preset: str = "bb72",
        qpu_deadline_us: float = 100.0,
        goal: str | None = None,
        provider: Literal["deterministic", "openai", "anthropic", "gemini"] = "deterministic",
        api_key: str | None = None,
        counterfactual_shots: int = 200,
    ) -> DiagnosisReport:
        """Execute a bounded, auditable diagnosis workflow and verify all citations."""
        goal_text = goal or (
            f"Evaluate whether quantized equivariant_mpnn or classical decoders on {code_preset} "
            f"meet the {qpu_deadline_us:.0f} us QPU cycle budget and diagnose quantization flips."
        )
        trace: list[ToolTraceStep] = []

        # Step 1: Discover runs for this suite
        runs_out = self._call_tool(trace, "list_runs", {"suite_id": suite_id, "limit": 100})

        # Step 2: Compare precision, compression, and QPU latency backlog
        cmp_out = self._call_tool(
            trace,
            "compare_precision_and_latency",
            {
                "suite_id": suite_id,
                "code_preset": code_preset,
                "qpu_deadline_us": qpu_deadline_us,
            },
        )

        # Step 3: Slice quantization flips across the suite
        flip_out = self._call_tool(
            trace,
            "slice_failures_and_quant_flips",
            {"suite_id": suite_id, "group_by": "quant_flips"},
        )

        # Step 4: Slice failure weights on highest-error run and inspect a real failed shot
        matching_runs = [r for r in runs_out["runs"] if r["code"] == code_preset]
        inspected_shot: dict[str, Any] | None = None
        target_run_id: str | None = None
        if matching_runs:
            target_run = max(matching_runs, key=lambda r: r["logical_error_rate"])
            target_run_id = str(target_run["run_id"])
            slice_out = self._call_tool(
                trace,
                "slice_failures_and_quant_flips",
                {"run_id": target_run_id, "group_by": "error_weight"},
            )
            sample_sid: int | None = None
            for b in slice_out.get("slices", {}).values():
                if b.get("sample_shot_ids"):
                    sample_sid = int(b["sample_shot_ids"][0])
                    break
            if sample_sid is not None:
                inspected_shot = self._call_tool(
                    trace,
                    "inspect_shot",
                    {"run_id": target_run_id, "shot_id": sample_sid},
                )

        # Step 5: Bounded counterfactual verification (BP+OSD higher max_iter)
        cf_out = self._call_tool(
            trace,
            "run_counterfactual_eval",
            {
                "code_preset": code_preset,
                "noise_type": "depolarizing",
                "p": 0.04,
                "decoder_name": "bposd",
                "decoder_params": {"max_iter": 60, "osd_order": 0},
                "max_shots": counterfactual_shots,
                "seed": 42,
            },
        )

        # Assemble grounded findings from the verified tool outputs
        findings: list[DiagnosisFinding] = []
        profiles = cmp_out.get("latency_profiles", [])
        passing_profs = [p for p in profiles if p["meets_deadline"]]
        violating_profs = [p for p in profiles if not p["meets_deadline"]]

        if passing_profs:
            fastest = min(passing_profs, key=lambda p: p["p99_us"])
            findings.append(
                DiagnosisFinding(
                    title=(
                        f"{fastest['decoder']} ({fastest['precision']}) meets "
                        f"{qpu_deadline_us:.0f} µs deadline"
                    ),
                    severity="info",
                    evidence=(
                        f"Measured batch-1 p99 = {fastest['p99_us']} µs "
                        f"(backlog ratio {fastest['deadline_ratio']}x <= 1.0x) on {code_preset}."
                    ),
                    citations=[
                        CitationRef(
                            type="profile_id",
                            id=str(fastest["profile_id"]),
                            label=f"{fastest['decoder']}:{fastest['precision']}",
                        )
                    ],
                )
            )

        if violating_profs:
            worst = max(violating_profs, key=lambda p: p["p99_us"])
            findings.append(
                DiagnosisFinding(
                    title=(
                        f"{worst['decoder']} ({worst['precision']}) violates "
                        f"{qpu_deadline_us:.0f} µs budget"
                    ),
                    severity="warning" if passing_profs else "critical",
                    evidence=(
                        f"Measured batch-1 p99 = {worst['p99_us']} µs "
                        f"(backlog ratio {worst['deadline_ratio']}x > 1.0x). "
                        "Use CUDA-Graph Triton FP16 on GPU or INT8-QAT ONNX to recover headroom."
                    ),
                    citations=[
                        CitationRef(
                            type="profile_id",
                            id=str(worst["profile_id"]),
                            label=f"{worst['decoder']}:{worst['precision']}",
                        )
                    ],
                )
            )

        q_comps = cmp_out.get("quantization_comparisons", [])
        for qc in q_comps:
            sev: Literal["info", "warning", "critical"] = (
                "warning" if qc["delta_ler"] > 0.02 else "info"
            )
            findings.append(
                DiagnosisFinding(
                    title=(
                        f"INT8 ({qc['quant_mode']}) achieves "
                        f"{qc['compression_ratio']:.2f}x compression"
                    ),
                    severity=sev,
                    evidence=(
                        f"FP32 LER={qc['fp32_ler']:.4f} -> Quant LER={qc['quant_ler']:.4f} "
                        f"(ΔLER={qc['delta_ler']:+.4f}, {qc['fp32_pass_quant_fail']} flips, "
                        f"mean posterior drift={qc['mean_posterior_drift']:.5f})."
                    ),
                    citations=[
                        CitationRef(
                            type="flip_id",
                            id=str(qc["flip_id"]),
                            label=f"{qc['code']}:{qc['quant_mode']}",
                        )
                    ],
                )
            )

        if inspected_shot and target_run_id and "shot" in inspected_shot:
            sh = inspected_shot["shot"]
            findings.append(
                DiagnosisFinding(
                    title=(
                        f"Representative failed shot #{sh['shot_id']} isolated "
                        "for visual debugging"
                    ),
                    severity="info",
                    evidence=(
                        f"Run {target_run_id} failed on shot #{sh['shot_id']} "
                        f"(mode={sh['mode']}, latency={sh['latency_us']:.1f} µs)."
                    ),
                    citations=[
                        CitationRef(type="run_id", id=target_run_id, label=code_preset),
                        CitationRef(
                            type="shot_id", id=str(sh["shot_id"]), label=f"shot #{sh['shot_id']}"
                        ),
                    ],
                )
            )

        recommendations = [
            (
                f"Deploy INT8-QAT ONNX for CPU-hosted {code_preset} decoding to cut model "
                "footprint while monitoring posterior drift."
            ),
            (
                f"For sub-{qpu_deadline_us:.0f} µs batch-1 QPU budgets, capture the FP16 Triton "
                "orbit-MPNN kernel in a CUDA Graph on GPU."
            ),
            (
                f"Counterfactual check (BP+OSD max_iter=60, p=0.04, {cf_out['shots']} shots) "
                f"yielded LER={cf_out['logical_error_rate']:.4f} at p99={cf_out['p99_us']} µs."
            ),
        ]

        summary = (
            f"Audited {len(profiles)} batch-1 latency profile(s) and {len(q_comps)} quantization "
            f"comparison(s) for {code_preset} against a {qpu_deadline_us:.0f} µs QPU deadline: "
            f"{len(passing_profs)}/{len(profiles)} runtime(s) meet the deadline without backlog."
        )

        # Optional BYOK LLM narrative synthesis (never stores api_key)
        if provider != "deterministic" and api_key:
            summary = self._optional_byok_summary(
                provider=provider,
                api_key=api_key,
                goal=goal_text,
                structured_context={
                    "summary": summary,
                    "findings": [f.model_dump() for f in findings],
                    "counterfactual": cf_out,
                    "flip_slice_count": len(flip_out.get("records", [])),
                },
                fallback=summary,
            )

        citation_check = verify_report_citations(
            [f.model_dump() for f in findings],
            [s.model_dump() for s in trace],
        )

        return DiagnosisReport(
            suite_id=suite_id,
            goal=goal_text,
            code_preset=code_preset,
            qpu_deadline_us=qpu_deadline_us,
            provider=provider,
            summary=summary,
            findings=findings,
            counterfactual_verifications=[cf_out],
            recommendations=recommendations,
            tool_trace=trace,
            citation_verification=citation_check,
        )

    @staticmethod
    def _optional_byok_summary(
        *,
        provider: Literal["openai", "anthropic", "gemini"],
        api_key: str,
        goal: str,
        structured_context: dict[str, Any],
        fallback: str,
    ) -> str:
        """Optionally synthesize an executive summary using a caller-supplied BYOK key."""
        import urllib.request

        prompt = (
            "Summarize these verified QEC decoder latency & quantization findings in 2 crisp "
            "technical sentences using ONLY numbers present in the JSON:\n"
            f"Goal: {goal}\nData: {json.dumps(structured_context)}"
        )
        try:
            if provider == "openai":
                req = urllib.request.Request(
                    "https://api.openai.com/v1/chat/completions",
                    data=json.dumps(
                        {
                            "model": "gpt-4o-mini",
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 160,
                        }
                    ).encode("utf-8"),
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    return str(body["choices"][0]["message"]["content"]).strip()
            if provider == "gemini":
                url = (
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"gemini-2.0-flash:generateContent?key={api_key}"
                )
                req = urllib.request.Request(
                    url,
                    data=json.dumps({"contents": [{"parts": [{"text": prompt}]}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    return str(body["candidates"][0]["content"]["parts"][0]["text"]).strip()
            if provider == "anthropic":
                req = urllib.request.Request(
                    "https://api.anthropic.com/v1/messages",
                    data=json.dumps(
                        {
                            "model": "claude-3-5-haiku-latest",
                            "max_tokens": 160,
                            "messages": [{"role": "user", "content": prompt}],
                        }
                    ).encode("utf-8"),
                    headers={
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                    return str(body["content"][0]["text"]).strip()
        except Exception:
            return fallback
        return fallback
