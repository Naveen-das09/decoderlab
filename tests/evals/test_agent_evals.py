"""Offline Agent Eval Suite: tool selection, grounding, caps, and hallucination checks."""

from __future__ import annotations

from pathlib import Path

from decoderlab.agent.diagnosis import DiagnosisAgent
from decoderlab.agent.tools import MAX_COUNTERFACTUAL_SHOTS, DecoderLabTools
from decoderlab.agent.verifier import verify_report_citations
from decoderlab.schemas import (
    CodeConfig,
    LatencyProfileRecord,
    LatencySummary,
    NoiseConfig,
    QuantFlipRecord,
)
from decoderlab.store.catalog import RunStore


def _plant_backlog_and_quant_fixture(db_path: Path) -> RunStore:
    """Create a deterministic fixture with a planted 100us budget violation & INT8 regression."""
    store = RunStore(db_path)
    bb72 = CodeConfig(family="bb", preset="bb72")
    store.save_latency_profile(
        LatencyProfileRecord(
            profile_id="prof_slow_fp32",
            suite_id="eval_suite",
            code_config=bb72,
            decoder_name="equivariant_mpnn",
            precision="fp32",
            runtime="onnx_cpu_fp32",
            hardware_spec="cpu-eval",
            batch_size=1,
            latency=LatencySummary(mean_us=140.0, p50_us=138.0, p95_us=160.0, p99_us=180.0),
            throughput_shots_per_sec=7142.0,
            model_size_kb=285.0,
            backlog_ratios={"superconducting": 180.0, "trapped_ion": 1.8, "neutral_atom": 0.18},
        )
    )
    store.save_latency_profile(
        LatencyProfileRecord(
            profile_id="prof_fast_triton",
            suite_id="eval_suite",
            code_config=bb72,
            decoder_name="equivariant_mpnn",
            precision="fp16",
            runtime="triton_fp16_cudagraph",
            hardware_spec="gpu-eval",
            batch_size=1,
            latency=LatencySummary(mean_us=22.0, p50_us=21.0, p95_us=28.0, p99_us=34.0),
            throughput_shots_per_sec=45454.0,
            model_size_kb=142.0,
            backlog_ratios={"superconducting": 34.0, "trapped_ion": 0.34, "neutral_atom": 0.034},
        )
    )
    store.save_quant_flip(
        QuantFlipRecord(
            flip_id="flip_planted_01",
            suite_id="eval_suite",
            code_config=bb72,
            noise_config=NoiseConfig(noise_type="depolarizing", p=0.04),
            basis="Z",
            fp32_model_id="bb72_fp32",
            quant_model_id="bb72_int8_ptq",
            quant_mode="int8_ptq",
            num_shots=500,
            fp32_ler=0.040,
            quant_ler=0.092,
            delta_ler=0.052,
            compression_ratio=2.12,
            fp32_pass_quant_fail=28,
            fp32_fail_quant_pass=2,
            mean_posterior_drift=0.014,
            max_posterior_drift=0.22,
            sample_flip_shots=[],
        )
    )
    return store


def test_agent_eval_detects_planted_backlog_violation_and_quant_regression(tmp_path: Path) -> None:
    store = _plant_backlog_and_quant_fixture(tmp_path / "eval.db")
    tools = DecoderLabTools(store)
    agent = DiagnosisAgent(tools, max_steps=8)

    report = agent.run_diagnosis(
        suite_id="eval_suite",
        code_preset="bb72",
        qpu_deadline_us=100.0,
        provider="deterministic",
        counterfactual_shots=60,
    )

    # 1. Step budget obeyed (<= 8 tool calls)
    assert 1 <= len(report.tool_trace) <= 8
    # 2. 100% citation grounding verified
    assert report.citation_verification.passed is True
    assert report.citation_verification.checked_citations >= 3
    # 3. Planted slow FP32 violation, fast Triton pass, and INT8 regression all identified
    cited_ids = {c.id for f in report.findings for c in f.citations}
    assert "prof_slow_fp32" in cited_ids
    assert "prof_fast_triton" in cited_ids
    assert "flip_planted_01" in cited_ids
    assert any(f.severity == "warning" and "INT8" in f.title for f in report.findings)


def test_agent_eval_enforces_hard_counterfactual_shot_cap(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "cap.db")
    tools = DecoderLabTools(store)
    out = tools.run_counterfactual_eval(
        code_preset="surface_d3",
        decoder_name="mwpm",
        max_shots=50_000,  # exceeds MAX_COUNTERFACTUAL_SHOTS
        seed=1,
    )
    assert out["shots"] == MAX_COUNTERFACTUAL_SHOTS
    assert out["policy_check"]["enforced_limits"]["executed_shots"] == MAX_COUNTERFACTUAL_SHOTS


def test_citation_verifier_rejects_hallucinated_ids() -> None:
    fake_findings = [
        {
            "title": "Hallucinated claim",
            "citations": [{"type": "run_id", "id": "nonexistent_run_999"}],
        }
    ]
    trace = [{"tool_name": "list_runs", "output": {"runs": [{"run_id": "real_run_001"}]}}]
    res = verify_report_citations(fake_findings, trace)
    assert res.passed is False
    assert "run_id:nonexistent_run_999" in res.ungrounded_citations
