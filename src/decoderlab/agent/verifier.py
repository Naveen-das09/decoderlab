"""Deterministic Citation Verifier asserting 100% grounding of agent reports in tool outputs."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CitationVerificationResult(BaseModel):
    """Result of verifying every cited run_id, profile_id, flip_id, and shot_id against traces."""

    passed: bool
    checked_citations: int
    ungrounded_citations: list[str] = Field(default_factory=list)
    detail: str


def _collect_valid_ids(tool_trace: list[dict[str, Any]]) -> dict[str, set[str]]:
    valid: dict[str, set[str]] = {
        "run_id": set(),
        "profile_id": set(),
        "flip_id": set(),
        "shot_id": set(),
    }

    def _walk(obj: Any) -> None:
        if isinstance(obj, dict):
            for key in ("run_id", "profile_id", "flip_id", "shot_id"):
                if key in obj and obj[key] is not None:
                    valid[key].add(str(obj[key]))
            if "sample_shot_ids" in obj and isinstance(obj["sample_shot_ids"], list):
                for sid in obj["sample_shot_ids"]:
                    valid["shot_id"].add(str(sid))
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)

    for step in tool_trace:
        _walk(step.get("output"))
    return valid


def verify_report_citations(
    findings: list[dict[str, Any]],
    tool_trace: list[dict[str, Any]],
) -> CitationVerificationResult:
    """Verify every cited ID across findings appears verbatim in recorded tool outputs."""
    valid_ids = _collect_valid_ids(tool_trace)
    checked = 0
    ungrounded: list[str] = []

    for finding in findings:
        citations = finding.get("citations", [])
        for cite in citations:
            checked += 1
            ctype = str(cite.get("type", ""))
            cid = str(cite.get("id", ""))
            if ctype not in valid_ids or cid not in valid_ids[ctype]:
                ungrounded.append(f"{ctype}:{cid}")

    passed = len(ungrounded) == 0
    detail = (
        f"VERIFIED: {checked}/{checked} citations grounded in deterministic tool outputs"
        if passed
        else f"FAILED: {len(ungrounded)} ungrounded citation(s): {', '.join(ungrounded)}"
    )
    return CitationVerificationResult(
        passed=passed,
        checked_citations=checked,
        ungrounded_citations=ungrounded,
        detail=detail,
    )
