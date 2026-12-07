"""Reproducible self-contained ZIP experiment bundle exporter with SHA-256 verification."""

from __future__ import annotations

import hashlib
import json
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from decoderlab import __version__
from decoderlab.codes.registry import code_config_label
from decoderlab.schemas import RunRecord
from decoderlab.store.catalog import RunStore
from decoderlab.validation.gates import run_gate_g2


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _format_latex_table(runs: list[RunRecord]) -> str:
    lines = [
        r"\begin{tabular}{lllrccc}",
        r"\hline",
        r"Run ID & Code & Decoder & $p$ & Basis & Block LER (95\% CI) & $p_{99}$ ($\mu$s) \\",
        r"\hline",
    ]
    for r in runs:
        code_lbl = code_config_label(r.code_config)
        if r.is_upper_bound and r.upper_bound is not None:
            ler_str = f"$< {r.upper_bound:.2e}$"
        else:
            ler_str = f"{r.logical_error_rate:.3e} [{r.ci_low:.2e}, {r.ci_high:.2e}]"
        lines.append(
            f"{r.run_id} & {code_lbl} & {r.decoder_config.name} & {r.noise_config.p:.4g} & "
            f"{r.basis} & {ler_str} & {r.latency.p99_us:.1f} \\\\"
        )
    lines.extend([r"\hline", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def _build_reproduce_script(suite_label: str) -> str:
    return f'''"""Standalone reproduction script for DecoderLab bundle ({suite_label})."""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    payload = json.loads(Path("results.json").read_text(encoding="utf-8"))
    runs = payload["runs"]
    if not runs:
        print("No runs found in results.json.")
        return

    grouped = defaultdict(list)
    for r in runs:
        cfg = r["code_config"]
        code = cfg.get("preset") or cfg.get("params", {{}}).get("name") or cfg["family"]
        prec = r["decoder_config"].get("params", {{}}).get("precision", "classical")
        key = f"{{code}} · {{r['decoder_config']['name']}} ({{prec}})"
        is_ub = bool(r.get("is_upper_bound")) and r.get("upper_bound") is not None
        y = r["upper_bound"] if is_ub else max(r["logical_error_rate"], 1e-5)
        grouped[key].append((r["noise_config"]["p"], y, is_ub))

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=180)
    for label, pts in sorted(grouped.items()):
        pts.sort(key=lambda t: t[0])
        xs = [t[0] for t in pts]
        ys = [t[1] for t in pts]
        ax.plot(xs, ys, marker="o", linewidth=1.8, label=label)

    ax.set_yscale("log")
    ax.set_xlabel("Physical error probability p")
    ax.set_ylabel("Block Logical Failure Probability (pL)")
    ax.set_title("DecoderLab Reproducible Benchmark ({suite_label})")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = Path("block_ler_reproduced.png")
    fig.savefig(out)
    print(f"Saved {{out}} from {{len(runs)}} validated run(s).")


if __name__ == "__main__":
    main()
'''


def export_reproducible_bundle(
    store: RunStore,
    out_zip: Path | str,
    *,
    suite_id: str | None = None,
    models_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Package runs, custom codes, shot reservoirs, ONNX models, LaTeX, and SHA-256 manifest.

    Returns the bundle_manifest dictionary written into the archive.
    """
    out_path = Path(out_zip)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runs = store.list_runs(suite_id=suite_id)
    profiles = store.list_latency_profiles(suite_id=suite_id)
    flips = store.list_quant_flips(suite_id=suite_id)
    manifests = store.list_model_manifests()
    traces = store.list_agent_traces(suite_id=suite_id)
    custom_codes = store.list_custom_codes()
    g2 = run_gate_g2(runs)

    suite_label = suite_id or "all_suites"
    resolved_models_dir = (
        Path(models_dir) if models_dir is not None else store.db_path.parent / "models"
    )

    checksums: dict[str, str] = {}

    def _add_bytes(zf: zipfile.ZipFile, arcname: str, data: bytes) -> None:
        zf.writestr(arcname, data)
        checksums[arcname] = _sha256_bytes(data)

    def _add_file(zf: zipfile.ZipFile, arcname: str, src: Path) -> None:
        data = src.read_bytes()
        _add_bytes(zf, arcname, data)

    with tempfile.TemporaryDirectory() as tmp_dir:
        # Build a clean, self-contained catalog.db scoped to the requested suite
        staged_db = Path(tmp_dir) / "catalog.db"
        staged_store = RunStore(staged_db)
        for cc in custom_codes:
            staged_store.save_custom_code(cc)
        for r in runs:
            staged_store.save_run(r)
        for p in profiles:
            staged_store.save_latency_profile(p)
        for fl in flips:
            staged_store.save_quant_flip(fl)
        for mf in manifests:
            staged_store.save_model_manifest(mf)
        for tr in traces:
            staged_store.save_agent_trace(
                str(tr.get("trace_id", "")),
                str(tr.get("suite_id", suite_label)),
                str(tr.get("created_at", datetime.now(UTC).isoformat())),
                tr,
            )

        with zipfile.ZipFile(out_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            # 1. Clean scoped SQLite catalog
            _add_file(zf, "catalog.db", staged_db)

            # 2. Shot reservoir Parquet files for included runs
            shot_files_included = 0
            for r in runs:
                src_shots = store.artifacts_dir / r.run_id / "shots.parquet"
                if src_shots.exists():
                    _add_file(zf, f"artifacts/{r.run_id}/shots.parquet", src_shots)
                    shot_files_included += 1

            # 3. ONNX models & manifests if present on disk
            models_included = 0
            if resolved_models_dir.exists():
                for mf_file in sorted(resolved_models_dir.glob("*")):
                    if mf_file.is_file() and mf_file.suffix in (".onnx", ".json"):
                        _add_file(zf, f"models/{mf_file.name}", mf_file)
                        if mf_file.suffix == ".onnx":
                            models_included += 1

            # 4. Structured JSON & custom codes
            results_payload = {
                "decoderlab_version": __version__,
                "suite_id": suite_label,
                "exported_at": datetime.now(UTC).isoformat(),
                "gate_g2": g2.model_dump(mode="json"),
                "runs": [r.model_dump(mode="json") for r in runs],
                "latency_profiles": [p.model_dump(mode="json") for p in profiles],
                "quant_flips": [f.model_dump(mode="json") for f in flips],
                "agent_traces": traces,
            }
            _add_bytes(
                zf,
                "results.json",
                json.dumps(results_payload, indent=2).encode("utf-8"),
            )
            _add_bytes(
                zf,
                "custom_codes.json",
                json.dumps([c.model_dump(mode="json") for c in custom_codes], indent=2).encode(
                    "utf-8"
                ),
            )

            # 5. Publication LaTeX table & standalone matplotlib regeneration script
            _add_bytes(zf, "table.tex", _format_latex_table(runs).encode("utf-8"))
            _add_bytes(
                zf,
                "reproduce.py",
                _build_reproduce_script(suite_label).encode("utf-8"),
            )

            # 6. Human-readable reproduction README
            g2_status = "PASS" if g2.passed else "WARN"
            readme = (
                f"# DecoderLab Reproducible Experiment Bundle ({suite_label})\n\n"
                f"- **DecoderLab Version:** {__version__}\n"
                f"- **Exported At (UTC):** {datetime.now(UTC).isoformat()}\n"
                f"- **Contents:** {len(runs)} run(s), {len(custom_codes)} custom code(s), "
                f"{len(profiles)} latency profile(s), {len(flips)} quant flip record(s), "
                f"{models_included} ONNX model(s), {shot_files_included} shot reservoir(s)\n"
                f"- **Gate G2 (Matched Protocol):** {g2_status} — {g2.detail}\n\n"
                "## How to Reproduce\n\n"
                "1. Inspect plots & interactive debugger locally:\n"
                "   ```bash\n"
                "   decoderlab serve --db catalog.db\n"
                "   ```\n"
                "2. Regenerate the Block LER figure without installing DecoderLab:\n"
                "   ```bash\n"
                "   python reproduce.py\n"
                "   ```\n"
                "3. Verify integrity against `bundle_manifest.json` SHA-256 checksums.\n"
            )
            _add_bytes(zf, "README_BUNDLE.md", readme.encode("utf-8"))

            # 7. Bundle manifest with SHA-256 checksums of all included files
            bundle_manifest = {
                "format": "decoderlab_reproducible_bundle_v1",
                "decoderlab_version": __version__,
                "suite_id": suite_label,
                "exported_at": datetime.now(UTC).isoformat(),
                "counts": {
                    "runs": len(runs),
                    "custom_codes": len(custom_codes),
                    "latency_profiles": len(profiles),
                    "quant_flips": len(flips),
                    "agent_traces": len(traces),
                    "onnx_models": models_included,
                    "shot_reservoirs": shot_files_included,
                },
                "gate_g2": g2.model_dump(mode="json"),
                "sha256": checksums,
            }
            zf.writestr(
                "bundle_manifest.json",
                json.dumps(bundle_manifest, indent=2).encode("utf-8"),
            )

    return bundle_manifest
