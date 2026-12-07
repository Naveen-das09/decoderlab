# Contributing to DecoderLab

Thank you for contributing to **DecoderLab**! DecoderLab is licensed under **Apache-2.0** and designed around clean plugin boundaries so QEC researchers and ML-systems engineers can extend codes, decoders, and runtimes without touching core plumbing.

## Local Development Setup

```bash
uv sync --extra dev --extra train --extra serve
cd web && npm install && npm run build && cd ..
uv run pytest -v
```

## Adding a New Algebraic Code Family

1. Subclass `CodeFamily` in `src/decoderlab/codes/` and return a `CodeInstance` via `finalize_css_code(...)`.
2. Provide exact binary matrices $(H_X, H_Z)$, Tanner edge orbit IDs, and automorphism generators.
3. Verify Gate **G0** (`run_gate_g0(code)`) and Gate **G1** (`run_gate_g1(code, noiseless_circuit)`) in `tests/test_codes.py`.

## Adding a Custom Decoder Plugin

1. Subclass `Decoder` in `src/decoderlab/decoders/` (or register externally via `decoderlab.decoders.register_decoder("my_decoder", factory)`).
2. Declare honest `DecoderCapabilities` (`supported_families`, `supports_erasure`, `outputs_physical_correction`, `supports_spacetime`).
3. Raise `UnsupportedDecoderError` cleanly on incompatible codes/modes rather than failing silently.

## Quality Checklist Before Opening a PR

- `uv run ruff check src tests scripts`
- `uv run mypy src/decoderlab`
- `uv run pytest -v` (includes `G0–G5` invariants and `tests/evals/`)
- `cd web && npm run typecheck && npm test && npm run build`
