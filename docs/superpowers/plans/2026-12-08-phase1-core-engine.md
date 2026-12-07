# DecoderLab Phase 1 — Algebraic Core Engine, Datasets, Classical Decoders & Store Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify Phase 1 of DecoderLab—an installable Apache-2.0 Python package providing Algebraic Quantum Code construction (`Surface`, `HGP`, `BB-18`, `BB-72`) with exact automorphism orbit extraction, 4 noisy Stim dataset generators (including dual-basis $Z$-bias), classical decoders (`mwpm`, `bposd`, `bplsd`), Scientific Validation Gates (`G0–G3`), a reproducible SQLite + Parquet run store, and the core CLI (`code inspect`, `run`, `compare`).

**Architecture:** DecoderLab sits one clean layer above `stim`, `pymatching`, and `ldpc`. Every algebraic code implements `CodeFamily` and produces an immutable `CodeInstance` containing verified $(H_X, H_Z, L_X, L_Z)$, Tanner graph edges, 2D coordinates, and analytical automorphism symmetry orbits. Typed Pydantic v2 configs drive deterministic Stim circuit/dataset generation, standardized `Decoder` plugin execution, `G0–G3` validation gates, and single-file SQLite + Parquet persistence consumed identically by the CLI and downstream Phases 2–4.

**Tech Stack:** Python 3.11+, `uv`, `stim`, `pymatching`, `ldpc`, `numpy`, `scipy`, `pyarrow`, `sqlite3`, `pydantic` v2, `pyyaml`, `typer`, `rich`, `pytest`, `ruff`, `mypy`.

**Spec:** [docs/superpowers/specs/2026-12-07-decoderlab-design.md](../specs/2026-12-07-decoderlab-design.md) *(Phase 1 of 5; Phases 2–5 will each have their own focused plan once Phase 1 passes full verification.)*

## Global Constraints

- **Python & Packaging:** Python `>=3.11`, managed via `uv` and PEP 621 `pyproject.toml`, licensed `Apache-2.0`.
- **Zero PyTorch/CUDA in Core:** Core dependencies MUST NOT import or depend on `torch`, `triton`, or `onnxruntime-gpu` (kept strictly in optional `[train]` / `[gpu]` extras in Phase 2).
- **Strict Typing & Linting:** All public interfaces use `Pydantic` v2 models or typed dataclasses; `ruff check` and `mypy src/decoderlab` must pass cleanly.
- **TDD Discipline:** Every feature and mathematical invariant starts with a failing `pytest` test, watched fail (RED), then minimal code to pass (GREEN), then full suite verification before commit.
- **Scientific Integrity (`G0–G3`):** Block logical failure probability (any logical bit wrong per shot), exact Wilson 95% confidence intervals, explicit zero-failure upper-bound markers (never `LER = 0` on log scales), and mandatory dual $X$/$Z$ basis execution for $Z$-biased sweeps unless explicitly overridden.
- **Reproducibility:** Every `RunRecord` records SHA-256 `circuit_hash`, `dem_hash`, `rng_seed`, `stim_version`, `git_sha`, and exact serialized configs.

## Review Focus

1. **Invalid algebraic user inputs** (non-commuting CSS matrices $H_X H_Z^T \neq 0 \pmod 2$, non-binary entries, or degenerate polynomials producing $k = 0$ logical qubits) → must raise structured `CodeAlgebraError` / `GateG0Error` with clear diagnostics, never silently return an invalid code. *(Pinned in Tasks 1 & 2.)*
2. **Zero-failure ($k = 0$) and all-failure ($k = N$) sweep statistics** → Wilson 95% CI must stay strictly within $[0, 1]$ with no `NaN`/`ZeroDivisionError`, and $k = 0$ must emit `is_upper_bound = True` with a finite positive `upper_bound` ($3/N$ rule or Wilson upper bound) so downstream log-axis plots never crash on `log(0)`. *(Pinned in Task 5.)*
3. **Incompatible decoder-code pairing** (`mwpm` invoked on non-decomposable qLDPC codes `hgp` or `bb`) → `decoder.supports(code)` returns `False` and `decode_batch` / `prepare` raises typed `UnsupportedDecoderError`, never an unhandled `pymatching` hyperedge crash. *(Pinned in Task 4.)*
4. **Single-basis $Z$-biased noise trap** (requesting `noise_type="z_biased"` with `eta != 1.0` and only `basis="Z"`) → `run_experiment_recipe` automatically expands to paired `X` and `Z` runs plus combined CSS $p_L = 1 - (1 - p_{L,X})(1 - p_{L,Z})$ unless `allow_single_basis=True` is explicitly set. *(Pinned in Tasks 3 & 6.)*
5. **Re-running identical recipes / deterministic storage** → identical `(code, noise, simulation_mode, basis, rounds)` always yields identical SHA-256 `circuit_hash`, and storing multiple runs into the same SQLite + Parquet directory never overwrites or corrupts prior Parquet shot reservoirs. *(Pinned in Tasks 3 & 6.)*

---

## File Structure

- `pyproject.toml`, `LICENSE`, `.gitignore` — Apache-2.0 package metadata, core deps, CLI entry point (`decoderlab = "decoderlab.cli:app"`), pytest/ruff/mypy config.
- `src/decoderlab/__init__.py` — Package version and top-level exports.
- `src/decoderlab/schemas.py` — Pydantic v2 data contracts (`CodeConfig`, `NoiseConfig`, `DecoderConfig`, `ExperimentRecipe`, `RunRecord`, `ShotReservoirEntry`, `GateResult`).
- `src/decoderlab/codes/gf2.py` — Pure NumPy GF(2) linear algebra (`gf2_rank`, `gf2_rref`, `gf2_nullspace`, `verify_css_commutation`, `compute_css_logicals`).
- `src/decoderlab/codes/base.py` — `CodeInstance`, `TannerGraph`, `CodeFamily` ABC, `CodeAlgebraError`.
- `src/decoderlab/codes/surface.py` — `RotatedSurfaceCode` ($d \in \{3,5,7,9,11\}$, code-capacity + Stim circuit-level, 4-orientation bulk/boundary edge orbits).
- `src/decoderlab/codes/hgp.py` — `HypergraphProductCode` (Kronecker construction from classical binary seeds, `HGP-25` & `HGP-58` presets, product-block orbits).
- `src/decoderlab/codes/bb.py` — `BivariateBicycleCode` (polynomial group algebra over $\mathbb{Z}_l \times \mathbb{Z}_m$, `BB-18` `[[18,4,4]]` & `BB-72` `[[72,12,6]]`, exact analytical 6-monomial $\mathbb{Z}_l \times \mathbb{Z}_m$ translation orbits).
- `src/decoderlab/codes/registry.py` — `build_code(config: CodeConfig) -> CodeInstance` and preset catalog.
- `src/decoderlab/noise/circuits.py` — `build_stim_circuit(...)`, `compute_circuit_hashes(...)`, 4 noise models (`depolarizing`, `z_biased`, `erasure`, `crosstalk`), dual-basis expansion helper.
- `src/decoderlab/noise/dataset.py` — `sample_dataset(...)` producing deterministic Parquet shards (`syndromes`, `errors`, `observables`, `channel_llrs`, `erasure_masks`, `split_id`).
- `src/decoderlab/decoders/base.py` — `Decoder` ABC, `DecoderCapabilities`, `DecodeResult`, `UnsupportedDecoderError`.
- `src/decoderlab/decoders/mwpm.py` — `MWPMDecoder` (`pymatching`, `erasure_aware: bool`).
- `src/decoderlab/decoders/bposd.py` — `BPOSDDecoder` & `BPLSDDecoder` (`ldpc`, emitting `bp_converged`, `bp_iterations`).
- `src/decoderlab/decoders/registry.py` — `build_decoder(config: DecoderConfig) -> Decoder`.
- `src/decoderlab/validation/stats.py` — `wilson_ci`, `zero_failure_upper_bound`, `combined_css_ler`, latency percentile summary.
- `src/decoderlab/validation/gates.py` — `run_gate_g0`, `run_gate_g1`, `run_gate_g2`, `run_gate_g3`.
- `src/decoderlab/store/catalog.py` — `RunStore` (SQLite catalog + Parquet dual-mode shot reservoir).
- `src/decoderlab/runner/sweep.py` — `run_experiment_recipe(recipe, store)` end-to-end sweep runner.
- `src/decoderlab/cli.py` — `typer` + `rich` CLI (`code inspect`, `run`, `compare`).
- `recipes/surface_d3_quickstart.yaml`, `recipes/bb18_code_capacity.yaml` — Ready-to-run YAML recipes.

---

### Task 1: Project Scaffolding, Core Pydantic Schemas & GF(2) Linear Algebra

**Files:**
- Create: `pyproject.toml`, `LICENSE`, `.gitignore`
- Create: `src/decoderlab/__init__.py`
- Create: `src/decoderlab/schemas.py`
- Create: `src/decoderlab/codes/__init__.py`, `src/decoderlab/codes/gf2.py`
- Test: `tests/test_gf2_and_schemas.py`

**Interfaces:**
- Consumes: none (foundation task).
- Produces:
  - `src/decoderlab/schemas.py`: `SimulationMode = Literal["code_capacity", "phenomenological", "circuit_level"]`, `Basis = Literal["X", "Z", "CSS"]`, `NoiseType = Literal["depolarizing", "z_biased", "erasure", "crosstalk"]`, `CodeConfig`, `NoiseConfig`, `DecoderConfig`, `ExperimentRecipe`, `GateResult`, `LatencySummary`, `RunRecord` (fields: `run_id`, `suite_id`, `created_at`, `git_sha`, `stim_version`, `hardware_spec`, `simulation_mode`, `basis`, `rounds`, `code_config`, `noise_config`, `decoder_config`, `circuit_hash`, `dem_hash`, `rng_seed`, `num_shots`, `num_logical_errors`, `logical_error_rate`, `ci_low`, `ci_high`, `is_upper_bound`, `upper_bound`, `latency`, `bp_convergence_rate`, `gate_results`, `validated`).
  - `src/decoderlab/codes/gf2.py`: `gf2_rank(mat: np.ndarray) -> int`, `gf2_rref(mat: np.ndarray) -> tuple[np.ndarray, list[int]]`, `gf2_nullspace(mat: np.ndarray) -> np.ndarray`, `verify_css_commutation(hx: np.ndarray, hz: np.ndarray) -> bool`, `compute_css_logicals(hx: np.ndarray, hz: np.ndarray) -> tuple[np.ndarray, np.ndarray]`.

- [ ] **Step 1: Initialize package configuration (`pyproject.toml`, `LICENSE`, `.gitignore`) and sync `uv` environment**

Create `pyproject.toml` with Python `>=3.11`, Apache-2.0 metadata, `src` layout (`hatchling`), core dependencies (`stim`, `pymatching`, `ldpc`, `numpy`, `scipy`, `pyarrow`, `pydantic>=2.7`, `pyyaml`, `typer`, `rich`), dev extras (`pytest`, `ruff`, `mypy`, `types-PyYAML`), and console script `decoderlab = "decoderlab.cli:app"`. Create Apache-2.0 `LICENSE`, `.gitignore`, and minimal `src/decoderlab/__init__.py` (`__version__ = "0.1.0"`). Run `uv sync --extra dev` to confirm clean macOS arm64 resolution.

- [ ] **Step 2: Write failing tests in `tests/test_gf2_and_schemas.py`**

```python
import numpy as np
import pytest
from pydantic import ValidationError

from decoderlab.codes.gf2 import (
    compute_css_logicals,
    gf2_nullspace,
    gf2_rank,
    verify_css_commutation,
)
from decoderlab.schemas import CodeConfig, DecoderConfig, NoiseConfig


def test_steane_code_gf2_commutation_and_logicals():
    # [[7, 1, 3]] Steane code: H_x = H_z = Hamming [7, 4, 3] parity check
    h = np.array(
        [
            [1, 0, 1, 0, 1, 0, 1],
            [0, 1, 1, 0, 0, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
        ],
        dtype=np.uint8,
    )
    assert gf2_rank(h) == 3
    assert verify_css_commutation(h, h) is True
    lx, lz = compute_css_logicals(h, h)
    assert lx.shape == (1, 7)
    assert lz.shape == (1, 7)
    # Logicals commute with stabilizers and anticommute with each other
    assert np.all((lx @ h.T) % 2 == 0)
    assert np.all((lz @ h.T) % 2 == 0)
    assert np.array_equal((lx @ lz.T) % 2, np.eye(1, dtype=np.uint8))


def test_non_commuting_matrices_fail_css_check():
    hx = np.array([[1, 1, 0]], dtype=np.uint8)
    hz = np.array([[1, 0, 1]], dtype=np.uint8)
    assert verify_css_commutation(hx, hz) is False


def test_non_binary_matrix_rejected_by_gf2():
    bad = np.array([[2, 1, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="binary"):
        gf2_rank(bad)


def test_noise_config_validates_bounds():
    cfg = NoiseConfig(noise_type="z_biased", p=0.01, eta=10.0)
    assert cfg.eta == 10.0
    with pytest.raises(ValidationError):
        NoiseConfig(noise_type="depolarizing", p=1.5)
    with pytest.raises(ValidationError):
        NoiseConfig(noise_type="z_biased", p=0.01, eta=0.0)


def test_code_and_decoder_config_roundtrip():
    c = CodeConfig(family="bb", preset="bb18")
    d = DecoderConfig(name="bposd", params={"max_iter": 30, "osd_order": 0})
    assert CodeConfig.model_validate_json(c.model_dump_json()) == c
    assert DecoderConfig.model_validate_json(d.model_dump_json()) == d
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_gf2_and_schemas.py -v`
Expected: FAIL with `ModuleNotFoundError` for `decoderlab.codes.gf2` / `decoderlab.schemas`.

- [ ] **Step 4: Implement `src/decoderlab/schemas.py` and `src/decoderlab/codes/gf2.py`**

- In `src/decoderlab/schemas.py`, define Pydantic v2 models (`CodeConfig`, `NoiseConfig`, `DecoderConfig`, `ExperimentRecipe`, `GateResult`, `LatencySummary`, `RunRecord`) with strict range validators (`0.0 <= p <= 1.0`, `eta > 0`, `shots >= 1`).
- In `src/decoderlab/codes/gf2.py`, implement binary input validation (reject values outside `{0, 1}`), Gaussian elimination over $\mathbb{F}_2$ (`gf2_rref`, `gf2_rank`, `gf2_nullspace`), `verify_css_commutation`, and `compute_css_logicals` returning symplectic-paired $(L_X, L_Z)$ such that $L_X L_Z^T = I_k \pmod 2$ via basis orthogonalization over $\mathbb{F}_2$ (Gram-Schmidt-style pairing over the quotient $\ker(H_Z)/\operatorname{row}(H_X)$ and $\ker(H_X)/\operatorname{row}(H_Z)$).

- [ ] **Step 5: Run tests, lint, and type-check**

Run: `uv run pytest tests/test_gf2_and_schemas.py -v && uv run ruff check src tests && uv run mypy src/decoderlab`
Expected: All PASS, 0 errors.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml LICENSE .gitignore src/decoderlab tests/test_gf2_and_schemas.py docs/
git commit -m "feat: scaffold decoderlab package, schemas, and GF(2) CSS algebra"
```

---

### Task 2: Algebraic Code & Symmetry Engine (`Surface`, `HGP`, `BB-18`, `BB-72`)

**Files:**
- Create: `src/decoderlab/codes/base.py`
- Create: `src/decoderlab/codes/surface.py`
- Create: `src/decoderlab/codes/hgp.py`
- Create: `src/decoderlab/codes/bb.py`
- Create: `src/decoderlab/codes/registry.py`
- Modify: `src/decoderlab/codes/__init__.py`
- Test: `tests/test_codes.py`

**Interfaces:**
- Consumes: `CodeConfig` (`schemas.py`), GF(2) functions (`codes/gf2.py`).
- Produces:
  - `CodeAlgebraError(ValueError)`
  - `TannerEdge(check_idx: int, data_idx: int, check_type: Literal["X", "Z"], orbit_id: int)`
  - `CodeInstance`: dataclass holding `name`, `family`, `n`, `k`, `d_nominal`, `hx`, `hz`, `lx`, `lz`, `edges: list[TannerEdge]`, `num_x_orbits: int`, `num_z_orbits: int`, `automorphism_generators: list[dict[str, list[int]]]` (exact data/check permutations for `G5` equivariance checks!), `data_coords: list[tuple[float, float]]`, `check_x_coords`, `check_z_coords`, `metadata: dict[str, Any]`, plus `to_summary_dict() -> dict[str, Any]`.
  - `build_code(config: CodeConfig) -> CodeInstance` and `list_code_presets() -> list[dict[str, Any]]`.

- [ ] **Step 1: Write failing tests in `tests/test_codes.py`**

```python
import numpy as np
import pytest

from decoderlab.codes.base import CodeAlgebraError
from decoderlab.codes.gf2 import verify_css_commutation
from decoderlab.codes.registry import build_code, list_code_presets
from decoderlab.schemas import CodeConfig


@pytest.mark.parametrize("d,expected_n", [(3, 9), (5, 25), (7, 49)])
def test_rotated_surface_code_algebra_and_orbits(d: int, expected_n: int):
    code = build_code(CodeConfig(family="surface", distance=d))
    assert code.n == expected_n
    assert code.k == 1
    assert code.d_nominal == d
    assert verify_css_commutation(code.hx, code.hz)
    assert np.array_equal((code.lx @ code.lz.T) % 2, np.eye(1, dtype=np.uint8))
    assert code.num_x_orbits > 0 and code.num_z_orbits > 0
    assert len(code.edges) == int(code.hx.sum() + code.hz.sum())


def test_hgp_code_presets_and_custom_seeds():
    code = build_code(CodeConfig(family="hgp", preset="hgp25"))
    assert code.n == 25 and code.k == 1
    assert verify_css_commutation(code.hx, code.hz)
    assert np.array_equal((code.lx @ code.lz.T) % 2, np.eye(code.k, dtype=np.uint8))

    # Custom HGP from [3, 1, 3] repetition seeds -> [[13, 1, 3]]
    h_rep = [[1, 1, 0], [0, 1, 1]]
    custom = build_code(CodeConfig(family="hgp", params={"h1": h_rep, "h2": h_rep}))
    assert custom.n == 13 and custom.k == 1
    assert verify_css_commutation(custom.hx, custom.hz)


def test_bb18_and_bb72_algebra_and_six_translation_orbits():
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    assert (bb18.n, bb18.k, bb18.d_nominal) == (18, 4, 4)
    assert verify_css_commutation(bb18.hx, bb18.hz)
    assert bb18.num_x_orbits == 6 and bb18.num_z_orbits == 6

    bb72 = build_code(CodeConfig(family="bb", preset="bb72"))
    assert (bb72.n, bb72.k, bb72.d_nominal) == (72, 12, 6)
    assert verify_css_commutation(bb72.hx, bb72.hz)
    assert bb72.num_x_orbits == 6 and bb72.num_z_orbits == 6
    assert np.array_equal((bb72.lx @ bb72.lz.T) % 2, np.eye(12, dtype=np.uint8))

    # Verify automorphism generators preserve H_x exactly (P_c H_x P_v^T == H_x)
    for gen in bb72.automorphism_generators:
        v_perm = np.array(gen["data_perm"])
        cx_perm = np.array(gen["x_check_perm"])
        assert np.array_equal(bb72.hx[cx_perm][:, v_perm], bb72.hx)


def test_degenerate_bb_polynomial_with_zero_logicals_raises():
    # Trivial A=I, B=0 style or full-rank degenerate polynomial -> k == 0
    with pytest.raises(CodeAlgebraError):
        build_code(
            CodeConfig(
                family="bb",
                params={"l": 2, "m": 2, "a_terms": [("x", 0)], "b_terms": [("y", 0)]},
            )
        )


def test_list_code_presets_contains_all_three_families():
    families = {p["family"] for p in list_code_presets()}
    assert families == {"surface", "hgp", "bb"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_codes.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `base.py`, `surface.py`, `hgp.py`, `bb.py`, and `registry.py`**

- `surface.py`: Construct rotated planar surface code parity checks $(H_X, H_Z)$ for any odd $d \ge 3$ directly from standard checkerboard plaquette coordinates (with 2D coordinates for all data & check nodes), compute $(L_X, L_Z)$, and assign edge orbits by `(check_type, relative_offset_dir, is_boundary)`.
- `hgp.py`: Implement Kronecker CSS construction from binary seed matrices $(H_1, H_2)$; include presets `hgp25` (from `[4,1,4]`/`[3,1,3]` or `[5,1,5]`? Specifically: $H_1 = H_2$ of shape $3 \times 4$ gives $n = 4^2 + 3^2 = 25, k = 1$, distance 3—exact `[[25, 1, 3]]`!) and `hgp58` (from `[7,4,3]` Hamming seed + `[3,1,3]` or `[7,4,3]` self-product `[[58, 16, 3]]`, specifically $7^2 + 3^2 = 58$ with $H_1 = H_2 = H_{\text{Hamming}[7,4,3]}$ giving $n = 49 + 9 = 58$, $k = 4^2 + 0 = 16$, $d = 3$!). Validate binary entries and $k \ge 1$, else raise `CodeAlgebraError`.
- `bb.py`: Implement cyclic shift matrices $S_l, S_m$ over $\mathbb{F}_2$, $x = S_l \otimes I_m$, $y = I_l \otimes S_m$, $H_X = [A \mid B]$, $H_Z = [B^T \mid A^T]$. Presets:
  - `bb18` (`[[18, 4, 4]]`): $l=3, m=3$, $A = x^0 + y^1 + y^2$, $B = y^0 + x^1 + x^2$ (verify $k=4$, weight-6 checks, $d=4$ via unit test!).
  - `bb72` (`[[72, 12, 6]]`, Bravyi et al., *Nature* 2024): $l=6, m=6$, $A = x^3 + y^1 + y^2$, $B = y^3 + x^1 + x^2$.
  - Assign exact 6 edge orbits (0..5) corresponding to the 6 monomial terms of $(A, B)$ and emit the exact cyclic shift automorphism generators `(x_shift, y_shift)` preserving $H_X$ and $H_Z$ identically! Raise `CodeAlgebraError` if $k = 0$ or commutation fails.

- [ ] **Step 4: Run full test suite + lint + mypy**

Run: `uv run pytest -v && uv run ruff check src tests && uv run mypy src/decoderlab`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/decoderlab/codes tests/test_codes.py
git commit -m "feat: add algebraic Surface, HGP, and BB qLDPC code constructors with symmetry orbits"
```

---

### Task 3: Noise Models, Stim Circuit Builder & Simulated Parquet Dataset Generator

**Files:**
- Create: `src/decoderlab/noise/__init__.py`
- Create: `src/decoderlab/noise/circuits.py`
- Create: `src/decoderlab/noise/dataset.py`
- Test: `tests/test_noise_and_datasets.py`

**Interfaces:**
- Consumes: `CodeInstance` (`codes/base.py`), `NoiseConfig`, `SimulationMode`, `Basis` (`schemas.py`).
- Produces:
  - `BuiltCircuit(circuit: stim.Circuit, circuit_hash: str, dem_hash: str, simulation_mode: SimulationMode, basis: Basis, rounds: int)`
  - `build_stim_circuit(code: CodeInstance, noise: NoiseConfig, simulation_mode: SimulationMode = "code_capacity", basis: Basis = "Z", rounds: int = 1) -> BuiltCircuit`
  - `expand_bases_for_noise(noise: NoiseConfig, requested_basis: Basis, allow_single_basis: bool = False) -> list[Literal["X", "Z"]]`
  - `SampledDataset(syndromes: np.ndarray, observables: np.ndarray, errors: np.ndarray | None, channel_llrs: np.ndarray, erasure_masks: np.ndarray | None, circuit_hash: str, dem_hash: str, seed: int, split_id: str)`
  - `sample_dataset(code: CodeInstance, noise: NoiseConfig, shots: int, seed: int, simulation_mode: SimulationMode = "code_capacity", basis: Basis = "Z", rounds: int = 1, split_id: str = "eval") -> SampledDataset`
  - `save_dataset_parquet(dataset: SampledDataset, path: Path) -> Path` and `load_dataset_parquet(path: Path) -> SampledDataset`

- [ ] **Step 1: Write failing tests in `tests/test_noise_and_datasets.py`**

```python
from pathlib import Path

import numpy as np
import pytest

from decoderlab.codes.registry import build_code
from decoderlab.noise.circuits import build_stim_circuit, expand_bases_for_noise
from decoderlab.noise.dataset import (
    load_dataset_parquet,
    sample_dataset,
    save_dataset_parquet,
)
from decoderlab.schemas import CodeConfig, NoiseConfig


def test_noiseless_circuit_produces_zero_syndromes_and_flips():
    for cfg, mode, rounds in [
        (CodeConfig(family="surface", distance=3), "circuit_level", 3),
        (CodeConfig(family="bb", preset="bb18"), "code_capacity", 1),
        (CodeConfig(family="bb", preset="bb18"), "phenomenological", 3),
        (CodeConfig(family="hgp", preset="hgp25"), "code_capacity", 1),
    ]:
        code = build_code(cfg)
        ds = sample_dataset(
            code,
            NoiseConfig(noise_type="depolarizing", p=0.0),
            shots=64,
            seed=42,
            simulation_mode=mode,
            basis="Z",
            rounds=rounds,
        )
        assert np.all(ds.syndromes == 0)
        assert np.all(ds.observables == 0)


def test_circuit_hash_is_deterministic_and_sensitive_to_noise():
    code = build_code(CodeConfig(family="bb", preset="bb18"))
    b1 = build_stim_circuit(code, NoiseConfig(noise_type="depolarizing", p=0.02))
    b2 = build_stim_circuit(code, NoiseConfig(noise_type="depolarizing", p=0.02))
    b3 = build_stim_circuit(code, NoiseConfig(noise_type="depolarizing", p=0.03))
    assert b1.circuit_hash == b2.circuit_hash
    assert b1.circuit_hash != b3.circuit_hash


def test_z_biased_noise_enforces_dual_basis_expansion():
    noise = NoiseConfig(noise_type="z_biased", p=0.05, eta=10.0)
    assert expand_bases_for_noise(noise, "Z", allow_single_basis=False) == ["X", "Z"]
    assert expand_bases_for_noise(noise, "Z", allow_single_basis=True) == ["Z"]
    dep = NoiseConfig(noise_type="depolarizing", p=0.05)
    assert expand_bases_for_noise(dep, "Z") == ["Z"]


def test_heralded_erasure_and_crosstalk_sampling_and_parquet_roundtrip(tmp_path: Path):
    code = build_code(CodeConfig(family="surface", distance=3))
    ds_erasure = sample_dataset(
        code,
        NoiseConfig(noise_type="erasure", p=0.01, p_erasure=0.15),
        shots=200,
        seed=7,
        simulation_mode="code_capacity",
        basis="Z",
    )
    assert ds_erasure.erasure_masks is not None
    assert ds_erasure.erasure_masks.shape == (200, code.n)
    assert ds_erasure.erasure_masks.sum() > 0
    # Erased qubits must have channel LLR == 0.0 (50/50 unknown error prior)
    erased_llrs = ds_erasure.channel_llrs[ds_erasure.erasure_masks.astype(bool)]
    assert np.allclose(erased_llrs, 0.0)

    out = save_dataset_parquet(ds_erasure, tmp_path / "ds.parquet")
    reloaded = load_dataset_parquet(out)
    assert np.array_equal(reloaded.syndromes, ds_erasure.syndromes)
    assert np.array_equal(reloaded.observables, ds_erasure.observables)
    assert np.allclose(reloaded.channel_llrs, ds_erasure.channel_llrs)
    assert reloaded.circuit_hash == ds_erasure.circuit_hash

    ds_xtalk = sample_dataset(
        code,
        NoiseConfig(noise_type="crosstalk", p=0.02, p_crosstalk=0.05),
        shots=100,
        seed=9,
        simulation_mode="code_capacity",
        basis="Z",
    )
    assert ds_xtalk.syndromes.shape[0] == 100
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_noise_and_datasets.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/decoderlab/noise/circuits.py` and `src/decoderlab/noise/dataset.py`**

- For `circuit_level` on `surface`: build via `stim.Circuit.generated("surface_code:rotated_memory_z" | "_x", distance=code.d_nominal, rounds=rounds, ...)` for depolarizing, and inject data/idle $Z$-bias / `HERALDED_ERASE` / adjacent pair `CORRELATED_ERROR` for the other channels.
- For `code_capacity` and `phenomenological` on any CSS `CodeInstance` (`surface`, `hgp`, `bb`): emit noiseless `MPP` preparation of the dual stabilizers, apply data noise channel (`DEPOLARIZE1`, `PAULI_CHANNEL_1(px, py, pz)` for $Z$-bias, `HERALDED_ERASE` + `DEPOLARIZE1` for erasure, adjacent `CORRELATED_ERROR` for crosstalk), emit `rounds` rounds of `MPP` stabilizer measurements (with measurement flip `p` in `phenomenological` mode), `DETECTOR` records, and `OBSERVABLE_INCLUDE` for all $k$ logical operators!
- In `sample_dataset`: for `code_capacity`, also record exact ground-truth binary error vectors $e \in \{0,1\}^n$ (matching $s = H e \pmod 2$) and per-shot `channel_llrs` ($\log((1-p_{\text{eff}})/p_{\text{eff}})$, set to `0.0` wherever `erasure_mask == 1`). Persist cleanly via `pyarrow.parquet` with metadata (`circuit_hash`, `dem_hash`, `seed`, `split_id`).

- [ ] **Step 4: Run full test suite + lint + mypy**

Run: `uv run pytest -v && uv run ruff check src tests && uv run mypy src/decoderlab`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/decoderlab/noise tests/test_noise_and_datasets.py
git commit -m "feat: add Stim multi-basis noise models and Parquet dataset generator"
```

---

### Task 4: Unified Classical Decoder Registry (`MWPM`, `BP+OSD`, `BP+LSD`)

**Files:**
- Create: `src/decoderlab/decoders/__init__.py`
- Create: `src/decoderlab/decoders/base.py`
- Create: `src/decoderlab/decoders/mwpm.py`
- Create: `src/decoderlab/decoders/bposd.py`
- Create: `src/decoderlab/decoders/registry.py`
- Test: `tests/test_decoders.py`

**Interfaces:**
- Consumes: `CodeInstance`, `BuiltCircuit`, `DecoderConfig`.
- Produces:
  - `UnsupportedDecoderError(RuntimeError)`
  - `DecoderCapabilities(supported_families: tuple[str, ...], supports_erasure: bool, outputs_physical_correction: bool, supports_spacetime: bool)`
  - `DecodeResult(observable_preds: np.ndarray, corrections: np.ndarray | None, posteriors: np.ndarray | None, latencies_us: np.ndarray, diagnostics: dict[str, Any])`
  - `Decoder` ABC (`name`, `capabilities`, `supports(code, simulation_mode) -> bool`, `prepare(code, built_circuit) -> None`, `decode_batch(syndromes, channel_llrs=None, erasure_masks=None) -> DecodeResult`)
  - `MWPMDecoder`, `BPOSDDecoder`, `BPLSDDecoder`, `build_decoder(config: DecoderConfig) -> Decoder`.

- [ ] **Step 1: Write failing tests in `tests/test_decoders.py`**

```python
import numpy as np
import pytest

from decoderlab.codes.registry import build_code
from decoderlab.decoders.base import UnsupportedDecoderError
from decoderlab.decoders.registry import build_decoder
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.noise.dataset import sample_dataset
from decoderlab.schemas import CodeConfig, DecoderConfig, NoiseConfig


def test_mwpm_decodes_surface_and_rejects_bb_qldpc():
    surface = build_code(CodeConfig(family="surface", distance=3))
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    mwpm = build_decoder(DecoderConfig(name="mwpm", params={"erasure_aware": False}))

    assert mwpm.supports(surface, "circuit_level") is True
    assert mwpm.supports(bb18, "code_capacity") is False

    noise = NoiseConfig(noise_type="depolarizing", p=0.01)
    built = build_stim_circuit(surface, noise, simulation_mode="circuit_level", rounds=3)
    mwpm.prepare(surface, built)
    ds = sample_dataset(surface, noise, shots=100, seed=1, simulation_mode="circuit_level", rounds=3)
    res = mwpm.decode_batch(ds.syndromes)
    assert res.observable_preds.shape == ds.observables.shape
    assert res.latencies_us.shape == (100,)
    assert np.mean(np.any(res.observable_preds != ds.observables, axis=1)) < 0.15

    built_bb = build_stim_circuit(bb18, noise, simulation_mode="code_capacity")
    with pytest.raises(UnsupportedDecoderError):
        mwpm.prepare(bb18, built_bb)


@pytest.mark.parametrize("decoder_name", ["bposd", "bplsd"])
def test_bposd_and_bplsd_decode_bb18_and_emit_bp_diagnostics(decoder_name: str):
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    noise = NoiseConfig(noise_type="depolarizing", p=0.02)
    built = build_stim_circuit(bb18, noise, simulation_mode="code_capacity", basis="Z")
    ds = sample_dataset(bb18, noise, shots=80, seed=42, simulation_mode="code_capacity", basis="Z")

    dec = build_decoder(DecoderConfig(name=decoder_name, params={"max_iter": 20, "osd_order": 0}))
    assert dec.supports(bb18, "code_capacity") is True
    dec.prepare(bb18, built)
    res = dec.decode_batch(ds.syndromes, channel_llrs=ds.channel_llrs)
    assert res.observable_preds.shape == ds.observables.shape
    assert res.corrections is not None and res.corrections.shape == (80, bb18.n)
    assert "bp_converged" in res.diagnostics
    assert len(res.diagnostics["bp_converged"]) == 80
    # At p=0.02 on [[18,4,4]], block LER should be well below raw physical failure rate
    block_ler = float(np.mean(np.any(res.observable_preds != ds.observables, axis=1)))
    assert block_ler < 0.25


def test_mwpm_erasure_aware_toggle_runs_cleanly():
    surface = build_code(CodeConfig(family="surface", distance=3))
    noise = NoiseConfig(noise_type="erasure", p=0.005, p_erasure=0.12)
    built = build_stim_circuit(surface, noise, simulation_mode="code_capacity", basis="Z")
    ds = sample_dataset(surface, noise, shots=60, seed=5, simulation_mode="code_capacity", basis="Z")

    dec = build_decoder(DecoderConfig(name="mwpm", params={"erasure_aware": True}))
    dec.prepare(surface, built)
    res = dec.decode_batch(ds.syndromes, erasure_masks=ds.erasure_masks)
    assert res.observable_preds.shape == ds.observables.shape
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_decoders.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `base.py`, `mwpm.py`, `bposd.py`, and `registry.py`**

- `mwpm.py`: Check `code.family == "surface"` (raise `UnsupportedDecoderError` otherwise). Use `pymatching.Matching.from_detector_error_model(dem)` for static mode; when `erasure_aware=True` and `erasure_masks` are provided in `code_capacity` mode, build per-shot edge weights setting erased-qubit edge weights to `0.0` (recording exact per-shot `perf_counter_ns` latency).
- `bposd.py`: Wrap `ldpc.BpOsdDecoder` and `ldpc.BpLsdDecoder` (checking actual `ldpc` v2 class/module exports during implementation), working directly on $H_Z$ / $H_X$ in `code_capacity` mode (outputting exact physical correction $C$ and observable prediction $(C \cdot L^T) \bmod 2$) and on the extracted DEM parity-check matrix in `phenomenological`/`circuit_level` modes; capture `bp_converged` and `bp_iterations` per shot.

- [ ] **Step 4: Run full test suite + lint + mypy**

Run: `uv run pytest -v && uv run ruff check src tests && uv run mypy src/decoderlab`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/decoderlab/decoders tests/test_decoders.py
git commit -m "feat: add unified MWPM, BP+OSD, and BP+LSD classical decoders"
```

---

### Task 5: Scientific Validation Gates (`G0–G3`) & Exact Statistical Engine

**Files:**
- Create: `src/decoderlab/validation/__init__.py`
- Create: `src/decoderlab/validation/stats.py`
- Create: `src/decoderlab/validation/gates.py`
- Test: `tests/test_validation_gates.py`

**Interfaces:**
- Consumes: `CodeInstance`, `BuiltCircuit`, `GateResult`, `LatencySummary`, `RunRecord`.
- Produces:
  - `wilson_ci(failures: int, shots: int, confidence: float = 0.95) -> tuple[float, float]`
  - `zero_failure_upper_bound(shots: int, confidence: float = 0.95) -> float`
  - `combined_css_ler(p_x: float, p_z: float) -> float`
  - `summarize_latencies(latencies_us: np.ndarray) -> LatencySummary`
  - `run_gate_g0(code: CodeInstance) -> GateResult`
  - `run_gate_g1(code: CodeInstance, built: BuiltCircuit, shots: int = 64) -> GateResult`
  - `run_gate_g2(runs: list[RunRecord]) -> GateResult`
  - `run_gate_g3(failures: int, shots: int) -> dict[str, Any]`

- [ ] **Step 1: Write failing tests in `tests/test_validation_gates.py`**

```python
import numpy as np

from decoderlab.codes.registry import build_code
from decoderlab.noise.circuits import build_stim_circuit
from decoderlab.schemas import CodeConfig, DecoderConfig, LatencySummary, NoiseConfig, RunRecord
from decoderlab.validation.gates import run_gate_g0, run_gate_g1, run_gate_g2, run_gate_g3
from decoderlab.validation.stats import combined_css_ler, wilson_ci, zero_failure_upper_bound


def test_wilson_ci_and_zero_failure_upper_bound_edge_cases():
    lo0, hi0 = wilson_ci(0, 10_000)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.001
    ub = zero_failure_upper_bound(10_000)
    assert np.isclose(ub, -np.log(0.05) / 10_000, rtol=1e-3)

    lo_all, hi_all = wilson_ci(100, 100)
    assert 0.95 < lo_all < 1.0 and hi_all == 1.0

    g3_zero = run_gate_g3(0, 1000)
    assert g3_zero["is_upper_bound"] is True
    assert g3_zero["upper_bound"] > 0.0
    assert np.isfinite(np.log10(g3_zero["upper_bound"]))


def test_combined_css_ler_formula():
    assert np.isclose(combined_css_ler(0.1, 0.2), 1.0 - 0.9 * 0.8)


def test_gates_g0_and_g1_pass_on_valid_bb18():
    bb18 = build_code(CodeConfig(family="bb", preset="bb18"))
    g0 = run_gate_g0(bb18)
    assert g0.gate == "G0" and g0.passed is True

    built = build_stim_circuit(bb18, NoiseConfig(noise_type="depolarizing", p=0.0))
    g1 = run_gate_g1(bb18, built)
    assert g1.gate == "G1" and g1.passed is True


def test_gate_g2_flags_mismatched_protocols():
    base = dict(
        suite_id="s1",
        git_sha="abc",
        stim_version="1.0",
        hardware_spec="cpu",
        simulation_mode="code_capacity",
        basis="Z",
        rounds=1,
        code_config=CodeConfig(family="bb", preset="bb18"),
        noise_config=NoiseConfig(noise_type="depolarizing", p=0.02),
        decoder_config=DecoderConfig(name="bposd"),
        circuit_hash="h1",
        dem_hash="d1",
        rng_seed=42,
        num_shots=100,
        num_logical_errors=5,
        logical_error_rate=0.05,
        ci_low=0.02,
        ci_high=0.11,
        is_upper_bound=False,
        latency=LatencySummary(mean_us=10.0, p50_us=9.0, p95_us=14.0, p99_us=18.0),
    )
    r1 = RunRecord(run_id="r1", **base)
    r2 = RunRecord(run_id="r2", **{**base, "rounds": 3})
    g2_ok = run_gate_g2([r1, r1])
    g2_mismatch = run_gate_g2([r1, r2])
    assert g2_ok.passed is True
    assert g2_mismatch.passed is False
    assert "rounds" in g2_mismatch.detail
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_validation_gates.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `stats.py` and `gates.py`**

- `wilson_ci`: exact Wilson score interval with $z = \Phi^{-1}(1 - \alpha/2)$ via `scipy.stats.norm.ppf`, clamped cleanly to `[0.0, 1.0]`.
- `zero_failure_upper_bound`: exact Rule-of-$-\ln(\alpha)/N$ upper bound (`-math.log(1 - confidence) / shots`).
- `run_gate_g0`: check $H_X H_Z^T = 0$, $L_X H_Z^T = 0$, $L_Z H_X^T = 0$, $L_X L_Z^T = I_k$.
- `run_gate_g1`: compile and sample the noiseless (`p=0`) circuit for `shots` and assert zero detector events and zero observable flips.
- `run_gate_g2`: compare `(simulation_mode, basis, rounds, code_config, noise_config.noise_type)` across runs and list every mismatched field cleanly in `GateResult.detail`.

- [ ] **Step 4: Run full test suite + lint + mypy**

Run: `uv run pytest -v && uv run ruff check src tests && uv run mypy src/decoderlab`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/decoderlab/validation tests/test_validation_gates.py
git commit -m "feat: add Wilson/upper-bound statistics and G0-G3 validation gates"
```

---

### Task 6: Reproducible SQLite + Parquet Run Store & Sweep Runner

**Files:**
- Create: `src/decoderlab/store/__init__.py`
- Create: `src/decoderlab/store/catalog.py`
- Create: `src/decoderlab/runner/__init__.py`
- Create: `src/decoderlab/runner/sweep.py`
- Test: `tests/test_store_and_runner.py`

**Interfaces:**
- Consumes: `build_code`, `build_stim_circuit`, `expand_bases_for_noise`, `sample_dataset`, `build_decoder`, `run_gate_g0..g3`, `RunRecord`, `ExperimentRecipe`.
- Produces:
  - `RunStore(db_path: Path)`: `save_run(record: RunRecord, shot_reservoir: list[dict[str, Any]] | None = None) -> str`, `get_run(run_id: str) -> RunRecord`, `list_runs(suite_id: str | None = None, code_family: str | None = None, decoder_name: str | None = None) -> list[RunRecord]`, `load_shots(run_id: str) -> list[dict[str, Any]]`.
  - `run_experiment_recipe(recipe: ExperimentRecipe, store: RunStore) -> list[RunRecord]`

- [ ] **Step 1: Write failing tests in `tests/test_store_and_runner.py`**

```python
from pathlib import Path

from decoderlab.runner.sweep import run_experiment_recipe
from decoderlab.schemas import CodeConfig, DecoderConfig, ExperimentRecipe, NoiseConfig
from decoderlab.store.catalog import RunStore


def test_run_recipe_persists_runs_and_shot_reservoir_idempotently(tmp_path: Path):
    store = RunStore(tmp_path / "catalog.db")
    recipe = ExperimentRecipe(
        suite_id="test_suite",
        code=CodeConfig(family="bb", preset="bb18"),
        simulation_mode="code_capacity",
        basis="Z",
        rounds=1,
        noise_sweep=[
            NoiseConfig(noise_type="depolarizing", p=0.01),
            NoiseConfig(noise_type="depolarizing", p=0.05),
        ],
        decoders=[DecoderConfig(name="bposd", params={"max_iter": 15, "osd_order": 0})],
        shots_per_point=100,
        seed=42,
    )
    runs = run_experiment_recipe(recipe, store)
    assert len(runs) == 2
    assert all(r.validated for r in runs)
    assert len(store.list_runs(suite_id="test_suite")) == 2

    # Second run preserves existing Parquet reservoirs without corruption
    runs_again = run_experiment_recipe(recipe, store)
    assert len(store.list_runs(suite_id="test_suite")) == 4
    first_shots = store.load_shots(runs[1].run_id)
    assert len(first_shots) <= 200
    assert runs[0].circuit_hash == runs_again[0].circuit_hash


def test_z_biased_recipe_auto_expands_both_bases_and_css_record(tmp_path: Path):
    store = RunStore(tmp_path / "catalog.db")
    recipe = ExperimentRecipe(
        suite_id="bias_suite",
        code=CodeConfig(family="surface", distance=3),
        simulation_mode="code_capacity",
        basis="Z",
        rounds=1,
        noise_sweep=[NoiseConfig(noise_type="z_biased", p=0.04, eta=10.0)],
        decoders=[DecoderConfig(name="bposd", params={"max_iter": 15, "osd_order": 0})],
        shots_per_point=80,
        seed=11,
    )
    runs = run_experiment_recipe(recipe, store)
    bases = {r.basis for r in runs}
    assert bases == {"X", "Z", "CSS"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_store_and_runner.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/decoderlab/store/catalog.py` and `src/decoderlab/runner/sweep.py`**

- `RunStore`: Initialize SQLite `runs` table storing JSON-serialized `RunRecord` plus indexed columns (`run_id`, `suite_id`, `code_family`, `decoder_name`, `simulation_mode`, `basis`, `created_at`). Save up to 200 representative failed/sampled shots to `<db_dir>/artifacts/<run_id>/shots.parquet` (explicit `mode: "code_capacity" | "spacetime"` schema).
- `run_experiment_recipe`: Validate `G0` and `G1` before running; expand bases via `expand_bases_for_noise` (when both `X` and `Z` run under $Z$-bias, also emit a combined `basis="CSS"` `RunRecord` using `combined_css_ler`); measure per-shot latencies; store all records & shot reservoirs in `RunStore`.

- [ ] **Step 4: Run full test suite + lint + mypy**

Run: `uv run pytest -v && uv run ruff check src tests && uv run mypy src/decoderlab`
Expected: All PASS.

- [ ] **Step 5: Commit**

```bash
git add src/decoderlab/store src/decoderlab/runner tests/test_store_and_runner.py
git commit -m "feat: add SQLite+Parquet run store and multi-basis experiment runner"
```

---

### Task 7: Unified CLI (`code inspect`, `run`, `compare`) & Sample YAML Recipes

**Files:**
- Create: `src/decoderlab/cli.py`
- Create: `recipes/surface_d3_quickstart.yaml`
- Create: `recipes/bb18_code_capacity.yaml`
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `build_code`, `run_gate_g0`, `run_gate_g2`, `RunStore`, `run_experiment_recipe`, `ExperimentRecipe`.
- Produces:
  - `app: typer.Typer` (`decoderlab code inspect --code ...`, `decoderlab run --config ... --db ...`, `decoderlab compare --db ... --suite ... --format table|json|latex`).

- [ ] **Step 1: Write failing tests in `tests/test_cli.py`**

```python
import json
from pathlib import Path

from typer.testing import CliRunner

from decoderlab.cli import app

runner = CliRunner()


def test_cli_code_inspect_bb72_shows_g0_pass_and_orbits():
    res = runner.invoke(app, ["code", "inspect", "--code", "bb72"])
    assert res.exit_code == 0
    assert "72" in res.stdout and "12" in res.stdout
    assert "G0" in res.stdout and "PASS" in res.stdout
    assert "6" in res.stdout


def test_cli_run_and_compare_json_and_latex(tmp_path: Path):
    db_path = tmp_path / "catalog.db"
    recipe_path = Path("recipes/bb18_code_capacity.yaml")
    res_run = runner.invoke(app, ["run", "--config", str(recipe_path), "--db", str(db_path)])
    assert res_run.exit_code == 0

    res_json = runner.invoke(
        app, ["compare", "--db", str(db_path), "--suite", "bb18_quickstart", "--format", "json"]
    )
    assert res_json.exit_code == 0
    payload = json.loads(res_json.stdout)
    assert len(payload["runs"]) >= 2
    assert payload["gate_g2"]["passed"] is True

    res_latex = runner.invoke(
        app, ["compare", "--db", str(db_path), "--suite", "bb18_quickstart", "--format", "latex"]
    )
    assert res_latex.exit_code == 0
    assert "\\begin{tabular}" in res_latex.stdout
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL with `ModuleNotFoundError`.

- [ ] **Step 3: Implement `src/decoderlab/cli.py` and sample YAML recipes**

- Implement `code inspect`, `run`, and `compare` (`table`, `json`, `latex`) using `typer` and `rich`.
- Write `recipes/surface_d3_quickstart.yaml` and `recipes/bb18_code_capacity.yaml` (fast ~100–200 shots/point quickstart recipes suitable for CI and instant local exploration).

- [ ] **Step 4: Run full project verification suite**

Run: `uv run pytest -v && uv run ruff check src tests && uv run mypy src/decoderlab && uv run decoderlab code inspect --code bb18`
Expected: Entire test suite passes with zero warnings/errors, CLI executes cleanly.

- [ ] **Step 5: Commit**

```bash
git add src/decoderlab/cli.py recipes tests/test_cli.py
git commit -m "feat: add decoderlab CLI (code inspect, run, compare) and starter recipes"
```
