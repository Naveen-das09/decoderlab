<p align="center">
  <img src="docs/assets/decoderlab-hero.jpg" alt="DecoderLab — Quantum Error Correction & AI" width="340" />
</p>

<h1 align="center">DecoderLab</h1>

<p align="center">
  <strong>Algebraic Quantum Codes, Symmetry-Equivariant Neural Decoders &amp; Low-Latency Quantized/GPU Inference Platform</strong>
</p>

<p align="center">
  <a href="https://pypi.org/project/decoderlab/"><img src="https://img.shields.io/pypi/v/decoderlab?color=2CE5B5&label=PyPI" alt="PyPI Version" /></a>
  <a href="https://naveen-das09.github.io/decoderlab/"><img src="https://img.shields.io/badge/Docs-User%20Guide-6EA8FF.svg" alt="Documentation" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-2CE5B5.svg" alt="Apache-2.0" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-6EA8FF.svg" alt="Python 3.11+" /></a>
  <a href="src/decoderlab/mcp/server.py"><img src="https://img.shields.io/badge/MCP-5%20Typed%20Tools-F6BE72.svg" alt="MCP Native" /></a>
  <a href="Dockerfile"><img src="https://img.shields.io/badge/Runtime-PyTorch--Free%20ONNX%20INT8-A78BFA.svg" alt="PyTorch-Free Runtime" /></a>
</p>

> **The Real-Time QEC Backlog Problem:** Quantum processors emit error syndromes every **~1 µs** (superconducting), **~100 µs** (trapped ions), or **~1 ms** (neutral atoms). Research FP32 PyTorch neural decoders often achieve strong logical error rates on paper—but fail in practice when batch-size-1 inference falls behind the hardware syndrome clock.

**DecoderLab** is an open-source, end-to-end scientific and ML-systems workbench built one layer above `stim`, `pymatching`, `ldpc`, `PyTorch`, `ONNX Runtime`, and `Triton`. It connects **pure algebraic code construction** (`Surface`, `HGP`, `Bivariate Bicycle` including IBM Gross `[[144,12,12]]`, and arbitrary raw `CSS`) $\to$ **live Stim noise exploration** $\to$ **automorphism symmetry-equivariant message-passing decoders & BYO-decoder plugins** $\to$ **real static INT8 (`PTQ` & `QAT`) ONNX quantization & CUDA-Graph Triton kernels** $\to$ **a 6-stage interactive web workbench, reproducible ZIP bundler, and native MCP server**.

---

## 6-Stage Interactive Research Pipeline

Synced end-to-end via the persistent **Global Study Bar** (`Active Code` · `Suite` · `Target QPU`) with keyboard shortcuts `1`–`6` and `⌘K` Quick Jump:

| 01 · Codes *(2D Toric Lattice, Orbits & Custom CSS)* | 02 · Noise & Data *(Live Stim Channels & Distributions)* |
| :---: | :---: |
| ![01 Codes](docs/assets/01-codes.png) | ![02 Noise & Data](docs/assets/02-noise-data.png) |
| **03 · Decoders *(Zoo, ONNX INT8 & BYO Plugin)*** | **04 · Benchmark *(Standard Suites, LER & QPU Pareto)*** |
| ![03 Decoders](docs/assets/03-decoders.png) | ![04 Benchmark](docs/assets/04-benchmark.png) |
| **05 · Track & Debug *(Run Ledger, CPU Sandbox & Agent)*** | **06 · Publish *(Gates G0–G5, Journal SVG, LaTeX & ZIP)*** |
| ![05 Track & Debug](docs/assets/05-track-debug.png) | ![06 Publish](docs/assets/06-publish.png) |

---

## Architecture

```mermaid
flowchart TD
    subgraph OFFLINE["Offline Local / Bring-Your-Own GPU or Slurm HPC"]
        H1["decoderlab train / hpc-emit"] --> H2["Stim Sweeps + Equivariant FP32 & INT8-QAT"]
        H2 --> H3["Static ONNX Export (FP32 / INT8-PTQ / INT8-QAT)"]
        H3 --> H4["Latency Profiler (ONNX / compile / CUDA-Graph Triton)"]
        H4 --> BUNDLE["Reproducible Experiment Bundle (.zip + SHA-256 Manifest)"]
    end

    subgraph CORE["Open-Source Core Package (pip install decoderlab)"]
        ALG["Algebraic Codes & Orbits (Surface, HGP, BB, Raw CSS)"]
        DEC["Decoder Registry (MWPM, BP+OSD, BP+LSD, Equiv-MPNN)"]
        GATES["Scientific Validation Gates (G0-G5)"]
        STORE["SQLite Catalog + Parquet Shot Reservoir + Custom Codes"]
        AGENT["Stateless Diagnosis Agent + Deterministic Citation Verifier"]
    end

    BUNDLE --> STORE
    BUNDLE --> DEC
    ALG --> GATES
    DEC --> STORE
    STORE --> AGENT

    subgraph UI["Production & Agentic Interfaces"]
        API["FastAPI Backend (PyTorch-free CPU REST + OpenAPI)"]
        MCP["Native MCP Server (decoderlab-mcp · 5 Typed Tools)"]
        WEB["6-Stage Research Web Workbench (React + TS + ECharts)"]
    end

    STORE --> API
    DEC --> API
    AGENT --> API
    AGENT --> MCP
    API <--> WEB
```

---

## Real Measured Seed Bundle Results (`bundles/v1_seed/`)

Measured locally on CPU (`1` thread, batch size `1`, zero PyTorch in runtime, `Gate G0–G5 = PASS`, `syndrome_bce` training objective, adaptive sampling up to `2,400` shots/point, `500`-shot paired FP32-vs-INT8 flip diagnostics at `p = 0.04`):

| Code | Decoder / Precision | Model Size | Batch-1 `p99` | Neutral-Atom Ratio (1 ms) | Paired Quantization Impact (`p = 0.04`) |
|---|---|---:|---:|---:|---|
| `Surface d=3 [[9,1,3]]` | `equivariant_mpnn` INT8-PTQ vs QAT | **104.2 KB** (`1.61×`) | — | — | PTQ: `22` flips (`LER 0.016→0.058`) · **QAT: `0` flips (`LER 0.014`)** |
| `BB-18 [[18,4,4]]` | `equivariant_mpnn` FP32 | 171.3 KB | **77.8 µs** | `0.078×` | Baseline (`LER = 0.076`, `99.5%` syndrome-consistent at `p=0.01`) |
| `BB-18 [[18,4,4]]` | `equivariant_mpnn` INT8-PTQ / QAT | **105.4 KB** (`1.62×`) | 130.4 / **124.2 µs** | `0.130×` / `0.124×` | PTQ: `0` flips (`0.076`) · QAT: `1` flip (`0.072`) |
| `BB-72 [[72,12,6]]` *(zero-shot from BB-18)* | `equivariant_mpnn` FP32 | 285.2 KB | **166.5 µs** | `0.167×` | Baseline (`LER = 0.232`) |
| `BB-72 [[72,12,6]]` *(zero-shot from BB-18)* | `equivariant_mpnn` INT8-PTQ | **133.9 KB** (`2.13×`) | 196.7 µs | `0.197×` | True PTQ on FP32 (`LER = 0.230`, `0` flips, drift `0.0001`) |
| `BB-72 [[72,12,6]]` *(zero-shot from BB-18)* | `equivariant_mpnn` INT8-QAT | **133.9 KB** (`2.13×`) | **196.2 µs** | `0.196×` | True QAT transferred from BB-18 (`LER = 0.164`, `ΔLER = -6.8%`) |
| `BB-72 [[72,12,6]]` | `bposd` / `bplsd` (classical) | — | 28.2 / **15.9 µs** | `0.028×` / `0.016×` | Classical baselines (`100%` syndrome-consistent) |

---

## Quickstart (60 Seconds)

### Option A — Instant Install from PyPI (Includes 6-Stage UI & Seed Bundle)
```bash
pip install "decoderlab[serve]"
decoderlab serve
# Open http://127.0.0.1:8000 (OpenAPI docs at http://127.0.0.1:8000/docs)
```

### Option B — Run From Source (For Development & Training)
```bash
# 1. Install core + serve + train + dev dependencies
uv sync --extra dev --extra serve --extra train

# 2. Inspect BB-72 algebra, 6 translation symmetry orbits, and Gate G0
uv run decoderlab code inspect --code bb72

# 3. Build & launch the 6-stage web workbench
cd web && npm install && npm run build && cd ..
uv run decoderlab serve --port 8000
```

### Core CLI Commands
```bash
decoderlab code list --db catalog.db                       # Built-in & saved custom codes
decoderlab code register --id steane7 -f steane.yaml       # Register any BB/HGP/Raw CSS code
decoderlab code inspect --code bb72                        # Verify G0 algebra & symmetry orbits
decoderlab run --config recipes/bb18_code_capacity.yaml    # Run validated sweep -> SQLite + Parquet
decoderlab compare --db catalog.db --format latex          # Compare runs (table | json | latex) + G2
decoderlab train --code bb18 --loss degeneracy_aware --qat # Train FP32/INT8-QAT & verify Gate G5
decoderlab bench-latency --models-dir models --db catalog.db
decoderlab hpc-emit --suite v1_hpc --out-dir hpc_scripts   # Credential-free Slurm templates
decoderlab hpc-merge --input ./hpc_out --db catalog.db     # Merge offline GPU/HPC bundle
decoderlab export-bundle --db catalog.db --out bundle.zip  # Self-contained SHA-256 ZIP archive
decoderlab diagnose --db bundles/v1_seed/catalog.db --code bb72 --budget-us 100
decoderlab mcp --db bundles/v1_seed/catalog.db             # Start native 5-tool MCP server (stdio)
```

---

## Scientific Validation Gates (`G0–G5`)

- **G0 — CSS Algebra & Logicals:** Verifies $H_X H_Z^T = 0 \pmod 2$, stabilizer-logical commutation, and canonical symplectic pairs $L_X L_Z^T = I_k$ for built-in and raw custom CSS codes.
- **G1 — Noiseless Circuit Sanity:** Verifies zero detector triggers and zero observable flips at $p = 0$.
- **G2 — Protocol & Hash Matching:** Audits SHA-256 circuit/DEM hashes, basis, rounds, and noise conventions; raises UI unmatched-protocol warnings.
- **G3 — Statistical Integrity:** Reports block logical failure probability, exact Wilson 95% CIs, and zero-failure upper bounds (never `LER = 0` on log axes).
- **G4 — Clean-Checkout Reproducibility:** Unified Publication Kit exports journal-light SVG, copyable LaTeX tables, raw CSV, standalone matplotlib regeneration scripts, and SHA-256 verified `.zip` experiment bundles.
- **G5 — Exact Symmetry Equivariance & Kernel Parity:** Verifies $\|f(g \cdot (s, \ell)) - g \cdot f(s, \ell)\|_\infty < 10^{-4}$ across code automorphisms and Triton FP16 parity vs. PyTorch.

---

## Free-Tier Deployment

- **Single-Container (Docker — Render / Fly.io / Self-Hosted):** `Dockerfile` builds `web/dist` and serves both the PyTorch-free FastAPI backend and the 6-stage UI on port `7860` (`render.yaml` included for one-click Render deploys).
- **Split Deployment:** Deploy `web/` to **Vercel** / **Cloudflare Pages** (set `VITE_API_BASE` to your backend URL) and the lean `Dockerfile` to HF Spaces / Render / Fly.io.

---

## Extensible Python SDK

```python
import decoderlab as dl

code = dl.build_code(dl.CodeConfig(family="bb", preset="bb18"))
store = dl.RunStore("my_lab.db")

recipe = dl.ExperimentRecipe(
    suite_id="bb18_adaptive",
    code=dl.CodeConfig(family="bb", preset="bb18"),
    noise_sweep=[dl.NoiseConfig(p=0.01), dl.NoiseConfig(p=0.03)],
    decoders=[dl.DecoderConfig(name="bposd"), dl.DecoderConfig(name="bplsd")],
    shots_per_point=500,
    target_failures=20,   # Adaptive stopping for tight low-p Wilson CIs
    max_shots=3000,
)
runs = dl.run_experiment_recipe(recipe, store)
dl.export_reproducible_bundle(store, "bb18_bundle.zip", suite_id="bb18_adaptive")
```

Researchers can plug in custom code families or decoders without modifying core modules via `dl.register_code_family(name, family)` and `dl.register_decoder(name, factory)`.

---

## Roadmap (`v0.2+`)
- **Sparse Message Passing (`n ≥ 288`):** Dense orbit `MatMul` maximizes CPU ONNX INT8 `QLinearMatMul` throughput for `n ≤ 144`; `v0.2` adds sparse `scatter_add` / Triton CSR kernels for large `n ≥ 288–1000+` qLDPC codes.
- **Circuit-Level qLDPC Synthesis:** Automated hook-error-safe CNOT extraction scheduling for general Bivariate Bicycle and Hypergraph Product codes (currently `code_capacity` & multi-round `phenomenological` for qLDPC; full `circuit_level` for Surface codes).
- **Large-Scale GPU Benchmark Suite:** Hardware-measured NVIDIA FP16 Triton + CUDA Graph and TensorRT INT8 profiles on `BB-72` / `BB-144` via `hpc-emit` + `hpc-merge`.

---

## Documentation
- [Interactive Documentation &amp; User Guide](https://naveen-das09.github.io/decoderlab/) *(source: [docs/index.html](docs/index.html))*
- [Full Design Specification](docs/superpowers/specs/2026-12-07-decoderlab-design.md)
- [Product Document PDF](docs/DecoderLab_Product_Document_v1.pdf)
- [Contributing &amp; Plugin Authoring Guide](CONTRIBUTING.md)
