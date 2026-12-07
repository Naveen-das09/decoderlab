# DecoderLab

**Algebraic Quantum Codes, Symmetry-Equivariant Neural Decoders & Low-Latency Quantized/GPU Inference Platform**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-5BDDC5.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-81A2FF.svg)](pyproject.toml)
[![MCP Native](https://img.shields.io/badge/MCP-5%20Typed%20Tools-F5BB73.svg)](src/decoderlab/mcp/server.py)

> **The Real-Time QEC Backlog Problem:** Quantum processors emit error syndromes every **~1 µs** (superconducting), **~100 µs** (trapped ions), or **~1 ms** (neutral atoms). Research FP32 PyTorch neural decoders often achieve strong logical error rates on paper—but fail in practice when batch-size-1 inference falls behind the hardware syndrome clock.

**DecoderLab** is an open-source, end-to-end scientific and ML-systems workbench sitting one layer above `stim`, `pymatching`, `ldpc`, `PyTorch`, `ONNX Runtime`, and `Triton`. It connects **pure algebraic code construction** $\to$ **automorphism symmetry-equivariant message-passing decoders** $\to$ **real FP32 / FP16 / INT8 (PTQ & QAT) quantization & CUDA-Graph Triton kernels** $\to$ **an enterprise 3-workspace scientific web workbench and native MCP server**.

---

## Architecture

```mermaid
flowchart TD
    subgraph OFFLINE["Offline Local / Bring-Your-Own GPU or Slurm HPC"]
        H1["decoderlab train / hpc-emit"] --> H2["Stim Sweeps + Equivariant FP32 & INT8-QAT"]
        H2 --> H3["Static ONNX Export (FP32 / INT8-PTQ / INT8-QAT)"]
        H3 --> H4["Latency Profiler (ONNX / compile / CUDA-Graph Triton)"]
        H4 --> BUNDLE["Versioned Release Bundle (SQLite + Parquet + ONNX Zoo)"]
    end

    subgraph CORE["Open-Source Core Package (pip install decoderlab)"]
        ALG["Algebraic Codes & Symmetry Orbits (Surface, HGP, BB)"]
        DEC["Decoder Registry (MWPM, BP+OSD, BP+LSD, Equiv-MPNN)"]
        GATES["Scientific Validation Gates (G0-G5)"]
        STORE["SQLite Catalog + Parquet Shot Reservoir"]
        AGENT["Stateless Diagnosis Agent + Citation Verifier"]
    end

    BUNDLE --> STORE
    BUNDLE --> DEC
    ALG --> GATES
    DEC --> STORE
    STORE --> AGENT

    subgraph UI["Production & Agentic Interfaces"]
        API["FastAPI Backend (PyTorch-free CPU REST + OpenAPI)"]
        MCP["Native MCP Server (decoderlab-mcp · 5 Typed Tools)"]
        WEB["Enterprise 3-Workspace Web Workbench (React + TS + ECharts)"]
    end

    STORE --> API
    DEC --> API
    AGENT --> API
    AGENT --> MCP
    API <--> WEB
```

---

## Real Measured Seed Bundle Results (`bundles/v1_seed/`)

Measured locally on CPU (`1` thread, batch size `1`, zero PyTorch in runtime, `Gate G0–G5 = PASS`):

| Code | Decoder / Precision | Model Size | Batch-1 `p99` | Neutral-Atom Ratio (1 ms) | Quantization Impact |
|---|---|---:|---:|---:|---|
| `BB-18 [[18,4,4]]` | `equivariant_mpnn` FP32 | 171.3 KB | **66.0 µs** | `0.066×` | Baseline (`LER = 0.080`) |
| `BB-18 [[18,4,4]]` | `equivariant_mpnn` INT8-QAT | **105.4 KB** (`1.62×`) | **96.3 µs** | `0.096×` | `LER = 0.068`, drift `0.0064` |
| `BB-72 [[72,12,6]]` *(zero-shot from BB-18)* | `equivariant_mpnn` FP32 | 285.2 KB | 166.6 µs | `0.167×` | Baseline (`LER = 0.176`) |
| `BB-72 [[72,12,6]]` *(zero-shot from BB-18)* | `equivariant_mpnn` INT8-QAT | **133.9 KB** (`2.13×`) | **156.4 µs** | `0.156×` | `LER = 0.184`, drift `0.0003` |
| `BB-72 [[72,12,6]]` | `bposd` / `bplsd` (classical) | — | 91.1 / 125.9 µs | `0.091×` / `0.126×` | Classical baselines |

---

## Quickstart (60 Seconds)

```bash
# 1. Install core + serve + dev dependencies
uv sync --extra dev --extra serve

# 2. Inspect BB-72 algebra, 6 translation symmetry orbits, and Gate G0
uv run decoderlab code inspect --code bb72

# 3. Launch the enterprise 3-workspace web app (pre-loaded with verified seed bundle)
cd web && npm install && npm run build && cd ..
uv run decoderlab serve --db bundles/v1_seed/catalog.db --static-dir web/dist --port 8000
# Open http://127.0.0.1:8000 (OpenAPI docs at http://127.0.0.1:8000/docs)
```

### Core CLI Commands
```bash
decoderlab code list                                       # Built-in verified presets
decoderlab code inspect --code bb72                        # Verify G0 algebra & symmetry orbits
decoderlab run --config recipes/bb18_code_capacity.yaml    # Run validated sweep -> SQLite + Parquet
decoderlab compare --db catalog.db --format latex          # Compare runs (table | json | latex) + G2
decoderlab train --code bb18 --arch equivariant_mpnn --qat # Train FP32/INT8-QAT & verify Gate G5
decoderlab bench-latency --models-dir models --db catalog.db
decoderlab hpc-emit --suite v1_hpc --out-dir hpc_scripts   # Credential-free Slurm templates
decoderlab hpc-merge --input ./hpc_out --db catalog.db     # Merge offline GPU/HPC bundle
decoderlab diagnose --db bundles/v1_seed/catalog.db --code bb72 --budget-us 100
decoderlab mcp --db bundles/v1_seed/catalog.db             # Start native 5-tool MCP server (stdio)
```

---

## Scientific Validation Gates (`G0–G5`)

- **G0 — CSS Algebra & Logicals:** Verifies $H_X H_Z^T = 0 \pmod 2$, stabilizer-logical commutation, and canonical symplectic pairs $L_X L_Z^T = I_k$.
- **G1 — Noiseless Circuit Sanity:** Verifies zero detector triggers and zero observable flips at $p = 0$.
- **G2 — Protocol & Hash Matching:** Audits SHA-256 circuit/DEM hashes, basis, rounds, and noise conventions; raises UI unmatched-protocol warnings.
- **G3 — Statistical Integrity:** Reports block logical failure probability, exact Wilson 95% CIs, and zero-failure upper bounds (never `LER = 0` on log axes).
- **G4 — Clean-Checkout Reproducibility:** Publication export drawer packages journal-light vector SVG, raw counts CSV, JSON manifest, and a standalone Python regeneration script.
- **G5 — Exact Symmetry Equivariance & Kernel Parity:** Verifies $\|f(g \cdot (s, \ell)) - g \cdot f(s, \ell)\|_\infty < 10^{-4}$ across code automorphisms and Triton FP16 parity vs. PyTorch.

---

## Free-Tier Deployment

- **Single-Container (Hugging Face Spaces Docker — 2 vCPU / 16 GB RAM Free):** Push this repo to a Docker Space; `Dockerfile` builds `web/dist` and serves both the PyTorch-free FastAPI backend and the 3-workspace UI on port `7860`.
- **Split Deployment:** Deploy `web/` to **Vercel** / **Cloudflare Pages** (set `VITE_API_BASE` to your backend URL) and the lean `Dockerfile` to HF Spaces / Render / Fly.io.

---

## Documentation
- [Full Design Specification](docs/superpowers/specs/2026-12-07-decoderlab-design.md)
- [Product Document PDF](docs/DecoderLab_Product_Document_v1.pdf)
- [Contributing & Plugin Authoring Guide](CONTRIBUTING.md)
