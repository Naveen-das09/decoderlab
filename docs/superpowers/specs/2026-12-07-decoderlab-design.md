# DecoderLab — Finalized Project Design Document

> **Project Name:** **DecoderLab** (`decoderlab` on PyPI, CLI `decoderlab`, MCP server `decoderlab-mcp`)
> **Subtitle:** *Algebraic Quantum Codes, Symmetry-Equivariant Neural Decoders & Low-Latency Quantized/GPU Inference Platform*
> **Repository:** `github.com/Naveen-das09/decoderlab` (fresh local project: `/Users/naveendas/.gemini/antigravity/scratch/decoderlab`)
> **License:** Apache-2.0
> **Date:** 2026-12-07
> **Status:** Finalized & Builder-Audited — Ready for Approval

---

## 1. Intent & The Why

DecoderLab is an **open-source, end-to-end flagship software & ML systems platform** built by an M.Tech in Quantum Technology student applying simultaneously for **industry roles** (Quantum Error Correction, Fault-Tolerant Quantum Systems, Quantum Algorithms/Optimization, Quantum Research Scientist, AI/ML Systems, Inference/Performance Engineering, and Agentic AI Engineer) and **PhD programs** (primary: QEC; secondary: Quantum Computing and AI/ML).

It unifies the author's core intellectual curiosity—**algebraic stabilizer constructions**, **how neural architectures exploit mathematical symmetry**, and **real-world scalable AI systems engineering (ONNX, quantization, CUDA/Triton, low-latency profiling)**—around one of the defining engineering bottlenecks in Fault-Tolerant Quantum Computing:

> **The Real-Time QEC Backlog Problem:** Quantum processors emit error syndromes every **~1 µs** (superconducting), **~100 µs** (trapped ions), or **~1 ms** (neutral atoms). Academic FP32 PyTorch neural decoders often achieve strong logical error rates, *but fail in deployment because batch-size-1 inference is too slow to keep up with the hardware clock*.

DecoderLab bridges the full stack end-to-end: **pure algebraic code construction** $\to$ **automorphism symmetry-equivariant neural architectures** $\to$ **real FP32/FP16/INT8 (PTQ & QAT) quantization, ONNX Runtime & CUDA-Graph-captured Triton GPU kernels** $\to$ **an enterprise-grade live scientific web workbench and grounded MCP/agentic diagnostics layer**.

### Audience Signal
- **QEC & FTQC PhD Advisors / Quantum Hardware Teams:** Sees rigorous algebraic constructions (Rotated Surface, Hypergraph Product, Bivariate Bicycle qLDPC), exact group-equivariance verification (`G5`), multi-basis noisy benchmarking, and real-time backlog analysis against physical QPU cycle times—cleanly complementary to (and IP-separate from) the author's parallel qLDPC decoder thesis.
- **AI/ML Systems & Inference Recruiters (NVIDIA, Google, Meta, AI Startups):** Sees genuine systems craft—multi-channel orbit-equivariant message passing, real hardware INT8 `QLinearMatMul` quantization (PTQ + QAT), ONNX Runtime CPU/GPU execution, `torch.compile` / optional TensorRT benchmarking, a **custom Python Triton FP16 GPU kernel wrapped in CUDA Graphs** to eliminate batch-1 host launch overhead, and rigorous $p_{50}/p_{95}/p_{99}$ tail-latency profiling.
- **Agentic AI Recruiters:** Sees a native **Model Context Protocol (MCP) server** (`decoderlab-mcp`) and a structured, tool-grounded **Deployment-Budget & Precision Diagnosis Agent** with auditable execution traces, policy/budget guardrails, bounded counterfactual sweeps, and deterministic citation-grounding evals.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Mathematical & algebraic depth:** Construct quantum codes directly from algebraic specs (polynomials over $\mathbb{Z}_l \times \mathbb{Z}_m$, classical seed matrices for Hypergraph Products, rotated planar lattices), compute exact automorphism symmetry orbits analytically, and prove CSS algebra & equivariance invariants programmatically.
2. **Genuine ML-systems compression & low-latency engineering:** Quantitatively measure how **symmetry equivariance**, **real INT8 PTQ vs. QAT quantization**, **ONNX Runtime**, and a **CUDA-Graph Triton GPU kernel** trade off logical error rate ($p_L$), model footprint, and batch-size-1 tail latency ($p_{99}$) against real QPU syndrome cycle budgets.
3. **Enterprise-grade live web application:** A calm, dense, research-first 3-workspace scientific web app (using the author's exact visual identity tokens) deployed on free-tier infrastructure, pre-loaded with authentic benchmark bundles and running live FP32 vs. INT8-QAT ONNX vs. classical decoding on CPU in milliseconds.
4. **Open-source craft & interview defensibility:** Clean `pip install decoderlab` SDK, extensible plugin registries, strict typing (`Pydantic` v2, strict `TypeScript`), comprehensive invariant tests, and clean enough architecture that the author can explain every equation, quantization step, and Triton kernel line cold in interviews.

### Non-Goals (Out of Scope for v1)
- Writing a custom stabilizer/circuit simulator from scratch (built on `stim`).
- Raw C++/CUDA `nvcc` extensions or FPGA/ASIC RTL synthesis (GPU acceleration uses Python `torch.compile`, ONNX CUDA EP, optional TensorRT, and one clean Python **Triton** kernel + CUDA Graph capture).
- Full gate-level Bravyi et al. (*Nature* 2024) CNOT scheduling for BB qLDPC codes in v1 (v1 uses code-capacity + phenomenological `MPP` Stim circuits for HGP/BB and full circuit-level for Rotated Surface; gate-level BB scheduling plugs cleanly into `CodeFamily` in v2).
- Neural decoding of multi-round 3D spacetime DEMs in v1 (v1 neural decoders & Triton kernel target spatial code-capacity CSS graphs $(H_X, H_Z)$ cleanly; multi-round spacetime circuit-level/phenomenological sweeps are benchmarked with classical `mwpm`/`bposd`/`bplsd`, with spacetime neural decoders cleanly extensible in v2).
- Training models or executing GPU kernels inside the hosted free-tier web server (production web container is strictly CPU-only and PyTorch-free).
- Multi-tenant authentication, cloud Slurm submission from the web UI, or a generic chatbot sidebar.

### Anti-Goals (Failure Modes Even If Technically Working)
- **Generic AI-template admin dashboard:** Cluttered KPI card grids, empty sidebar tabs, decorative gradients, or synthetic demo data presented as real evidence.
- **Fake quantization or misleading latency numbers:** Quantizing scalar-only models that lack hardware INT8 `MatMul` speedup, measuring only batched throughput (hiding batch-1 latency), launching uncaptured per-iteration GPU kernels that drown in Python launch overhead, or omitting CUDA sync/warmup.
- **Physics flaws:** Running only $Z$-memory under $Z$-biased noise, plotting `LER = 0` on log scales, or faking 2D $E \oplus C$ overlays on multi-round spacetime gate faults.
- **Hallucinated agent insights:** Any diagnostic claim not backed by verified deterministic tool outputs (`run_id`, `shot_id`, measured metrics).

---

## 3. Constraints & Compute/Hosting Topology

| Dimension | Constraint & Architectural Consequence |
|---|---|
| **Local Dev (macOS)** | Entire v1 core SDK, algebraic engine, PyTorch CPU training/QAT (optional `[train]`), ONNX FP32/INT8 CPU inference, FastAPI, MCP server, and React workbench run and self-verify locally without an NVIDIA GPU (`make dev` / `docker compose up`). |
| **Build-Time & HPC Handoff *(Finalized Call)*** | Phases 1–5 self-verify completely on macOS CPU by generating a **real, validated CPU seed benchmark bundle** (authentic trained FP32/INT8 ONNX models + real CPU accuracy/latency profiles) so the live app ships 100% authentic immediately. Simultaneously, `decoderlab hpc-emit` produces portable Slurm scripts (supporting `uv`/conda & optional Apptainer, auto-detecting GPU Compute Capability ≥ 7.0 for Triton and optional TensorRT) so heavy million-shot sweeps & NVIDIA GPU Triton/TensorRT profiles run asynchronously on institute HPC and merge cleanly via `decoderlab hpc-merge`. |
| **Free-Tier Hosting** | Static frontend on **Vercel** or **Cloudflare Pages**; lean CPU-only FastAPI + `onnxruntime` + `pymatching` + `ldpc` Docker container on **Hugging Face Spaces (2 vCPU / 16 GB RAM free)** with portable `Dockerfile` (zero PyTorch/CUDA bloat in production container). |
| **Zero LLM Cost Risk** | Pre-loaded benchmark bundles include authentic saved agent traces; optional live diagnosis in the web UI uses **Bring-Your-Own-Key (BYOK)** (never stored server-side) or local CLI/MCP. |

---

## 4. Approaches Considered & Finalized Decisions

We explored the full Quantum Tech × AI/ML landscape—including pure QEC benchmarking, FTQC ZX-calculus $T$-count optimization, lattice-surgery routing, generative circuit diffusion, pulse control, neutral-atom compilation, mechanistic interpretability, and algebraic symmetry-equivariant AI—and locked onto the fusion of **Algebraic Quantum Codes + Multi-Channel Symmetry-Equivariant Neural Decoders + Real Quantized/ONNX/Triton-CUDA Low-Latency Systems**.

Key architectural trade-offs settled:
- **Neural Architecture for Real INT8 Acceleration *(Finalized Call)*:** Chose **Multi-Channel Orbit-Equivariant Message-Passing (`equivariant_mpnn`, hidden dim $C=32$)** over pure scalar damped min-sum Neural-BP. Pure scalar Neural-BP has no `MatMul`/`Conv` ops (~180 scalar weights), so ONNX Runtime CPU QDQ INT8 cannot accelerate it and actually runs slower than FP32. Orbit-shared `Linear`/`MatMul` transforms preserve exact automorphism equivariance while enabling **genuine hardware INT8 `QLinearMatMul` speedups and ~3–4× size compression**—and remain completely clean of unpublished thesis IP.
- **GPU Kernel Depth & Batch-1 Launch Overhead *(Finalized Call)*:** Chose **Level 2 (Deployment Stack + One Focused FP16 Python Triton Kernel wrapped in CUDA Graphs)** over Level 1 (no custom kernel) and Level 3 (raw C++ CUDA `nvcc`). Wrapping the $T$-iteration FP16 Triton message-passing loop in `torch.cuda.CUDAGraph` eliminates ~5–15 µs/iteration Python launch overhead at `batch_size = 1`, keeping INT8-QAT cleanly on ONNX Runtime / TensorRT without conflating precisions.
- **Agentic AI Integration:** Selected **Approach B (Native MCP Server + Structured Deployment-Budget & Precision Diagnosis Agent with Inspectable Traces)** with stateless server-enforced policy/budget caps for free-tier reliability.

---

## 5. System Architecture

```mermaid
flowchart TD
    subgraph OFFLINE["Local Training / Institute HPC (Slurm + NVIDIA GPU)"]
        H1["CLI: decoderlab train / hpc-emit"] --> H2["Stim Sweeps + Equivariant FP32 & INT8-QAT Training"]
        H2 --> H3["Export Static ONNX (FP32 / INT8-PTQ / INT8-QAT)"]
        H3 --> H4["Latency Profiler (Eager / compile / ONNX / CUDA-Graph Triton / TRT)"]
        H4 --> BUNDLE["Versioned Release Bundle (SQLite + Parquet + ONNX Zoo)"]
    end

    subgraph CORE["Open-Source Core Package (pip install decoderlab)"]
        ALG["Algebraic Code & Symmetry Engine (Surface, HGP, BB)"]
        DEC["Decoder & Runtime Registry (MWPM, BP-OSD/LSD, Equiv-MPNN FP32/INT8/Triton)"]
        GATES["Scientific Validation Gates (G0-G5)"]
        STORE["Reproducible Run & Profile Store (SQLite + Parquet)"]
        AGENT["Deployment-Budget & Precision Agent + Citation Verifier"]
    end

    BUNDLE --> STORE
    BUNDLE --> DEC
    ALG --> GATES
    ALG --> DEC
    DEC --> STORE
    STORE --> AGENT
    ALG --> AGENT

    subgraph INTERFACES["Production & Agentic Interfaces"]
        API["FastAPI Backend (Stateless, CPU-Bounded REST + OpenAPI)"]
        MCP["Native MCP Server (decoderlab-mcp · 5 Typed Tools)"]
        WEB["Enterprise Web Workbench (React + TS · 3 Workspaces)"]
    end

    STORE --> API
    DEC --> API
    AGENT --> API
    AGENT --> MCP
    API <-->|"HTTPS / JSON"| WEB
```

---

## 6. Detailed Component Design

### 6.1 Algebraic Code & Symmetry Engine (`decoderlab/codes/`)

Every code implements `CodeFamily`, exposing parity-check matrices $(H_X, H_Z)$, logical operators $(L_X, L_Z)$ computed and verified over $\mathbb{F}_2$, Tanner graph structure, 2D visualization coordinates, `stim.Circuit` generators, and **exact automorphism symmetry orbits**.

1. **Rotated Surface Code (`surface`)**
   - Code-capacity CSS matrices ($d \in \{3, 5, 7\}$ interactive) + full circuit-level multi-round $r = d$ (`surface_code:rotated_memory_z` / `rotated_memory_x`, $d \in \{3, 5, 7, 9, 11\}$ HPC).
   - Symmetry orbits: bulk vs. boundary check-variable edge orbits (translation + 4-direction orientation classes).
2. **Hypergraph Product Code (`hgp`)**
   - Pure algebraic Kronecker construction from two classical binary parity-check matrices $(H_1, H_2)$:
     $$H_X = \begin{bmatrix} H_1 \otimes I_{n_2} & I_{m_1} \otimes H_2^T \end{bmatrix}, \quad H_Z = \begin{bmatrix} I_{n_1} \otimes H_2 & H_1^T \otimes I_{m_2} \end{bmatrix}$$
   - Verified built-in presets (e.g., compact `HGP-25` `[[25, 1, 3]]` and `HGP-34` / Hamming-based `[[58, 16, 3]]`) plus live editable small binary seed matrices in Workspace 1.
   - Symmetry orbits: product-block edge orbits (`left-block` vs. `right-block` + cyclic shift orbits when seeds are cyclic).
3. **Bivariate Bicycle qLDPC Code (`bb`)**
   - Group-algebra construction over $\mathbb{Z}_l \times \mathbb{Z}_m$ from polynomials $A = x^{a_1} + y^{a_2} + y^{a_3}$, $B = y^{b_1} + x^{b_2} + x^{b_3}$ with $H_X = [A \mid B]$, $H_Z = [B^T \mid A^T]$.
   - Verified presets: compact interactive `BB-18` (`[[18, 4, 4]]`) and Gross-family `BB-72` (`[[72, 12, 6]]`, Bravyi et al., *Nature* 2024), plus live polynomial inspection in Workspace 1.
   - Symmetry orbits: **exact abelian translation automorphism group $\mathbb{Z}_l \times \mathbb{Z}_m$** derived analytically from the 6 monomial terms of $(A, B)$ (exactly 6 edge orbits per parity block regardless of code size).
   - v1 simulation depth: code-capacity + phenomenological multi-round `MPP` Stim circuits.

#### Noise Channels & Multi-Basis Physics Rigor
Strict `NoiseConfig` (Pydantic v2) supporting:
- **Depolarizing:** Full circuit-level for Surface; data + measurement error for phenomenological HGP/BB; data depolarizing for code-capacity.
- **$Z$-Biased ($\eta = p_Z / (p_X + p_Y)$):** Applied explicitly on data/idle qubits. **Mandatory Physics Rule:** All $Z$-biased sweeps run **both $X$- and $Z$-memory bases** (`basis: "X" | "Z" | "CSS"`), reporting per-basis and combined block failure rate $p_L = 1 - (1 - p_{L,X})(1 - p_{L,Z})$.
- **Heralded Erasure:** Stim `HERALDED_ERASE` on data qubits; per-shot erasure flags converted into channel LLR priors for decoders.
- **Correlated Crosstalk:** Adjacent-qubit pair Pauli channels on data qubits.

---

### 6.2 Multi-Channel Symmetry-Equivariant Neural Architecture & Baselines (`decoderlab/decoders/`, `decoderlab/models/`)

Unified `Decoder` ABC returning `DecodeResult(correction, observable_pred, posteriors, latencies_us, diagnostics)`:

1. **Classical Baselines:**
   - `mwpm` (`pymatching`, with explicit `erasure_aware: bool` toggle; reports `unsupported` on non-decomposable qLDPC hyperedges).
   - `bposd` & `bplsd` (`ldpc`, emitting per-shot `bp_converged` and `bp_iterations` to surface BP trapping sets).
2. **Neural Architectures (CSS-Split LLR-Conditioned Code-Capacity Decoders — *Finalized Call*):**
   - Both neural architectures take **`(syndrome, channel_llrs)`** as inputs so **one single checkpoint per code** generalizes across error rates $p$, $Z$-bias $\eta$, and heralded erasure priors (keeping total Model Zoo size ≤ 15 MB across ~6–8 static ONNX models!), decoding $H_X$ and $H_Z$ via CSS-split binary inference.
   - **`standard_mpnn` (Non-Equivariant Baseline):** Unconstrained per-edge / node-indexed message-passing network ($O(|E| \cdot C^2)$ or node-positional weights). Parameter count grows with code size and cannot transfer across sizes.
   - **`equivariant_mpnn` (Symmetry-Equivariant Message-Passing Decoder — Flagship Architecture):** Multi-channel Tanner-graph message passing (hidden dim $C = 32$, $T$ iterations) where every `Linear` message transform (`[E, C] @ [C, C]`) is **shared across the code's exact automorphism edge orbits** ($O(k_{\text{orbits}} \cdot C^2 \cdot T)$ parameters).
     - Strictly satisfies equivariance $f(g \cdot (s, \ell)) = g \cdot f(s, \ell)$ for every automorphism $g \in G_{\text{aut}}$ (verified automatically by **Gate `G5`**!).
     - Supports **zero-shot transfer** across same-orbit-structure codes (shipped explicitly as a pre-exported static ONNX checkpoint: `bb72_zeroshot_from_bb18.onnx`!).
     - Outputs per-qubit marginal posteriors $p(e_i \mid s, \ell)$, registered in two modes:
       - `equivariant_mpnn` — pure ONNX/Triton forward pass + hard-decision correction (lowest latency).
       - `equivariant_mpnn_osd` — neural posteriors feeding fast classical `ldpc` OSD-0 post-processing (higher accuracy on trapping sets, hybrid latency honestly profiled).
   - **Curated v1 Model Zoo & Custom-Code Boundary *(Finalized Call)*:** Static-shape ONNX checkpoints (FP32, INT8-PTQ, INT8-QAT) shipped for **Surface ($d=3, 5$)**, **compact HGP preset**, **`BB-18`**, **`BB-72`**, and **`BB-72` zero-shot (trained on `BB-18`)**. Distances $d \ge 7$ and arbitrary user-edited topologies in Workspace 1 honestly display an `Unsupported static ONNX model — classical BP-OSD/LSD active` badge (keeping the hosted backend 100% PyTorch-free).

---

### 6.3 Real Quantization (FP32 / FP16 / INT8) & CUDA-Graph Triton Low-Latency Stack

#### Quantization Pipeline (`decoderlab/quantization/`)
Because `equivariant_mpnn` performs dense multi-channel `Linear`/`MatMul` projections per orbit, quantization delivers **genuine hardware acceleration and real memory compression**:
1. **FP32 Reference:** Static-shape ONNX export (`opset 17`).
2. **FP16 GPU Precision:** Half-precision execution for `torch.compile`, ONNX CUDA EP, optional TensorRT, and the custom Triton kernel.
3. **INT8 Post-Training Quantization (`int8_ptq`):** Static QDQ INT8 via `onnxruntime.quantization` calibrated on representative syndrome/LLR batches, executing hardware INT8 `QLinearMatMul` kernels on CPU & GPU.
4. **INT8 Quantization-Aware Training (`int8_qat`):** PyTorch QAT with bounded LLR activations and symmetric fake-quantize straight-through observers exported directly to ONNX QDQ INT8—preserving logical error rate ($\Delta p_L$) while capturing INT8 speedups and ~3–4× weight compression.
5. **Quantization Flip Diagnostics:** Automated paired evaluation of `fp32` vs. `int8_ptq` vs. `int8_qat` on identical shot batches to log **quantization-induced logical flips** and per-qubit posterior drift $|\Delta p(e_i \mid s)|$.

#### Custom Python Triton GPU Kernel + CUDA Graph Capture (`decoderlab/kernels/triton_mpnn.py`)
- **Precision & Scope *(Finalized Call)*:** **FP16-only** custom Triton kernel (keeping INT8-QAT strictly on ONNX Runtime / TensorRT so each runtime does what it excels at cleanly).
- **Fusion + Launch-Overhead Elimination:** Fuses the check-to-variable / variable-to-check message aggregation + orbit-indexed FP16 linear projection + activation inside Triton, and wraps the full $T$-iteration `batch_size = 1` decode loop inside a **`torch.cuda.CUDAGraph`** replay—collapsing $T$ Python kernel launches down to a single ~3 µs GPU replay!
- **Verification (`G5`):** Verified numerically against reference PyTorch FP32/FP16 (`max_abs_err < 1e-2` in FP16, identical hard-decision parity on ≥ 99.9% of test syndromes). Cleanly optional via `decoderlab[gpu]` (requires Compute Capability ≥ 7.0; never imported on macOS CPU or free-tier hosting).

#### Latency & QPU Backlog Profiling Harness (`decoderlab/bench/`)
- Warmup + `torch.cuda.Event` / `torch.cuda.synchronize()` on GPU and `time.perf_counter_ns` on CPU across **`batch_size = 1`** (real-time streaming) and **`batch_size = 64`** (throughput).
- Records `p50`, `p95`, `p99`, `p99.9` latency ($\mu\text{s}$), throughput (shots/s), model disk size (KB), and peak RSS/VRAM.
- **Explicit QPU Backlog Feasibility Ratio:**
  - Single-round code-capacity decoders: $\tau_{p99} / \tau_{\text{cycle}}$.
  - $r$-round block decoders: amortized $\tau_{p99} / (r \cdot \tau_{\text{cycle}})$.
  - Evaluated against explicit hardware presets: `Superconducting (1 µs)`, `Trapped-Ion (100 µs)`, `Neutral-Atom (1,000 µs)`.

---

### 6.4 Scientific Validation Gates (`G0–G5`) & Reproducible Store

Every run passes deterministic validation gates before being marked `Validated` (demo/unvalidated runs are always clearly badged):
- **`G0` CSS Algebra & Logicals:** $H_X H_Z^T = 0 \pmod 2$, stabilizer-logical commutation, and anti-commutation pairs.
- **`G1` Noiseless Circuit Sanity:** Zero detector events and zero logical flips at $p = 0$.
- **`G2` Protocol & Hash Matching:** Exact circuit/DEM hash, simulation mode, rounds, noise config, and basis matching; UI raises an explicit **Unmatched Protocol Warning** on mismatched overlays.
- **`G3` Statistical Integrity:** Block logical failure probability, Wilson 95% CIs, and **zero-failure upper-bound arrows** (never plotting `LER = 0` on log scales).
- **`G4` Clean-Checkout Reproducibility:** Figure export packages bundle raw counts CSV, JSON run manifest (Git SHA, hashes, seeds, hardware spec), and standalone Python regeneration script.
- **`G5` Equivariance & Kernel Parity:** Verifies $\|f(g \cdot (s, \ell)) - g \cdot f(s, \ell)\|_\infty < 10^{-4}$ across sampled automorphisms $g \in G_{\text{aut}}$ for `equivariant_mpnn`, and verifies Triton FP16 numerical parity vs. PyTorch reference.

**Storage:** Single-file SQLite (`catalog.db`) + compressed Parquet (`artifacts/<run_id>/`) storing accuracy sweeps, latency percentile distributions, quantization flip records, dual-schema shot reservoirs (`code_capacity` vs. `spacetime`), and saved agent traces.

---

### 6.5 Enterprise-Grade 3-Workspace Live Web Workbench

Built on the author's exact **calm, dense, research-first visual identity**—zero ornamental KPI cards, zero empty sidebar tabs:
- **Exact Visual Tokens:** Dark Analysis UI default (`Canvas #0C1422`, `Surface #152437`, `Border #293D54`, `Text #E8F0FA`, `Primary #81A2FF`, `Success #5BDDC5`, `Warning #F5BB73`, `Error #FF8B9D`), `Inter` UI + `JetBrains Mono` (`tabular-nums`), `8 px` radius, WCAG AA keyboard focus + separate **Journal Light** white-background vector export theme.
- **Navigation Shell:** Collapsible left rail (220px) with dataset provenance badge (`Validated Suite · CPU Live`), `⌘K` command palette, Dark/Light toggle, URL-synced routes (`/codes`, `/arena`, `/debugger`, `/runs/:id`), and OpenAPI `/docs` link.

#### The 3 Precision Workspaces

1. **Workspace 1 — Algebraic Code & Symmetry Studio**
   - Select presets (`Surface d=3,5,7`, `HGP-25`, `HGP-58`, `BB-18`, `BB-72`) or edit HGP seed matrices / BB polynomial exponents live on CPU.
   - **Linked Visual Canvas:** Custom SVG **2D Lattice / Bipartite Tanner Graph** cross-linked with a **Parity-Check Sparsity Matrix ($H_X / H_Z$)**—clicking any qubit, check, or matrix cell highlights its neighborhood, degree, and **Automorphism Symmetry Orbit** (showing exact shared-weight edge classes for `equivariant_mpnn`).
   - Live `G0` CSS Algebra & `G5` Equivariance status + parameter compression summary (`Standard vs. Equivariant parameter count`).

2. **Workspace 2 — Quantization & Latency Pareto Arena**
   - Precision filter bar (`Code`, `Mode`, `Noise`, `Basis`, `Batch Size: 1 vs 64`, `QPU Deadline Overlay: Superconducting / Ion / Neutral-Atom`) with live **Unmatched Protocol Warning**.
   - **Primary Plot (Apache ECharts):** Log-log **Block Logical Failure Probability ($p_L$)** vs. $p$ with 95% Wilson CIs, zero-failure upper bounds, and Point Inspector card.
   - **Secondary Plot:** **Accuracy vs. $p_{99}$ Latency Pareto Frontier** comparing `FP32`, `FP16`, `INT8-PTQ`, `INT8-QAT`, `ONNX-CPU`, `CUDA-Graph Triton FP16`, `BP-OSD`, `BP-LSD`, and `MWPM` with vertical **QPU real-time cycle-time backlog lines**.
   - **Run Diff & Journal-Light Publication Export Drawer:** Export white-theme `SVG`/`PDF` figures + raw CSV + JSON manifest + Python regeneration script + LaTeX tables.

3. **Workspace 3 — Live Precision Debugger & Deployment Agent**
   - **Left Dual-Mode Syndrome & Precision Debugger:**
     - *Mode A (2D Code-Capacity Sandbox):* Click data qubits ($I \to X \to Z \to Y \to \text{Erasure}$), sample noise, or load a **quantization-flip shot** from a benchmark run. Runs **`equivariant_mpnn` FP32 ONNX**, **`equivariant_mpnn` INT8-QAT ONNX**, and **`bposd`** live on CPU—highlighting exact **posterior drift $|\Delta p(e_i \mid s)|$**, quantization-induced logical flips, residual $E \oplus C$, and BP trapping sets.
     - *Mode B (Spacetime Shot Inspector):* Activates automatically when deep-linking multi-round ($r=d$) HPC shots, rendering a round-by-round detector matrix scrubber without faking 2D single-round residuals.
   - **Right Structured Deployment-Budget & Precision Agent Trace Viewer:**
     - Displays saved, reproducible `DeploymentDiagnosisReport`s (e.g., *"Evaluate whether `equivariant_mpnn` INT8-QAT ONNX or CUDA-Graph Triton FP16 meets the 100 µs trapped-ion budget on BB-72 within $\Delta p_L < 5\%$?"*) with clickable `run_id`/`shot_id` deep-links into the Debugger, step-by-step tool trace, stateless policy/budget check badges, and deterministic citation verification—plus optional **BYOK Live Run** modal and copyable CLI/MCP command.

---

### 6.6 Native MCP Server & Stateless Agentic Diagnostics (`decoderlab/mcp/`, `decoderlab/agent/`)

- **`decoderlab-mcp`** (official Python `mcp` SDK, stdio transport) exposes **5 strictly typed deterministic tools**:
  1. `list_runs(filters)` — query accuracy & latency benchmark catalog.
  2. `compare_precision_and_latency(run_ids, qpu_deadline_us)` — head-to-head $\Delta p_L$, Wilson CIs, $p_{50}/p_{95}/p_{99}$ latency, compression ratio, and backlog feasibility.
  3. `slice_failures_and_quant_flips(run_id, group_by)` — segment failures by error weight, BP non-convergence, or FP32-vs-INT8 quantization flips.
  4. `inspect_shot(run_id, shot_id)` — return full code-capacity or spacetime shot details, per-decoder outputs, and FP32/INT8 posterior drift.
  5. `run_counterfactual_eval(code, noise_patch, decoder_or_precision_patch, max_shots, seed)` — bounded deterministic CPU Stim + ONNX/classical sweep (hard cap ≤ 2,000 shots & 10s wall-clock timeout).
- **Stateless Agent State Machine *(Finalized Call)*:** Max 8 bounded tool calls over a provider-agnostic LLM adapter (OpenAI/Anthropic/Gemini) with **automatic server-enforced policy & budget caps** logged transparently in the trace (keeping FastAPI 100% stateless for free-tier HF Spaces). Validated by a **Deterministic Citation Verifier** and tested by an offline **Agent Eval Suite (`tests/evals/`)** with planted failure/latency fixtures.

---

## 7. Tech Stack, Packaging & Quality Bar

- **Core Package (`pip install decoderlab`):** Python 3.11+, `uv`, `stim`, `pymatching`, `ldpc`, `numpy`, `scipy`, `pyarrow`, `sqlite3`, `onnxruntime`, `fastapi`, `uvicorn`, `pydantic` v2, `typer`, `rich`, `mcp`.
- **Optional Extras:**
  - `decoderlab[train]`: `torch`, `onnx`, `onnxscript`, `onnxruntime` quantization tools (Mac/HPC training & QAT).
  - `decoderlab[gpu]`: `triton`, `onnxruntime-gpu` (HPC NVIDIA GPU profiling & CUDA-Graph Triton kernel).
- **Frontend:** React 19, strict TypeScript, Vite, Tailwind CSS v4, Apache ECharts, custom SVG renderers (Lattice, Tanner Graph, Parity Matrix, Spacetime Scrubber), minimal precision UI primitives, TanStack Query & Table.
- **Testing & CI:** `pytest` (`G0–G5` invariants, API contracts, MCP tool determinism, agent grounding evals), `ruff`, `mypy`, `tsc --noEmit`, `vitest`, Playwright E2E smoke test, multi-stage lean `Dockerfile`, `docker-compose.yml`, GitHub Actions CI.
- **CLI Commands:** `decoderlab code inspect`, `decoderlab run`, `decoderlab train`, `decoderlab quantize`, `decoderlab bench-latency`, `decoderlab hpc-emit`, `decoderlab hpc-merge`, `decoderlab diagnose`, `decoderlab serve`, `decoderlab mcp`.

---

## 8. Phased Delivery Roadmap

1. **Phase 1 — Algebraic Code Engine, Gates (`G0–G1`) & Classical Store:** Surface, HGP, and BB code constructors with exact automorphism orbit extraction, 4 noise models (multi-basis $X$/$Z$), `mwpm`/`bposd`/`bplsd`, SQLite+Parquet store, CLI, and mathematical invariant tests.
2. **Phase 2 — Multi-Channel Equivariant MPNN, Real INT8 PTQ/QAT & CUDA-Graph Triton Kernel:** Standard vs. Symmetry-Equivariant MPNN (`G5` equivariance verified), ONNX FP32/INT8-PTQ/INT8-QAT pipeline, custom FP16 Triton + CUDA-Graph kernel, batch-1/batch-64 latency profiler, local verified CPU seed bundle + portable Slurm HPC emit/merge scripts.
3. **Phase 3 — FastAPI Backend, `decoderlab-mcp` & Deployment Agent:** Stateless CPU-bounded live decode/code-builder REST API, 5-tool MCP server, structured Deployment-Budget & Precision Diagnosis Agent + citation verifier + offline eval suite, and authentic saved traces on the seed bundle.
4. **Phase 4 — Enterprise 3-Workspace Scientific Web Workbench:** Exact visual tokens + Journal-Light publication export + Algebraic Code & Symmetry Studio, Quantization & Latency Pareto Arena (with QPU backlog lines), and Dual-Mode Live Precision Debugger & Agent Trace Viewer.
5. **Phase 5 — Hardening, Open-Source Polish & Free-Tier Deployment:** Playwright + pytest CI, lean Docker packaging, Vercel + Hugging Face Spaces live deployment, PyPI packaging, `CONTRIBUTING.md`, plugin docs, and portfolio README with benchmark visuals & live URL.

---

## 9. What Is Left to the Builder

- Exact SQLite DDL tables/indexes and Parquet compression codecs.
- Exact `equivariant_mpnn` hidden width ($C \in \{16, 32\}$), message-passing depth $T$, and LLR clamping bounds for QAT stability (subject to ≤ 15 MB total ONNX weights, < 25 ms/shot interactive CPU latency, and measurable INT8 speedup over FP32).
- Exact compact HGP seed matrices and BB-18 generator polynomials (subject to passing `G0` CSS algebra & distance verification tests).
- Choice of pure SVG vs. Canvas fallback for graphs > 120 nodes (subject to crisp click/hover hit-testing and SVG export).
- Internal FastAPI router decomposition, React component tree, and ECharts theme JSON structure.
