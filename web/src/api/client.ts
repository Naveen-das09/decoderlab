/** Strictly typed REST client for DecoderLab's stateless CPU FastAPI backend. */

export type WorkspaceTab = "codes" | "noise" | "decoders" | "benchmark" | "track" | "publish";
export type QpuDeadlineKey = "superconducting" | "trapped_ion" | "neutral_atom";

export interface CodeConfig {
  family: "surface" | "hgp" | "bb" | "css";
  preset?: string | null;
  distance?: number | null;
  params?: Record<string, unknown>;
}

export interface GateResult {
  gate: string;
  passed: boolean;
  detail: string;
  metrics: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  version: string;
  cpu_live_mode: boolean;
  pytorch_loaded: boolean;
  db_path: string;
  suites: string[];
  counts: {
    runs: number;
    models: number;
    latency_profiles: number;
    quant_flips: number;
    agent_traces: number;
    custom_codes?: number;
  };
  qpu_deadlines_us: Record<string, number>;
}

export interface CodePreset {
  id: string;
  family: "surface" | "hgp" | "bb" | "css";
  label: string;
  config: CodeConfig;
  is_custom?: boolean;
}

export interface TannerEdge {
  check_idx: number;
  data_idx: number;
  check_type: "X" | "Z";
  orbit_id: number;
}

export interface CodeInspectResponse {
  summary: {
    name: string;
    family: "surface" | "hgp" | "bb" | "css";
    n: number;
    k: number;
    d_nominal: number | null;
    num_x_checks: number;
    num_z_checks: number;
    x_check_weights: number[];
    z_check_weights: number[];
    num_edges: number;
    num_x_orbits: number;
    num_z_orbits: number;
    num_automorphism_generators: number;
    metadata: Record<string, unknown>;
  };
  gate_g0: GateResult;
  param_compression: {
    hidden_dim: number;
    num_iters: number;
    equivariant_params: number;
    standard_params: number;
    reduction_factor: number;
  };
  onnx_models_available: string[];
  hx: number[][];
  hz: number[][];
  lx: number[][];
  lz: number[][];
  data_coords: [number, number][];
  check_x_coords: [number, number][];
  check_z_coords: [number, number][];
  edges: TannerEdge[];
}

export interface RunRecord {
  run_id: string;
  suite_id: string;
  created_at: string;
  git_sha: string;
  stim_version: string;
  hardware_spec: string;
  simulation_mode: "code_capacity" | "phenomenological" | "circuit_level";
  basis: "X" | "Z" | "CSS";
  rounds: number;
  code_config: CodeConfig;
  noise_config: {
    noise_type: "depolarizing" | "z_biased" | "erasure" | "crosstalk";
    p: number;
    eta: number;
    p_erasure: number;
    p_crosstalk: number;
  };
  decoder_config: {
    name: string;
    params: Record<string, unknown>;
  };
  circuit_hash: string;
  dem_hash: string;
  rng_seed: number;
  num_shots: number;
  num_logical_errors: number;
  logical_error_rate: number;
  ci_low: number;
  ci_high: number;
  is_upper_bound: boolean;
  upper_bound: number | null;
  latency: {
    mean_us: number;
    p50_us: number;
    p95_us: number;
    p99_us: number;
    p999_us: number | null;
    batch_size: number;
  };
  bp_convergence_rate: number | null;
  syndrome_consistency_rate?: number | null;
  gate_results: GateResult[];
  validated: boolean;
}

export interface ModelManifestRecord {
  model_id: string;
  arch: string;
  code_config: CodeConfig;
  basis: string;
  source_code_preset?: string | null;
  precision: string;
  hidden_dim: number;
  num_iters: number;
  num_orbits: number;
  num_params: number;
  file_size_kb: number;
  onnx_path: string;
  gate_g5?: GateResult | null;
  created_at: string;
}

export interface DecoderCatalogEntry {
  name: string;
  is_custom: boolean;
  kind: "classical" | "neural" | "hybrid" | "custom";
  title: string;
  description: string;
  families: string[];
  supports_erasure: boolean;
  supports_spacetime: boolean;
}

export interface NoisePreviewResponse {
  code_id: string;
  code_n: number;
  code_k: number;
  simulation_mode: "code_capacity" | "phenomenological" | "circuit_level";
  basis: "X" | "Z";
  rounds: number;
  noise_type: "depolarizing" | "z_biased" | "erasure" | "crosstalk";
  p: number;
  effective_p_flip: number;
  shots: number;
  num_detectors: number;
  num_observables: number;
  circuit_hash: string;
  dem_hash: string;
  gate_g1: GateResult;
  mean_error_weight: number;
  mean_syndrome_weight: number;
  nonzero_syndrome_rate: number;
  erasure_fraction: number;
  llr_summary: { min: number; mean: number; max: number };
  error_weight_hist: Array<{ weight: number; count: number }>;
  syndrome_weight_hist: Array<{ weight: number; count: number }>;
  check_trigger_rates: number[];
  sample_shots: Array<{
    shot_id: number;
    syndrome_weight: number;
    triggered_checks: number[];
    observable: number[];
    error_weight?: number;
    error_qubits?: number[];
    erasure_count?: number;
  }>;
}

export interface LatencyProfile {
  profile_id: string;
  suite_id: string;
  code_config: CodeConfig;
  decoder_name: string;
  precision: string;
  runtime: string;
  hardware_spec: string;
  batch_size: number;
  rounds: number;
  latency: {
    mean_us: number;
    p50_us: number;
    p95_us: number;
    p99_us: number;
  };
  throughput_shots_per_sec: number;
  model_size_kb: number;
  backlog_ratios: Record<string, number>;
  phase_breakdown_us?: Record<string, number>;
}

export interface QuantFlipRecord {
  flip_id: string;
  suite_id: string;
  code_config: CodeConfig;
  noise_config: { noise_type: string; p: number };
  basis: "X" | "Z";
  fp32_model_id: string;
  quant_model_id: string;
  quant_mode: "int8_ptq" | "int8_qat";
  num_shots: number;
  fp32_ler: number;
  quant_ler: number;
  delta_ler: number;
  compression_ratio: number;
  fp32_pass_quant_fail: number;
  fp32_fail_quant_pass: number;
  mean_posterior_drift: number;
  max_posterior_drift: number;
  sample_flip_shots: Array<{
    shot_id: number;
    syndrome: number[];
    error?: number[];
    error_weight?: number;
    fp32_logical_error: boolean;
    quant_logical_error: boolean;
    flip_type: string;
    max_shot_drift?: number;
  }>;
}

export interface LiveDecoderOutcome {
  label: string;
  decoder?: string;
  precision?: string;
  supported: boolean;
  reason?: string;
  logical_error?: boolean;
  correction?: number[];
  correction_weight?: number;
  residual?: number[];
  observable_pred?: number[];
  latency_us?: number;
  posteriors?: number[] | null;
  bp_converged?: boolean | null;
  bp_iterations?: number | null;
}

export interface LiveDecodeResponse {
  code_name: string;
  basis: "X" | "Z";
  error_vector: number[];
  erasure_mask: number[];
  syndrome: number[];
  observable_true: number[];
  onnx_notice: string | null;
  posterior_drift_fp32_vs_int8: number[] | null;
  decoders: LiveDecoderOutcome[];
}

export interface ShotRecord {
  shot_id: number;
  mode: "code_capacity" | "spacetime";
  basis: "X" | "Z";
  logical_error: boolean;
  syndrome: number[];
  observable_true: number[];
  observable_pred: number[];
  latency_us: number;
  error?: number[];
  error_weight?: number;
  erasure_mask?: number[];
  correction?: number[];
  bp_converged?: boolean;
  bp_iterations?: number;
}

export interface DiagnosisReport {
  trace_id: string;
  suite_id: string;
  created_at: string;
  goal: string;
  code_preset: string;
  qpu_deadline_us: number;
  provider: string;
  summary: string;
  findings: Array<{
    title: string;
    severity: "info" | "warning" | "critical";
    evidence: string;
    citations: Array<{
      type: "run_id" | "profile_id" | "flip_id" | "shot_id";
      id: string;
      label: string;
    }>;
  }>;
  counterfactual_verifications: Array<Record<string, unknown>>;
  recommendations: string[];
  tool_trace: Array<{
    step_index: number;
    tool_name: string;
    arguments: Record<string, unknown>;
    output: Record<string, unknown>;
    duration_ms: number;
    policy_status: "allowed" | "capped" | "blocked";
  }>;
  citation_verification: {
    passed: boolean;
    checked_citations: number;
    ungrounded_citations: string[];
    detail: string;
  };
}

export interface ExportBundleResponse {
  title: string;
  gate_g2: GateResult;
  csv: string;
  latex_table?: string;
  manifest: Record<string, unknown>;
  python_script: string;
}

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    let msg = text;
    try {
      const parsed = JSON.parse(text) as { detail?: string };
      if (parsed.detail) msg = parsed.detail;
    } catch {
      // keep raw text
    }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const api = {
  health: () => requestJson<HealthResponse>("/api/health"),
  codePresets: () => requestJson<{ presets: CodePreset[] }>("/api/codes/presets"),
  saveCustomCode: (payload: { code_id: string; label?: string; code_config: CodeConfig }) =>
    requestJson<{
      saved: boolean;
      code: { code_id: string; label: string; code_config: CodeConfig; n: number; k: number };
      gate_g0: GateResult;
    }>("/api/codes/save", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  deleteCustomCode: (codeId: string) =>
    requestJson<{ deleted: boolean; code_id: string }>(
      `/api/codes/${encodeURIComponent(codeId)}`,
      { method: "DELETE" }
    ),
  bundleDownloadUrl: (suiteId?: string) =>
    suiteId && suiteId !== "all"
      ? `${API_BASE}/api/export/bundle?suite_id=${encodeURIComponent(suiteId)}`
      : `${API_BASE}/api/export/bundle`,
  inspectCode: (config: CodeConfig) =>
    requestJson<CodeInspectResponse>("/api/codes/inspect", {
      method: "POST",
      body: JSON.stringify(config),
    }),
  listRuns: (suiteId?: string) =>
    requestJson<{ gate_g2: GateResult; runs: RunRecord[] }>(
      suiteId ? `/api/runs?suite_id=${encodeURIComponent(suiteId)}` : "/api/runs"
    ),
  getRunShots: (runId: string) =>
    requestJson<{ run_id: string; simulation_mode: string; shots: ShotRecord[] }>(
      `/api/runs/${encodeURIComponent(runId)}/shots`
    ),
  listLatency: (batchSize?: number) =>
    requestJson<{ qpu_deadlines_us: Record<string, number>; profiles: LatencyProfile[] }>(
      batchSize ? `/api/latency?batch_size=${batchSize}` : "/api/latency"
    ),
  listQuantFlips: () => requestJson<{ quant_flips: QuantFlipRecord[] }>("/api/quant-flips"),
  listDecoders: () =>
    requestJson<{ decoders: DecoderCatalogEntry[]; models: ModelManifestRecord[] }>("/api/decoders"),
  noisePreview: (payload: {
    code_preset: string;
    simulation_mode: "code_capacity" | "phenomenological" | "circuit_level";
    basis: "X" | "Z";
    rounds: number;
    noise_type: "depolarizing" | "z_biased" | "erasure" | "crosstalk";
    p: number;
    eta: number;
    p_erasure: number;
    p_crosstalk: number;
    shots: number;
    seed: number;
  }) =>
    requestJson<NoisePreviewResponse>("/api/noise/preview", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  decodeLive: (payload: {
    code_config: CodeConfig;
    basis: "X" | "Z";
    error_vector?: number[];
    erasure_mask?: number[];
    p: number;
    sample_random?: boolean;
    seed?: number;
  }) =>
    requestJson<LiveDecodeResponse>("/api/decode/live", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  listAgentTraces: () => requestJson<{ traces: DiagnosisReport[] }>("/api/agent/traces"),
  runDiagnose: (payload: {
    suite_id: string;
    code_preset: string;
    qpu_deadline_us: number;
    goal?: string;
    provider: "deterministic" | "openai" | "anthropic" | "gemini";
    api_key?: string;
    counterfactual_shots: number;
    persist_trace: boolean;
  }) =>
    requestJson<DiagnosisReport>("/api/agent/diagnose", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  exportBundle: (payload: { suite_id?: string; run_ids?: string[]; title: string }) =>
    requestJson<ExportBundleResponse>("/api/export/bundle", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  runExperiment: (payload: {
    suite_id: string;
    code_preset: string;
    simulation_mode: "code_capacity" | "phenomenological" | "circuit_level";
    basis: "X" | "Z" | "CSS";
    rounds: number;
    noise_type: "depolarizing" | "z_biased" | "erasure" | "crosstalk";
    p_values: number[];
    eta: number;
    p_erasure: number;
    p_crosstalk: number;
    decoders: string[];
    shots_per_point: number;
    seed: number;
  }) =>
    requestJson<{
      suite_id: string;
      created_count: number;
      gate_g2: GateResult;
      runs: RunRecord[];
    }>("/api/experiments/run", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};

export function codeLabel(cfg: CodeConfig): string {
  if (cfg.preset) return cfg.preset;
  const customName = cfg.params?.name;
  if (typeof customName === "string" && customName.trim()) return customName.trim();
  if (cfg.family === "surface" && cfg.distance) return `surface_d${cfg.distance}`;
  return cfg.family;
}
