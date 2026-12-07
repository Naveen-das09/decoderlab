import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Bot,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Cpu,
  Dice5,
  Play,
  RotateCcw,
  ShieldCheck,
  Terminal,
  X,
  XCircle,
} from "lucide-react";
import {
  api,
  codeLabel,
  type CodeConfig,
  type CodeInspectResponse,
  type CodePreset,
  type DiagnosisReport,
  type LiveDecodeResponse,
  type RunRecord,
  type ShotRecord,
} from "../api/client";

export interface DeepLinkShot {
  run?: RunRecord;
  codeConfig: CodeConfig;
  shot?: ShotRecord;
  errorVector?: number[];
}

interface PrecisionDebuggerAgentProps {
  presets: CodePreset[];
  initialTarget: DeepLinkShot | null;
}

export function PrecisionDebuggerAgent({ presets, initialTarget }: PrecisionDebuggerAgentProps) {
  const [codeConfig, setCodeConfig] = useState<CodeConfig>(
    initialTarget?.codeConfig ?? { family: "bb", preset: "bb18" }
  );
  const [inspectData, setInspectData] = useState<CodeInspectResponse | null>(null);
  const [errorVec, setErrorVec] = useState<number[]>([]);
  const [erasureVec, setErasureVec] = useState<number[]>([]);
  const [brushMode, setBrushMode] = useState<"error" | "erasure">("error");
  const [noiseP, setNoiseP] = useState<number>(0.04);
  const [seed, setSeed] = useState<number>(42);
  const [decodeRes, setDecodeRes] = useState<LiveDecodeResponse | null>(null);
  const [selectedDecoderLabel, setSelectedDecoderLabel] = useState<string>("equivariant_mpnn_int8_qat");
  const [showDriftOverlay, setShowDriftOverlay] = useState<boolean>(false);

  // Mode B (Spacetime Shot Inspector) state
  const [spacetimeShot, setSpacetimeShot] = useState<{ run: RunRecord; shot: ShotRecord } | null>(
    null
  );
  const [activeRound, setActiveRound] = useState<number>(0);

  // Agent Trace Viewer state
  const [traces, setTraces] = useState<DiagnosisReport[]>([]);
  const [activeTraceIdx, setActiveTraceIdx] = useState<number>(0);
  const [expandedStep, setExpandedStep] = useState<number | null>(null);
  const [diagModalOpen, setDiagModalOpen] = useState<boolean>(false);
  const [diagCode, setDiagCode] = useState<string>("bb72");
  const [diagDeadline, setDiagDeadline] = useState<string>("100");
  const [diagGoal, setDiagGoal] = useState<string>("");
  const [diagProvider, setDiagProvider] = useState<"deterministic" | "openai" | "anthropic" | "gemini">(
    "deterministic"
  );
  const [diagApiKey, setDiagApiKey] = useState<string>("");
  const [diagRunning, setDiagRunning] = useState<boolean>(false);
  const [copiedMcp, setCopiedMcp] = useState<boolean>(false);

  // Load saved traces on mount
  useEffect(() => {
    void api.listAgentTraces().then((res) => {
      setTraces(res.traces);
    });
  }, []);

  // Respond to deep-links from Workspace 1 or Workspace 2
  useEffect(() => {
    if (!initialTarget) return;
    setCodeConfig(initialTarget.codeConfig);
    if (initialTarget.run && initialTarget.shot && initialTarget.shot.mode === "spacetime") {
      setSpacetimeShot({ run: initialTarget.run, shot: initialTarget.shot });
      setActiveRound(0);
    } else {
      setSpacetimeShot(null);
      if (initialTarget.errorVector) {
        setErrorVec(initialTarget.errorVector);
      } else if (initialTarget.shot?.error) {
        setErrorVec(initialTarget.shot.error);
      }
    }
  }, [initialTarget]);

  // Fetch code geometry whenever codeConfig changes
  useEffect(() => {
    void api.inspectCode(codeConfig).then((res) => {
      setInspectData(res);
      setErrorVec((prev) =>
        prev.length === res.summary.n
          ? prev
          : Array.from({ length: res.summary.n }, (_, i) => (i === 2 ? 1 : 0))
      );
      setErasureVec(Array.from({ length: res.summary.n }, () => 0));
    });
  }, [codeConfig]);

  // Trigger live CPU decode whenever errorVec / erasureVec / noiseP changes in Mode A
  useEffect(() => {
    if (spacetimeShot || !inspectData || errorVec.length !== inspectData.summary.n) return;
    void api
      .decodeLive({
        code_config: codeConfig,
        basis: "Z",
        error_vector: errorVec,
        erasure_mask: erasureVec,
        p: noiseP,
      })
      .then((res) => {
        setDecodeRes(res);
        if (!res.decoders.some((d) => d.label === selectedDecoderLabel && d.supported)) {
          const firstOk = res.decoders.find((d) => d.supported);
          if (firstOk) setSelectedDecoderLabel(firstOk.label);
        }
      });
  }, [codeConfig, inspectData, errorVec, erasureVec, noiseP, spacetimeShot, selectedDecoderLabel]);

  const handleSampleRandom = async () => {
    const nextSeed = seed + 1;
    setSeed(nextSeed);
    setSpacetimeShot(null);
    const res = await api.decodeLive({
      code_config: codeConfig,
      basis: "Z",
      p: noiseP,
      sample_random: true,
      seed: nextSeed,
    });
    setErrorVec(res.error_vector);
    setErasureVec(res.erasure_mask);
    setDecodeRes(res);
  };

  const handleToggleQubit = (qi: number) => {
    if (brushMode === "error") {
      setErrorVec((prev) => prev.map((v, idx) => (idx === qi ? 1 - v : v)));
    } else {
      setErasureVec((prev) => prev.map((v, idx) => (idx === qi ? 1 - v : v)));
    }
  };

  const handleJumpCitation = async (runId: string, shotIdStr?: string) => {
    try {
      const { runs } = await api.listRuns();
      const run = runs.find((r) => r.run_id === runId);
      const { shots } = await api.getRunShots(runId);
      const targetShot =
        shotIdStr !== undefined
          ? shots.find((s) => String(s.shot_id) === shotIdStr) ?? shots[0]
          : shots[0];
      if (!run || !targetShot) return;
      setCodeConfig(run.code_config);
      if (targetShot.mode === "spacetime") {
        setSpacetimeShot({ run, shot: targetShot });
        setActiveRound(0);
      } else {
        setSpacetimeShot(null);
        if (targetShot.error) setErrorVec(targetShot.error);
      }
    } catch {
      // ignore invalid deep-link
    }
  };

  const handleRunLiveDiagnose = async () => {
    setDiagRunning(true);
    try {
      const report = await api.runDiagnose({
        suite_id: "v1_flagship_seed",
        code_preset: diagCode,
        qpu_deadline_us: parseFloat(diagDeadline) || 100.0,
        goal: diagGoal.trim() || undefined,
        provider: diagProvider,
        api_key: diagProvider === "deterministic" ? undefined : diagApiKey || undefined,
        counterfactual_shots: 200,
        persist_trace: false,
      });
      setTraces((prev) => [report, ...prev]);
      setActiveTraceIdx(0);
      setDiagModalOpen(false);
    } finally {
      setDiagRunning(false);
    }
  };

  const selectedOutcome = useMemo(
    () => decodeRes?.decoders.find((d) => d.label === selectedDecoderLabel) ?? null,
    [decodeRes, selectedDecoderLabel]
  );

  // Detect live FP32 pass -> INT8 fail quantization flip!
  const quantFlipDetected = useMemo(() => {
    if (!decodeRes) return false;
    const fp32 = decodeRes.decoders.find((d) => d.label === "equivariant_mpnn_fp32");
    const int8 = decodeRes.decoders.find((d) => d.label.startsWith("equivariant_mpnn_int8"));
    return Boolean(fp32 && int8 && fp32.logical_error === false && int8.logical_error === true);
  }, [decodeRes]);

  const activeTrace = traces[activeTraceIdx] ?? null;

  // Compute SVG positions for Mode A sandbox
  const sandboxGeom = useMemo(() => {
    if (!inspectData) return null;
    const width = 540;
    const height = 270;
    const n = inspectData.summary.n;
    const m = inspectData.hz.length;
    if (inspectData.summary.family === "surface") {
      const pts = [...inspectData.data_coords, ...inspectData.check_z_coords];
      const xs = pts.map((p) => p[0]);
      const ys = pts.map((p) => p[1]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const pad = 34;
      const sx = (x: number) => pad + ((x - minX) / Math.max(1e-6, maxX - minX)) * (width - 2 * pad);
      const sy = (y: number) => pad + ((y - minY) / Math.max(1e-6, maxY - minY)) * (height - 2 * pad);
      return {
        width,
        height,
        dataPts: inspectData.data_coords.map(([x, y]) => [sx(x), sy(y)] as [number, number]),
        checkPts: inspectData.check_z_coords.map(([x, y]) => [sx(x), sy(y)] as [number, number]),
      };
    }
    const padX = 24;
    const usableW = width - 2 * padX;
    return {
      width,
      height,
      dataPts: Array.from({ length: n }, (_, i) => [
        padX + (n === 1 ? usableW / 2 : (i / (n - 1)) * usableW),
        n > 30 ? (i % 2 === 0 ? 44 : 74) : 58,
      ] as [number, number]),
      checkPts: Array.from({ length: m }, (_, i) => [
        padX + (m === 1 ? usableW / 2 : (i / (m - 1)) * usableW),
        m > 30 ? (i % 2 === 0 ? 196 : 226) : 210,
      ] as [number, number]),
    };
  }, [inspectData]);

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      {/* LEFT 7 COLS: Dual-Mode Live Syndrome & Precision Debugger */}
      <div className="flex flex-col gap-3 rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4 xl:col-span-7">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--dl-border)] pb-3">
          <div>
            <h2 className="text-sm font-semibold text-[var(--dl-text)]">
              {spacetimeShot
                ? `Mode B · Spacetime Shot Inspector (Run ${spacetimeShot.run.run_id})`
                : "Mode A · Live CPU Syndrome & Precision Debugger"}
            </h2>
            <p className="text-[11px] text-[var(--dl-muted)]">
              {spacetimeShot
                ? `Multi-round circuit-level shot #${spacetimeShot.shot.shot_id} · ${spacetimeShot.run.rounds} rounds`
                : "Click data qubits to inject errors or erasures — FP32 ONNX, INT8-QAT ONNX & BP+OSD run live on CPU"}
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 text-xs">
            {spacetimeShot ? (
              <button
                onClick={() => setSpacetimeShot(null)}
                className="rounded border border-[var(--dl-primary)] px-2.5 py-1 text-xs font-medium text-[var(--dl-primary)]"
              >
                Switch to Mode A (2D Sandbox)
              </button>
            ) : (
              <>
                <select
                  value={codeLabel(codeConfig)}
                  onChange={(e) => {
                    const v = e.target.value;
                    const found = presets.find((p) => p.id === v);
                    if (found) {
                      setCodeConfig(found.config);
                    } else if (v.startsWith("surface_d")) {
                      setCodeConfig({ family: "surface", distance: parseInt(v.slice(9), 10) });
                    } else if (v.startsWith("hgp")) {
                      setCodeConfig({ family: "hgp", preset: v });
                    } else {
                      setCodeConfig({ family: "bb", preset: v });
                    }
                  }}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-text)]"
                >
                  {presets.map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.is_custom ? `[custom] ${p.id}` : p.id}
                    </option>
                  ))}
                </select>
                <div className="inline-flex rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5 text-[11px]">
                  <button
                    onClick={() => setBrushMode("error")}
                    className={`rounded px-2 py-0.5 ${
                      brushMode === "error"
                        ? "bg-[var(--dl-error)]/25 font-semibold text-[var(--dl-error)]"
                        : "text-[var(--dl-muted)]"
                    }`}
                  >
                    X Error
                  </button>
                  <button
                    onClick={() => setBrushMode("erasure")}
                    className={`rounded px-2 py-0.5 ${
                      brushMode === "erasure"
                        ? "bg-[var(--dl-warning)]/25 font-semibold text-[var(--dl-warning)]"
                        : "text-[var(--dl-muted)]"
                    }`}
                  >
                    Erasure
                  </button>
                </div>
                <button
                  onClick={() => void handleSampleRandom()}
                  className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1 text-[var(--dl-text)] hover:border-[var(--dl-primary)]"
                >
                  <Dice5 className="h-3.5 w-3.5 text-[var(--dl-primary)]" />
                  Sample (p={noiseP})
                </button>
                <button
                  onClick={() => {
                    setErrorVec((prev) => prev.map(() => 0));
                    setErasureVec((prev) => prev.map(() => 0));
                  }}
                  className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                  title="Clear injected errors"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              </>
            )}
          </div>
        </div>

        {/* MODE B: Spacetime Round-by-Round Detector Event Matrix */}
        {spacetimeShot ? (
          <div className="flex flex-col gap-3">
            <div className="flex items-center justify-between rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-3.5 py-2.5 text-xs">
              <div className="flex items-center gap-2">
                <span className="font-mono-num font-semibold text-[var(--dl-text)]">
                  Shot #{spacetimeShot.shot.shot_id}
                </span>
                <span
                  className={`rounded px-2 py-0.5 text-[10px] font-bold ${
                    spacetimeShot.shot.logical_error
                      ? "bg-[var(--dl-error)]/20 text-[var(--dl-error)]"
                      : "bg-[var(--dl-success)]/20 text-[var(--dl-success)]"
                  }`}
                >
                  {spacetimeShot.shot.logical_error ? "LOGICAL FAIL" : "LOGICAL PASS"}
                </span>
                <span className="font-mono-num text-[var(--dl-muted)]">
                  {spacetimeShot.run.decoder_config.name} · {spacetimeShot.shot.latency_us.toFixed(1)} µs
                </span>
              </div>
              <div className="flex items-center gap-2">
                <span className="text-[11px] text-[var(--dl-muted)]">Round slice:</span>
                {Array.from({ length: spacetimeShot.run.rounds }, (_, r) => (
                  <button
                    key={r}
                    onClick={() => setActiveRound(r)}
                    className={`font-mono-num rounded px-2 py-0.5 text-[11px] ${
                      activeRound === r
                        ? "bg-[var(--dl-primary)] font-bold text-[#0C1422]"
                        : "border border-[var(--dl-border)] text-[var(--dl-muted)]"
                    }`}
                  >
                    t={r}
                  </button>
                ))}
              </div>
            </div>

            <div className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-4">
              <div className="mb-2 text-[11px] font-semibold text-[var(--dl-muted)]">
                Spacetime Detection-Event Matrix (Detectors triggered:{" "}
                <span className="font-mono-num text-[var(--dl-error)]">
                  {spacetimeShot.shot.syndrome.filter((x) => x === 1).length} /{" "}
                  {spacetimeShot.shot.syndrome.length}
                </span>
                ) — honest spacetime representation (no synthetic 2D E⊕C)
              </div>
              <div className="grid grid-cols-8 gap-1.5">
                {spacetimeShot.shot.syndrome.map((bit, idx) => {
                  const perRound = Math.max(
                    1,
                    Math.ceil(spacetimeShot.shot.syndrome.length / spacetimeShot.run.rounds)
                  );
                  const roundIdx = Math.min(
                    spacetimeShot.run.rounds - 1,
                    Math.floor(idx / perRound)
                  );
                  const inRound = roundIdx === activeRound;
                  return (
                    <div
                      key={idx}
                      className="font-mono-num flex h-8 items-center justify-center rounded border text-[10px] transition-opacity"
                      style={{
                        opacity: inRound ? 1 : 0.35,
                        borderColor: bit ? "#FF8B9D" : "var(--dl-border)",
                        backgroundColor: bit ? "rgba(255,139,157,0.28)" : "var(--dl-surface)",
                        color: bit ? "#FF8B9D" : "var(--dl-muted)",
                      }}
                    >
                      D{idx}
                    </div>
                  );
                })}
              </div>
            </div>
          </div>
        ) : (
          <>
            {/* MODE A: Interactive 2D CSS Sandbox */}
            {quantFlipDetected && (
              <div className="flex items-center gap-2 rounded-md border border-[var(--dl-error)]/60 bg-[var(--dl-error)]/15 px-3 py-2 text-xs text-[var(--dl-error)]">
                <AlertTriangle className="h-4 w-4 shrink-0" />
                <span>
                  <strong>Quantization-Induced Logical Flip Detected:</strong> FP32 ONNX decoded
                  cleanly, while INT8-QAT flipped a logical observable. Toggle Drift Overlay below!
                </span>
              </div>
            )}

            {decodeRes?.onnx_notice && (
              <div className="rounded-md border border-[var(--dl-warning)]/40 bg-[var(--dl-warning)]/10 px-3 py-1.5 text-[11px] text-[var(--dl-warning)]">
                {decodeRes.onnx_notice}
              </div>
            )}

            {/* Interactive SVG Sandbox Canvas */}
            {inspectData && sandboxGeom && (
              <div className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2">
                <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2 px-1 text-[11px]">
                  <div className="flex flex-wrap items-center gap-3 text-[var(--dl-muted)]">
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full bg-[#FF8B9D]" /> Injected Error E (
                      <span className="font-mono-num text-[var(--dl-text)]">
                        {errorVec.filter((v) => v === 1).length}
                      </span>
                      )
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded-full border-2 border-[#5BDDC5] bg-transparent" />{" "}
                      Correction C
                    </span>
                    <span className="inline-flex items-center gap-1">
                      <span className="h-2.5 w-2.5 rounded bg-[#F5BB73]" /> Triggered Check (
                      <span className="font-mono-num text-[var(--dl-text)]">
                        {decodeRes?.syndrome.filter((v) => v === 1).length ?? 0}
                      </span>
                      )
                    </span>
                  </div>
                  <div className="flex items-center gap-2">
                    <label className="flex items-center gap-1 text-[11px] text-[var(--dl-muted)]">
                      <span>p:</span>
                      <input
                        type="range"
                        min={0.01}
                        max={0.12}
                        step={0.01}
                        value={noiseP}
                        onChange={(e) => setNoiseP(parseFloat(e.target.value))}
                        className="w-16 accent-[var(--dl-primary)]"
                      />
                    </label>
                    {decodeRes?.posterior_drift_fp32_vs_int8 && (
                      <button
                        onClick={() => setShowDriftOverlay((v) => !v)}
                        className={`rounded border px-2 py-0.5 text-[10px] font-semibold ${
                          showDriftOverlay
                            ? "border-[var(--dl-warning)] bg-[var(--dl-warning)]/20 text-[var(--dl-warning)]"
                            : "border-[var(--dl-border)] text-[var(--dl-muted)]"
                        }`}
                      >
                        |Δp| FP32 vs INT8
                      </button>
                    )}
                  </div>
                </div>

                <svg
                  viewBox={`0 0 ${sandboxGeom.width} ${sandboxGeom.height}`}
                  className="h-[265px] w-full"
                >
                  {inspectData.edges
                    .filter((e) => e.check_type === "Z")
                    .map((e, idx) => {
                      const [x1, y1] = sandboxGeom.dataPts[e.data_idx];
                      const [x2, y2] = sandboxGeom.checkPts[e.check_idx];
                      const synOn = decodeRes?.syndrome[e.check_idx] === 1;
                      const errOn = errorVec[e.data_idx] === 1;
                      return (
                        <line
                          key={idx}
                          x1={x1}
                          y1={y1}
                          x2={x2}
                          y2={y2}
                          stroke={synOn && errOn ? "#FF8B9D" : "#293D54"}
                          strokeOpacity={synOn && errOn ? 0.9 : 0.35}
                          strokeWidth={synOn && errOn ? 1.8 : 0.9}
                        />
                      );
                    })}

                  {/* Z-Checks */}
                  {sandboxGeom.checkPts.map(([cx, cy], ci) => {
                    const active = decodeRes?.syndrome[ci] === 1;
                    const r = inspectData.summary.n > 40 ? 4.5 : 7;
                    return (
                      <rect
                        key={`sc-${ci}`}
                        x={cx - r}
                        y={cy - r}
                        width={r * 2}
                        height={r * 2}
                        rx={2}
                        fill={active ? "#F5BB73" : "#1B2E46"}
                        stroke={active ? "#FFFFFF" : "#293D54"}
                        strokeWidth={active ? 1.6 : 1}
                      />
                    );
                  })}

                  {/* Data Qubits (clickable!) */}
                  {sandboxGeom.dataPts.map(([dx, dy], qi) => {
                    const hasErr = errorVec[qi] === 1;
                    const hasErase = erasureVec[qi] === 1;
                    const hasCorr = selectedOutcome?.correction?.[qi] === 1;
                    const drift = decodeRes?.posterior_drift_fp32_vs_int8?.[qi] ?? 0;
                    const r = inspectData.summary.n > 40 ? 4.5 : 7.5;
                    let fill = "#E8F0FA";
                    if (showDriftOverlay && drift > 0.001) {
                      fill = drift > 0.05 ? "#F5BB73" : "#81A2FF";
                    } else if (hasErr) {
                      fill = "#FF8B9D";
                    } else if (hasErase) {
                      fill = "#F5BB73";
                    }
                    return (
                      <g
                        key={`dq-${qi}`}
                        onClick={() => handleToggleQubit(qi)}
                        className="cursor-pointer"
                      >
                        {hasCorr && (
                          <circle
                            cx={dx}
                            cy={dy}
                            r={r + 3.2}
                            fill="none"
                            stroke="#5BDDC5"
                            strokeWidth={2}
                          />
                        )}
                        <circle
                          cx={dx}
                          cy={dy}
                          r={r}
                          fill={fill}
                          stroke={hasErase ? "#F5BB73" : "#0C1422"}
                          strokeWidth={hasErase ? 2.2 : 1.1}
                        />
                        {inspectData.summary.n <= 25 && (
                          <text
                            x={dx}
                            y={dy + 3}
                            textAnchor="middle"
                            fontSize={8}
                            fill="#0C1422"
                            fontWeight={700}
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {qi}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>
              </div>
            )}

            {/* Side-by-Side Live CPU Decoder Comparison Cards */}
            <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
              {decodeRes?.decoders.map((d) => {
                const active = d.label === selectedDecoderLabel;
                const prettyName: Record<string, string> = {
                  equivariant_mpnn_fp32: "Equiv MPNN · FP32",
                  equivariant_mpnn_int8_qat: "Equiv MPNN · INT8-QAT",
                  equivariant_mpnn_int8_ptq: "Equiv MPNN · INT8-PTQ",
                  equivariant_mpnn_osd_int8: "Equiv+OSD · INT8",
                  bposd: "BP+OSD (Classical)",
                  bplsd: "BP+LSD (Classical)",
                  mwpm: "MWPM (PyMatching)",
                };
                return (
                  <button
                    key={d.label}
                    onClick={() => d.supported && setSelectedDecoderLabel(d.label)}
                    className={`flex flex-col gap-1 rounded-md border p-2.5 text-left text-xs transition-colors ${
                      active
                        ? "border-[var(--dl-primary)] bg-[var(--dl-primary)]/10"
                        : "border-[var(--dl-border)] bg-[var(--dl-canvas)] hover:border-[var(--dl-primary)]/50"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="font-mono-num truncate text-[11px] font-semibold text-[var(--dl-text)]">
                        {prettyName[d.label] ?? d.label}
                      </span>
                      {d.supported ? (
                        d.logical_error ? (
                          <span className="inline-flex items-center gap-0.5 rounded bg-[var(--dl-error)]/20 px-1.5 py-0.5 text-[9.5px] font-bold text-[var(--dl-error)]">
                            <XCircle className="h-2.5 w-2.5" /> FAIL
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-0.5 rounded bg-[var(--dl-success)]/20 px-1.5 py-0.5 text-[9.5px] font-bold text-[var(--dl-success)]">
                            <CheckCircle2 className="h-2.5 w-2.5" /> PASS
                          </span>
                        )
                      ) : (
                        <span className="text-[10px] text-[var(--dl-muted)]">N/A</span>
                      )}
                    </div>
                    {d.supported && (
                      <div className="font-mono-num flex items-center justify-between text-[10.5px] text-[var(--dl-muted)]">
                        <span>{d.latency_us?.toFixed(1)} µs</span>
                        <span>wt(C)={d.correction_weight}</span>
                        {d.bp_converged !== null && d.bp_converged !== undefined && (
                          <span className={d.bp_converged ? "text-[var(--dl-success)]" : "text-[var(--dl-warning)]"}>
                            BP {d.bp_converged ? `✓(${d.bp_iterations})` : "trap"}
                          </span>
                        )}
                      </div>
                    )}
                  </button>
                );
              })}
            </div>
          </>
        )}
      </div>

      {/* RIGHT 5 COLS: Structured Deployment-Budget & Precision Agent Trace Viewer */}
      <div className="flex flex-col gap-3 rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4 xl:col-span-5">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[var(--dl-border)] pb-3">
          <div className="flex items-center gap-2">
            <Bot className="h-4 w-4 text-[var(--dl-primary)]" />
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Deployment-Budget Agent &amp; MCP Traces
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Stateless 5-tool diagnosis · Deterministic Citation Verifier
              </p>
            </div>
          </div>

          <button
            onClick={() => setDiagModalOpen(true)}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-2.5 py-1.5 text-xs font-semibold text-[#0C1422]"
          >
            <Play className="h-3 w-3" />
            Run Diagnosis
          </button>
        </div>

        {/* Trace Switcher */}
        <div className="flex items-center justify-between gap-2 text-xs">
          <select
            value={activeTraceIdx}
            onChange={(e) => {
              setActiveTraceIdx(parseInt(e.target.value, 10));
              setExpandedStep(null);
            }}
            className="font-mono-num flex-1 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
          >
            {traces.map((t, i) => (
              <option key={t.trace_id} value={i}>
                {t.code_preset.toUpperCase()} @ {t.qpu_deadline_us}µs · {t.provider} ({t.trace_id})
              </option>
            ))}
          </select>

          <button
            onClick={() => {
              void navigator.clipboard?.writeText("decoderlab mcp --db bundles/v1_seed/catalog.db");
              setCopiedMcp(true);
              setTimeout(() => setCopiedMcp(false), 1800);
            }}
            className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[11px] text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
            title="Copy local MCP server command"
          >
            <Terminal className="h-3 w-3" />
            {copiedMcp ? "Copied!" : "MCP Cmd"}
          </button>
        </div>

        {activeTrace && (
          <div className="flex flex-1 flex-col gap-3 overflow-y-auto text-xs">
            {/* Citation Verification Banner */}
            <div
              className={`flex items-center justify-between rounded-md border px-3 py-2 text-[11px] ${
                activeTrace.citation_verification.passed
                  ? "border-[var(--dl-success)]/40 bg-[var(--dl-success)]/10 text-[var(--dl-success)]"
                  : "border-[var(--dl-error)]/40 bg-[var(--dl-error)]/10 text-[var(--dl-error)]"
              }`}
            >
              <span className="inline-flex items-center gap-1.5 font-semibold">
                <ShieldCheck className="h-4 w-4" />
                {activeTrace.citation_verification.detail}
              </span>
              <span className="font-mono-num text-[10px]">
                {activeTrace.tool_trace.length} tool steps
              </span>
            </div>

            {/* Executive Summary */}
            <div className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3">
              <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Executive Diagnosis
              </div>
              <p className="leading-relaxed text-[var(--dl-text)]">{activeTrace.summary}</p>
            </div>

            {/* Cited Findings with Clickable Deep-Links */}
            <div className="flex flex-col gap-2">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Grounded Findings
              </div>
              {activeTrace.findings.map((f, idx) => (
                <div
                  key={idx}
                  className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2.5"
                >
                  <div className="mb-1 flex items-center justify-between gap-2">
                    <span className="font-semibold text-[var(--dl-text)]">{f.title}</span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[9.5px] font-bold uppercase ${
                        f.severity === "critical"
                          ? "bg-[var(--dl-error)]/20 text-[var(--dl-error)]"
                          : f.severity === "warning"
                            ? "bg-[var(--dl-warning)]/20 text-[var(--dl-warning)]"
                            : "bg-[var(--dl-primary)]/20 text-[var(--dl-primary)]"
                      }`}
                    >
                      {f.severity}
                    </span>
                  </div>
                  <p className="text-[11px] leading-snug text-[var(--dl-muted)]">{f.evidence}</p>
                  {f.citations.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1.5">
                      {f.citations.map((c, ci) => {
                        const runCite = f.citations.find((x) => x.type === "run_id");
                        const clickable = c.type === "shot_id" && runCite;
                        return (
                          <button
                            key={ci}
                            disabled={!clickable}
                            onClick={() => clickable && void handleJumpCitation(runCite.id, c.id)}
                            className={`font-mono-num rounded border px-1.5 py-0.5 text-[10px] ${
                              clickable
                                ? "cursor-pointer border-[var(--dl-primary)]/60 bg-[var(--dl-primary)]/15 text-[var(--dl-primary)] hover:bg-[var(--dl-primary)]/25"
                                : "border-[var(--dl-border)] bg-[var(--dl-surface)] text-[var(--dl-muted)]"
                            }`}
                          >
                            {c.type}:{c.id} {clickable ? "↗ Load Shot" : ""}
                          </button>
                        );
                      })}
                    </div>
                  )}
                </div>
              ))}
            </div>

            {/* Collapsible Auditable Step-by-Step Tool Trace */}
            <div className="flex flex-col gap-1.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Auditable Tool Execution Trace
              </div>
              {activeTrace.tool_trace.map((step) => {
                const open = expandedStep === step.step_index;
                return (
                  <div
                    key={step.step_index}
                    className="overflow-hidden rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)]"
                  >
                    <button
                      onClick={() => setExpandedStep(open ? null : step.step_index)}
                      className="flex w-full items-center justify-between px-2.5 py-2 text-left hover:bg-[var(--dl-surface-2)]/60"
                    >
                      <div className="flex items-center gap-2">
                        {open ? (
                          <ChevronDown className="h-3.5 w-3.5 text-[var(--dl-muted)]" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5 text-[var(--dl-muted)]" />
                        )}
                        <span className="font-mono-num text-[10px] text-[var(--dl-muted)]">
                          #{step.step_index}
                        </span>
                        <span className="font-mono-num font-semibold text-[var(--dl-success)]">
                          {step.tool_name}
                        </span>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className="rounded bg-[var(--dl-surface)] px-1.5 py-0.5 text-[9.5px] uppercase text-[var(--dl-muted)]">
                          {step.policy_status}
                        </span>
                        <span className="font-mono-num text-[10px] text-[var(--dl-muted)]">
                          {step.duration_ms.toFixed(1)} ms
                        </span>
                      </div>
                    </button>
                    {open && (
                      <div className="border-t border-[var(--dl-border)] bg-[#080E18] p-2.5 text-[10px]">
                        <div className="mb-1 font-semibold text-[var(--dl-primary)]">Arguments</div>
                        <pre className="font-mono-num mb-2 max-h-24 overflow-auto text-[var(--dl-text)]">
                          {JSON.stringify(step.arguments, null, 2)}
                        </pre>
                        <div className="mb-1 font-semibold text-[var(--dl-success)]">
                          Deterministic Tool Output
                        </div>
                        <pre className="font-mono-num max-h-40 overflow-auto text-[var(--dl-muted)]">
                          {JSON.stringify(step.output, null, 2)}
                        </pre>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* Live Diagnosis / BYOK Modal */}
      {diagModalOpen && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-[2px]"
          onClick={() => setDiagModalOpen(false)}
        >
          <div
            className="w-full max-w-md rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-3 flex items-center justify-between border-b border-[var(--dl-border)] pb-2.5">
              <div className="flex items-center gap-2">
                <Cpu className="h-4 w-4 text-[var(--dl-primary)]" />
                <h3 className="text-sm font-bold text-[var(--dl-text)]">
                  Run Stateless Deployment Diagnosis
                </h3>
              </div>
              <button
                onClick={() => setDiagModalOpen(false)}
                className="rounded p-1 text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex flex-col gap-3 text-xs">
              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">Target Code</span>
                <select
                  value={diagCode}
                  onChange={(e) => setDiagCode(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                >
                  <option value="bb72">bb72 [[72, 12, 6]]</option>
                  <option value="bb18">bb18 [[18, 4, 4]]</option>
                  <option value="surface_d3">surface_d3 [[9, 1, 3]]</option>
                </select>
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">QPU Cycle Deadline (µs)</span>
                <input
                  value={diagDeadline}
                  onChange={(e) => setDiagDeadline(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">Custom Diagnostic Question (Optional)</span>
                <input
                  value={diagGoal}
                  onChange={(e) => setDiagGoal(e.target.value)}
                  placeholder="e.g. Can INT8-QAT meet trapped-ion 100us budget with <2% LER loss?"
                  className="rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>

              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">Execution Mode</span>
                <select
                  value={diagProvider}
                  onChange={(e) =>
                    setDiagProvider(
                      e.target.value as "deterministic" | "openai" | "anthropic" | "gemini"
                    )
                  }
                  className="rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                >
                  <option value="deterministic">Deterministic (No API Key Needed)</option>
                  <option value="gemini">Gemini (BYOK — Never Stored)</option>
                  <option value="openai">OpenAI (BYOK — Never Stored)</option>
                  <option value="anthropic">Anthropic (BYOK — Never Stored)</option>
                </select>
              </label>

              {diagProvider !== "deterministic" && (
                <label className="flex flex-col gap-1">
                  <span className="text-[var(--dl-muted)]">Bring-Your-Own API Key</span>
                  <input
                    type="password"
                    value={diagApiKey}
                    onChange={(e) => setDiagApiKey(e.target.value)}
                    placeholder="Used only for this stateless request"
                    className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                  />
                </label>
              )}

              <button
                disabled={diagRunning}
                onClick={() => void handleRunLiveDiagnose()}
                className="mt-1 inline-flex w-full items-center justify-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-3 py-2 font-semibold text-[#0C1422] disabled:opacity-60"
              >
                <Play className="h-3.5 w-3.5" />
                {diagRunning ? "Executing 5 Deterministic Tools..." : "Execute Diagnosis & Verify Citations"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
