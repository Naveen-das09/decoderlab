import { useEffect, useMemo, useRef, useState } from "react";
import type * as echarts from "echarts";
import {
  AlertTriangle,
  Archive,
  ArrowUpRight,
  Check,
  CheckCircle2,
  Copy,
  Download,
  FileCode2,
  FlaskConical,
  Play,
  Table2,
  X,
} from "lucide-react";
import {
  api,
  codeLabel,
  type CodePreset,
  type ExportBundleResponse,
  type GateResult,
  type RunRecord,
} from "../api/client";
import { EChartBox } from "../components/EChartBox";

const SERIES_COLORS: Record<string, string> = {
  "mwpm · classical": "#38BDF8",
  "bposd · classical": "#81A2FF",
  "bplsd · classical": "#F5BB73",
  "equivariant_mpnn · fp32": "#FF8B9D",
  "equivariant_mpnn · int8_ptq": "#FB923C",
  "equivariant_mpnn · int8_qat": "#5BDDC5",
  "equivariant_mpnn_osd · int8_qat": "#C084FC",
};

interface ExperimentPublicationStudioProps {
  theme: "dark" | "light";
  presets: CodePreset[];
  targetCodeId?: string | null;
  autoOpenRunner?: boolean;
  onClearTarget?: () => void;
  onInspectShotInDebugger: (run: RunRecord) => void;
}

export function ExperimentPublicationStudio({
  theme,
  presets,
  targetCodeId,
  autoOpenRunner = false,
  onClearTarget,
  onInspectShotInDebugger,
}: ExperimentPublicationStudioProps) {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [gateG2, setGateG2] = useState<GateResult | null>(null);
  const [suiteFilter, setSuiteFilter] = useState<string>("all");
  const [codeFilter, setCodeFilter] = useState<string>("bb18");
  const [modeFilter, setModeFilter] = useState<string>("code_capacity");
  const [selectedRun, setSelectedRun] = useState<RunRecord | null>(null);

  // Inline Live Experiment Runner state
  const [runnerOpen, setRunnerOpen] = useState<boolean>(false);
  const [expSuite, setExpSuite] = useState("custom_live");
  const [expCode, setExpCode] = useState("bb18");
  const [expMode, setExpMode] = useState<"code_capacity" | "phenomenological" | "circuit_level">(
    "code_capacity"
  );
  const [expNoise, setExpNoise] = useState<"depolarizing" | "z_biased" | "erasure" | "crosstalk">(
    "depolarizing"
  );
  const [expPText, setExpPText] = useState("0.01, 0.03, 0.05");
  const [expEta, setExpEta] = useState("10");
  const [expErasure, setExpErasure] = useState("0.10");
  const [expShots, setExpShots] = useState("150");
  const [expDecoders, setExpDecoders] = useState<string[]>([
    "bposd",
    "bplsd",
    "equivariant_mpnn_fp32",
    "equivariant_mpnn_int8_qat",
  ]);
  const [expRunning, setExpRunning] = useState(false);
  const [expError, setExpError] = useState<string | null>(null);
  const [expBanner, setExpBanner] = useState<string | null>(null);

  // Unified Publication & Export Kit drawer
  const [pubOpen, setPubOpen] = useState(false);
  const [pubTab, setPubTab] = useState<"bundle" | "latex" | "python">("bundle");
  const [exportData, setExportData] = useState<ExportBundleResponse | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const lerChartRef = useRef<echarts.ECharts | null>(null);

  const refreshRuns = async () => {
    const rRes = await api.listRuns();
    setRuns(rRes.runs);
    setGateG2(rRes.gate_g2);
  };

  useEffect(() => {
    void refreshRuns();
  }, []);

  // Respond to "Benchmark This Code ->" handoff from Workspace 01
  useEffect(() => {
    if (!targetCodeId) return;
    setExpCode(targetCodeId);
    setExpSuite(`${targetCodeId}_exp`);
    const hasRuns = runs.some((r) => codeLabel(r.code_config) === targetCodeId);
    if (hasRuns) {
      setCodeFilter(targetCodeId);
    }
    if (autoOpenRunner) {
      setRunnerOpen(true);
    }
    onClearTarget?.();
  }, [targetCodeId, autoOpenRunner, runs, onClearTarget]);

  const availableSuites = useMemo(() => {
    const s = new Set<string>();
    for (const r of runs) s.add(r.suite_id);
    return Array.from(s).sort();
  }, [runs]);

  const availableCodes = useMemo(() => {
    const s = new Set<string>();
    for (const r of runs) {
      if (suiteFilter !== "all" && r.suite_id !== suiteFilter) continue;
      s.add(codeLabel(r.code_config));
    }
    return Array.from(s).sort();
  }, [runs, suiteFilter]);

  useEffect(() => {
    if (availableCodes.length > 0 && !availableCodes.includes(codeFilter)) {
      setCodeFilter(availableCodes[0]);
    }
  }, [availableCodes, codeFilter]);

  const filteredRuns = useMemo(() => {
    return runs.filter(
      (r) =>
        (suiteFilter === "all" || r.suite_id === suiteFilter) &&
        codeLabel(r.code_config) === codeFilter &&
        r.simulation_mode === modeFilter
    );
  }, [runs, suiteFilter, codeFilter, modeFilter]);

  const toggleDecoder = (id: string) => {
    setExpDecoders((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const handleRunLiveExperiment = async () => {
    setExpError(null);
    setExpBanner(null);
    const pVals = expPText
      .split(/[,\s]+/)
      .map((s) => parseFloat(s.trim()))
      .filter((v) => !Number.isNaN(v) && v > 0 && v < 0.5)
      .slice(0, 6);
    if (pVals.length === 0) {
      setExpError("Enter 1 to 6 physical error rates between 0 and 0.5 (e.g. 0.01, 0.03, 0.05).");
      return;
    }
    if (expDecoders.length === 0) {
      setExpError("Select at least one decoder to benchmark.");
      return;
    }
    setExpRunning(true);
    try {
      const res = await api.runExperiment({
        suite_id: expSuite.trim() || "custom_live",
        code_preset: expCode,
        simulation_mode: expMode,
        basis: expNoise === "z_biased" ? "CSS" : "Z",
        rounds: expMode === "code_capacity" ? 1 : 3,
        noise_type: expNoise,
        p_values: pVals,
        eta: parseFloat(expEta) || 1.0,
        p_erasure: expNoise === "erasure" ? parseFloat(expErasure) || 0.1 : 0.0,
        p_crosstalk: expNoise === "crosstalk" ? 0.04 : 0.0,
        decoders: expDecoders,
        shots_per_point: Math.min(1000, Math.max(20, parseInt(expShots, 10) || 150)),
        seed: Math.floor(Math.random() * 10000),
      });
      await refreshRuns();
      setSuiteFilter(res.suite_id);
      setCodeFilter(expCode);
      setModeFilter(expMode);
      setSelectedRun(null);
      setExpBanner(
        `Sweep finished: created ${res.created_count} validated run(s) in suite "${res.suite_id}" (${expCode}, ${expNoise}).`
      );
      setRunnerOpen(false);
    } catch (e) {
      setExpError(e instanceof Error ? e.message : "Live sweep failed");
    } finally {
      setExpRunning(false);
    }
  };

  const protocolWarning = useMemo(() => {
    const bases = new Set(filteredRuns.map((r) => r.basis));
    const rounds = new Set(filteredRuns.map((r) => r.rounds));
    const diffs: string[] = [];
    if (bases.size > 1) diffs.push("basis");
    if (rounds.size > 1) diffs.push("rounds");
    return diffs.length > 0 ? `Unmatched protocol across overlaid runs: ${diffs.join(", ")}` : null;
  }, [filteredRuns]);

  const isDark = theme === "dark";
  const axisColor = isDark ? "#8CA1BE" : "#475569";
  const gridColor = isDark ? "#1E3048" : "#E2E8F0";

  const lerOption = useMemo(() => {
    const grouped = new Map<string, RunRecord[]>();
    for (const r of filteredRuns) {
      const prec = String(r.decoder_config.params?.precision ?? "classical");
      const key = `${r.decoder_config.name} · ${prec}`;
      const list = grouped.get(key) ?? [];
      list.push(r);
      grouped.set(key, list);
    }

    const series: echarts.SeriesOption[] = [];
    for (const [label, pts] of grouped.entries()) {
      pts.sort((a, b) => a.noise_config.p - b.noise_config.p);
      const color = SERIES_COLORS[label] ?? "#81A2FF";
      series.push({
        name: label,
        type: "line",
        smooth: false,
        symbolSize: 8,
        lineStyle: { width: 2.2, color },
        itemStyle: { color },
        data: pts.map((r) => {
          const yVal =
            r.is_upper_bound && r.upper_bound
              ? r.upper_bound
              : Math.max(r.logical_error_rate, 1e-5);
          return {
            value: [r.noise_config.p, yVal],
            symbol: r.is_upper_bound ? "triangle" : "circle",
            symbolRotate: r.is_upper_bound ? 180 : 0,
            run: r,
          };
        }),
      });
    }

    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        backgroundColor: isDark ? "#152437" : "#FFFFFF",
        borderColor: isDark ? "#293D54" : "#CBD5E1",
        textStyle: { color: isDark ? "#E8F0FA" : "#0F172A", fontSize: 11 },
        formatter: (params: { data?: { run?: RunRecord } }) => {
          const r = params.data?.run;
          if (!r) return "";
          const prec = String(r.decoder_config.params?.precision ?? "classical");
          const lerStr = r.is_upper_bound
            ? `< ${r.upper_bound?.toExponential(2)} (95% UB)`
            : `${r.logical_error_rate.toExponential(3)} [${r.ci_low.toExponential(2)}, ${r.ci_high.toExponential(2)}]`;
          return `
            <div style="font-family:JetBrains Mono,monospace">
              <strong>${r.decoder_config.name} (${prec})</strong><br/>
              p = ${r.noise_config.p} · shots = ${r.num_shots} · basis = ${r.basis}<br/>
              Block LER: ${lerStr}<br/>
              p99 latency: ${r.latency.p99_us.toFixed(1)} µs
            </div>`;
        },
      },
      legend: {
        top: 0,
        textStyle: { color: axisColor, fontSize: 10 },
      },
      grid: { left: 58, right: 20, top: 56, bottom: 42 },
      xAxis: {
        type: "value",
        name: "Physical error probability p",
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: { color: axisColor, fontSize: 10, fontFamily: "JetBrains Mono" },
        splitLine: { lineStyle: { color: gridColor, type: "dashed" } },
      },
      yAxis: {
        type: "log",
        min: 1e-4,
        max: 1,
        name: "Block LER (pL)",
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: {
          color: axisColor,
          fontSize: 10,
          fontFamily: "JetBrains Mono",
          formatter: (v: number) => v.toExponential(0),
        },
        splitLine: { lineStyle: { color: gridColor } },
      },
      series,
    };
  }, [filteredRuns, isDark, axisColor, gridColor]);

  const openPublicationKit = async () => {
    setPubOpen(true);
    setPubTab("bundle");
    const res = await api.exportBundle({
      run_ids: filteredRuns.map((r) => r.run_id),
      title: `DecoderLab Block LER — ${codeFilter.toUpperCase()} (${modeFilter})`,
    });
    setExportData(res);
  };

  const downloadText = (filename: string, content: string, mime = "text/plain") => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadJournalLightSvg = () => {
    const chart = lerChartRef.current;
    if (!chart) return;
    const rawSvg = chart.renderToSVGString();
    const lightSvg = rawSvg
      .replace(/fill="#0C1422"/gi, 'fill="#FFFFFF"')
      .replace(/fill="transparent"/gi, 'fill="#FFFFFF"')
      .replace(/fill="#8CA1BE"/gi, 'fill="#1E293B"')
      .replace(/stroke="#1E3048"/gi, 'stroke="#E2E8F0"');
    downloadText(`decoderlab_${codeFilter}_${modeFilter}_journal_light.svg`, lightSvg, "image/svg+xml");
  };

  const copyText = (key: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1800);
  };

  return (
    <div className="flex flex-col gap-4">
      {/* Clean Single-Row Filter & Action Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] px-4 py-3">
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <label className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Suite
            </span>
            <select
              value={suiteFilter}
              onChange={(e) => {
                setSuiteFilter(e.target.value);
                setSelectedRun(null);
              }}
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-text)]"
            >
              <option value="all">all suites</option>
              {availableSuites.map((s) => (
                <option key={s} value={s}>
                  {s}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Code
            </span>
            <select
              value={codeFilter}
              onChange={(e) => {
                setCodeFilter(e.target.value);
                setSelectedRun(null);
              }}
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-text)]"
            >
              {availableCodes.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>

          <label className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Protocol
            </span>
            <select
              value={modeFilter}
              onChange={(e) => {
                setModeFilter(e.target.value);
                setSelectedRun(null);
              }}
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-text)]"
            >
              <option value="code_capacity">code_capacity</option>
              <option value="phenomenological">phenomenological</option>
              <option value="circuit_level">circuit_level</option>
            </select>
          </label>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => {
              setExpError(null);
              setRunnerOpen((v) => !v);
            }}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold transition-opacity hover:opacity-90 ${
              runnerOpen
                ? "border border-[var(--dl-success)] bg-[var(--dl-success)]/15 text-[var(--dl-success)]"
                : "bg-[var(--dl-success)] text-[#0C1422]"
            }`}
          >
            <FlaskConical className="h-3.5 w-3.5" />
            {runnerOpen ? "Close Experiment Builder" : "+ New Experiment"}
          </button>

          <button
            onClick={() => void openPublicationKit()}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-3 py-1.5 text-xs font-semibold text-[#0C1422] transition-opacity hover:opacity-90"
          >
            <Download className="h-3.5 w-3.5" />
            Publication &amp; Export Kit
          </button>
        </div>
      </div>

      {/* Inline Collapsible Live Experiment Runner */}
      {runnerOpen && (
        <div className="rounded-lg border border-[var(--dl-success)]/45 bg-[var(--dl-surface)] p-4">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--dl-border)] pb-2.5">
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Live Custom QEC Experiment Runner
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Simulates Stim noise circuits, enforces Gates G0–G3, runs selected classical &amp; ONNX decoders on CPU, and saves to SQLite.
              </p>
            </div>
            <button
              onClick={() => void handleRunLiveExperiment()}
              disabled={expRunning}
              className="inline-flex items-center gap-1.5 rounded-md bg-[var(--dl-success)] px-4 py-1.5 text-xs font-semibold text-[#0C1422] hover:opacity-90 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {expRunning ? "Running Live Sweep..." : "Run Live Sweep on CPU"}
            </button>
          </div>

          <div className="grid grid-cols-1 gap-3 text-xs md:grid-cols-3 lg:grid-cols-6">
            <label className="flex flex-col gap-1">
              <span className="text-[var(--dl-muted)]">Suite Name</span>
              <input
                value={expSuite}
                onChange={(e) => setExpSuite(e.target.value)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>

            <label className="flex flex-col gap-1 lg:col-span-2">
              <span className="text-[var(--dl-muted)]">Code (Built-in or Saved Custom)</span>
              <select
                value={expCode}
                onChange={(e) => setExpCode(e.target.value)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              >
                {presets.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.is_custom ? `[custom] ${p.label}` : p.label}
                  </option>
                ))}
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[var(--dl-muted)]">Protocol Mode</span>
              <select
                value={expMode}
                onChange={(e) =>
                  setExpMode(
                    e.target.value as "code_capacity" | "phenomenological" | "circuit_level"
                  )
                }
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              >
                <option value="code_capacity">code_capacity</option>
                <option value="phenomenological">phenomenological (3 rds)</option>
                <option value="circuit_level">circuit_level (Surface)</option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[var(--dl-muted)]">Noise Channel</span>
              <select
                value={expNoise}
                onChange={(e) =>
                  setExpNoise(
                    e.target.value as "depolarizing" | "z_biased" | "erasure" | "crosstalk"
                  )
                }
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              >
                <option value="depolarizing">Depolarizing</option>
                <option value="z_biased">Z-Biased (dual X+Z)</option>
                <option value="erasure">Heralded Erasure</option>
                <option value="crosstalk">Crosstalk</option>
              </select>
            </label>

            <label className="flex flex-col gap-1">
              <span className="text-[var(--dl-muted)]">Shots / Point</span>
              <input
                value={expShots}
                onChange={(e) => setExpShots(e.target.value)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>
          </div>

          <div className="mt-3 grid grid-cols-1 gap-3 text-xs md:grid-cols-12">
            <label className="flex flex-col gap-1 md:col-span-4">
              <span className="text-[var(--dl-muted)]">Physical Error Sweep p (comma-separated)</span>
              <input
                value={expPText}
                onChange={(e) => setExpPText(e.target.value)}
                placeholder="0.01, 0.03, 0.05"
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>

            {expNoise === "z_biased" && (
              <label className="flex flex-col gap-1 md:col-span-2">
                <span className="text-[var(--dl-muted)]">Z-Bias η</span>
                <input
                  value={expEta}
                  onChange={(e) => setExpEta(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>
            )}

            {expNoise === "erasure" && (
              <label className="flex flex-col gap-1 md:col-span-2">
                <span className="text-[var(--dl-muted)]">Erasure Rate</span>
                <input
                  value={expErasure}
                  onChange={(e) => setExpErasure(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>
            )}

            <div className="flex flex-col gap-1 md:col-span-6">
              <span className="text-[var(--dl-muted)]">Decoders to Benchmark</span>
              <div className="flex flex-wrap gap-1.5">
                {[
                  { id: "bposd", label: "BP+OSD" },
                  { id: "bplsd", label: "BP+LSD" },
                  { id: "mwpm", label: "MWPM (Surface)" },
                  { id: "equivariant_mpnn_fp32", label: "Equiv FP32" },
                  { id: "equivariant_mpnn_int8_qat", label: "Equiv INT8-QAT" },
                  { id: "equivariant_mpnn_osd_int8", label: "Equiv+OSD INT8" },
                ].map((d) => {
                  const active = expDecoders.includes(d.id);
                  return (
                    <button
                      key={d.id}
                      type="button"
                      onClick={() => toggleDecoder(d.id)}
                      className={`rounded-md border px-2.5 py-1 text-[11px] font-medium transition-colors ${
                        active
                          ? "border-[var(--dl-primary)] bg-[var(--dl-primary)]/15 text-[var(--dl-primary)]"
                          : "border-[var(--dl-border)] bg-[var(--dl-canvas)] text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                      }`}
                    >
                      {d.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>

          {expError && (
            <div className="mt-3 rounded border border-[var(--dl-error)]/40 bg-[var(--dl-error)]/10 px-3 py-2 text-[11px] text-[var(--dl-error)]">
              {expError}
            </div>
          )}
        </div>
      )}

      {expBanner && (
        <div className="flex items-center justify-between rounded-lg border border-[var(--dl-success)]/50 bg-[var(--dl-success)]/10 px-4 py-2 text-xs text-[var(--dl-success)]">
          <span className="inline-flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            {expBanner}
          </span>
          <button
            onClick={() => setExpBanner(null)}
            className="text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {(protocolWarning || (gateG2 && !gateG2.passed && filteredRuns.length === 0)) && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--dl-warning)]/50 bg-[var(--dl-warning)]/10 px-4 py-2 text-xs text-[var(--dl-warning)]">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{protocolWarning ?? gateG2?.detail}</span>
        </div>
      )}

      {/* Main Plot + Point Inspector Row */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4 xl:col-span-8">
          <div className="mb-1 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Block Logical Failure Probability ({codeFilter.toUpperCase()})
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Click any dot to inspect Wilson 95% CI, circuit SHA-256 hash &amp; failed shots · ▼ marks zero-failure 95% upper bound
              </p>
            </div>
            <span className="font-mono-num rounded bg-[var(--dl-canvas)] px-2 py-0.5 text-[10px] text-[var(--dl-success)]">
              {filteredRuns.length} validated pts
            </span>
          </div>
          <EChartBox
            option={lerOption}
            height={320}
            renderer="svg"
            chartRefOut={(inst) => {
              lerChartRef.current = inst;
            }}
            onPointClick={(p) => {
              const run = (p as { data?: { run?: RunRecord } })?.data?.run;
              if (run) setSelectedRun(run);
            }}
          />
        </div>

        <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4 xl:col-span-4">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[var(--dl-text)]">Point Inspector</h2>
            {selectedRun && (
              <span className="inline-flex items-center gap-1 rounded bg-[var(--dl-success)]/15 px-2 py-0.5 text-[10px] font-semibold text-[var(--dl-success)]">
                <CheckCircle2 className="h-3 w-3" />
                G0–G3 Validated
              </span>
            )}
          </div>

          {!selectedRun ? (
            <div className="flex h-[270px] flex-col items-center justify-center rounded-md border border-dashed border-[var(--dl-border)] p-6 text-center text-xs text-[var(--dl-muted)]">
              Click any point on the Block LER plot (or any row in the benchmark table below) to inspect Wilson 95% CIs, circuit hashes, and deep-link failed shots into the Live Debugger.
            </div>
          ) : (
            <div className="flex flex-col gap-2.5 text-xs">
              <div>
                <div className="text-[11px] text-[var(--dl-muted)]">
                  {selectedRun.decoder_config.name} ·{" "}
                  {String(selectedRun.decoder_config.params?.precision ?? "classical")} · p ={" "}
                  {selectedRun.noise_config.p}
                </div>
                <div className="font-mono-num mt-0.5 text-2xl font-bold text-[var(--dl-primary)]">
                  {selectedRun.is_upper_bound && selectedRun.upper_bound
                    ? `< ${(selectedRun.upper_bound * 100).toFixed(2)}%`
                    : `${(selectedRun.logical_error_rate * 100).toFixed(2)}%`}
                </div>
                <div className="font-mono-num text-[11px] text-[var(--dl-muted)]">
                  95% Wilson CI: [{(selectedRun.ci_low * 100).toFixed(2)}%,{" "}
                  {(selectedRun.ci_high * 100).toFixed(2)}%]
                </div>
              </div>

              <div className="grid grid-cols-2 gap-y-1.5 rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2.5 text-[11px]">
                <span className="text-[var(--dl-muted)]">Logical Fails</span>
                <span className="font-mono-num text-right text-[var(--dl-text)]">
                  {selectedRun.num_logical_errors} / {selectedRun.num_shots}
                </span>
                <span className="text-[var(--dl-muted)]">Noise / Basis</span>
                <span className="font-mono-num text-right text-[var(--dl-text)]">
                  {selectedRun.noise_config.noise_type} · {selectedRun.basis}
                </span>
                <span className="text-[var(--dl-muted)]">p99 Latency</span>
                <span className="font-mono-num text-right text-[var(--dl-warning)]">
                  {selectedRun.latency.p99_us.toFixed(1)} µs
                </span>
                <span className="text-[var(--dl-muted)]">Circuit Hash</span>
                <span className="font-mono-num text-right text-[var(--dl-text)]">
                  {selectedRun.circuit_hash.slice(0, 12)}
                </span>
              </div>

              <button
                onClick={() => onInspectShotInDebugger(selectedRun)}
                className="mt-1 inline-flex w-full items-center justify-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-3 py-2 text-xs font-semibold text-[#0C1422] transition-opacity hover:opacity-90"
              >
                Inspect Failed Shot in Live Debugger
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Benchmark Results Table */}
      <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Table2 className="h-4 w-4 text-[var(--dl-primary)]" />
            <h2 className="text-sm font-semibold text-[var(--dl-text)]">
              Validated Benchmark Table ({codeFilter.toUpperCase()} · {modeFilter})
            </h2>
          </div>
          <a
            href={api.bundleDownloadUrl(suiteFilter)}
            download
            className="inline-flex items-center gap-1.5 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1 text-[11px] font-medium text-[var(--dl-text)] hover:border-[var(--dl-primary)] hover:text-[var(--dl-primary)]"
          >
            <Archive className="h-3.5 w-3.5" />
            Quick Download Bundle (.zip)
          </a>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--dl-border)] text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                <th className="pb-2">Decoder</th>
                <th className="pb-2">Precision</th>
                <th className="pb-2">Noise</th>
                <th className="pb-2">Basis</th>
                <th className="pb-2">p</th>
                <th className="pb-2">Block LER (95% CI)</th>
                <th className="pb-2">
                  p99 <span className="normal-case">(µs)</span>
                </th>
                <th className="pb-2 text-right">Shot Debug</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--dl-border)]/50">
              {filteredRuns
                .slice()
                .sort(
                  (a, b) =>
                    a.noise_config.p - b.noise_config.p ||
                    a.decoder_config.name.localeCompare(b.decoder_config.name)
                )
                .map((r) => {
                  const prec = String(r.decoder_config.params?.precision ?? "classical");
                  const isSel = selectedRun?.run_id === r.run_id;
                  return (
                    <tr
                      key={r.run_id}
                      onClick={() => setSelectedRun(r)}
                      className={`cursor-pointer transition-colors hover:bg-[var(--dl-canvas)]/70 ${
                        isSel ? "bg-[var(--dl-primary)]/10" : ""
                      }`}
                    >
                      <td className="font-mono-num py-2 font-medium text-[var(--dl-text)]">
                        {r.decoder_config.name}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-muted)]">{prec}</td>
                      <td className="font-mono-num py-2 text-[var(--dl-muted)]">
                        {r.noise_config.noise_type}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-muted)]">{r.basis}</td>
                      <td className="font-mono-num py-2 text-[var(--dl-text)]">
                        {r.noise_config.p}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-primary)]">
                        {r.is_upper_bound && r.upper_bound
                          ? `< ${(r.upper_bound * 100).toFixed(2)}% (UB)`
                          : `${(r.logical_error_rate * 100).toFixed(2)}% [${(r.ci_low * 100).toFixed(1)}–${(r.ci_high * 100).toFixed(1)}%]`}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-warning)]">
                        {r.latency.p99_us.toFixed(1)}
                      </td>
                      <td className="py-2 text-right">
                        <button
                          onClick={(e) => {
                            e.stopPropagation();
                            onInspectShotInDebugger(r);
                          }}
                          className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] px-2 py-0.5 text-[11px] text-[var(--dl-primary)] hover:border-[var(--dl-primary)]"
                        >
                          Debug →
                        </button>
                      </td>
                    </tr>
                  );
                })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Unified Publication & Reproducible Export Kit Drawer */}
      {pubOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-[2px]"
          onClick={() => setPubOpen(false)}
        >
          <div
            className="flex h-full w-full max-w-lg flex-col border-l border-[var(--dl-border)] bg-[var(--dl-surface)] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between border-b border-[var(--dl-border)] pb-3">
              <div>
                <h3 className="text-sm font-bold text-[var(--dl-text)]">
                  Publication &amp; Reproducible Bundle Kit
                </h3>
                <p className="text-[11px] text-[var(--dl-muted)]">
                  Paper-ready SVG, LaTeX tables, Python regen script, and SHA-256 verified ZIP archive
                </p>
              </div>
              <button
                onClick={() => setPubOpen(false)}
                className="rounded p-1 text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mb-4 inline-flex rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5 text-xs">
              {(
                [
                  { id: "bundle", label: "1. Figure & ZIP Bundle" },
                  { id: "latex", label: "2. LaTeX Table" },
                  { id: "python", label: "3. Python & CSV" },
                ] as const
              ).map((t) => (
                <button
                  key={t.id}
                  onClick={() => setPubTab(t.id)}
                  className={`flex-1 rounded px-2.5 py-1.5 font-medium transition-colors ${
                    pubTab === t.id
                      ? "bg-[var(--dl-primary)] font-semibold text-[#0C1422]"
                      : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {!exportData ? (
              <div className="py-12 text-center text-xs text-[var(--dl-muted)]">
                Preparing publication artifacts...
              </div>
            ) : (
              <div className="flex flex-1 flex-col gap-3 overflow-y-auto text-xs">
                {pubTab === "bundle" && (
                  <>
                    <div className="rounded-md border border-[var(--dl-success)]/40 bg-[var(--dl-success)]/10 p-3 text-[11px] text-[var(--dl-success)]">
                      Gate G2 Protocol Check: {exportData.gate_g2.detail}
                    </div>

                    <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3.5">
                      <div className="mb-1 font-semibold text-[var(--dl-text)]">
                        Journal-Light Vector Figure (.svg)
                      </div>
                      <p className="mb-3 text-[11px] text-[var(--dl-muted)]">
                        Exports the active Block LER plot converted to crisp white-background print styling for IEEE / PRX / Nature Quantum Information manuscripts.
                      </p>
                      <button
                        onClick={downloadJournalLightSvg}
                        className="inline-flex items-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-3 py-1.5 text-xs font-semibold text-[#0C1422]"
                      >
                        <Download className="h-3.5 w-3.5" />
                        Download White-Theme SVG
                      </button>
                    </div>

                    <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3.5">
                      <div className="mb-1 font-semibold text-[var(--dl-text)]">
                        Complete Reproducible Experiment Bundle (.zip)
                      </div>
                      <p className="mb-3 text-[11px] text-[var(--dl-muted)]">
                        Packages <code>catalog.db</code>, Parquet shot reservoirs, ONNX checkpoints, <code>custom_codes.json</code>, <code>table.tex</code>, <code>reproduce.py</code>, and <code>bundle_manifest.json</code> with SHA-256 checksums for supplementary material or Zenodo.
                      </p>
                      <a
                        href={api.bundleDownloadUrl(suiteFilter)}
                        download
                        className="inline-flex items-center gap-1.5 rounded-md bg-[var(--dl-success)] px-3 py-1.5 text-xs font-semibold text-[#0C1422]"
                      >
                        <Archive className="h-3.5 w-3.5" />
                        Download Reproducible Bundle (.zip)
                      </a>
                    </div>
                  </>
                )}

                {pubTab === "latex" && (
                  <div className="flex flex-1 flex-col gap-2">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-[var(--dl-text)]">
                        Ready-to-paste LaTeX Table
                      </span>
                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={() => copyText("latex", exportData.latex_table ?? "")}
                          className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] px-2.5 py-1 text-[11px] text-[var(--dl-text)] hover:border-[var(--dl-primary)]"
                        >
                          {copiedKey === "latex" ? (
                            <Check className="h-3.5 w-3.5 text-[var(--dl-success)]" />
                          ) : (
                            <Copy className="h-3.5 w-3.5" />
                          )}
                          {copiedKey === "latex" ? "Copied" : "Copy LaTeX"}
                        </button>
                        <button
                          onClick={() =>
                            downloadText(
                              `decoderlab_${codeFilter}_table.tex`,
                              exportData.latex_table ?? "",
                              "application/x-tex"
                            )
                          }
                          className="inline-flex items-center gap-1 rounded bg-[var(--dl-primary)] px-2.5 py-1 text-[11px] font-semibold text-[#0C1422]"
                        >
                          <Download className="h-3.5 w-3.5" />
                          .tex
                        </button>
                      </div>
                    </div>
                    <pre className="font-mono-num flex-1 overflow-auto rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3 text-[10px] leading-relaxed text-[var(--dl-text)]">
                      {exportData.latex_table}
                    </pre>
                  </div>
                )}

                {pubTab === "python" && (
                  <div className="flex flex-1 flex-col gap-2">
                    <div className="flex items-center justify-between">
                      <span className="font-semibold text-[var(--dl-text)]">
                        Standalone Regeneration Script &amp; Raw CSV
                      </span>
                      <div className="flex items-center gap-1.5">
                        <button
                          onClick={() =>
                            downloadText(`reproduce_${codeFilter}.py`, exportData.python_script)
                          }
                          className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] px-2.5 py-1 text-[11px] text-[var(--dl-text)] hover:border-[var(--dl-primary)]"
                        >
                          <FileCode2 className="h-3.5 w-3.5" />
                          Download .py
                        </button>
                        <button
                          onClick={() =>
                            downloadText(
                              `decoderlab_${codeFilter}_runs.csv`,
                              exportData.csv,
                              "text/csv"
                            )
                          }
                          className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] px-2.5 py-1 text-[11px] text-[var(--dl-text)] hover:border-[var(--dl-primary)]"
                        >
                          <Download className="h-3.5 w-3.5" />
                          Download .csv
                        </button>
                      </div>
                    </div>
                    <pre className="font-mono-num flex-1 overflow-auto rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3 text-[10px] leading-relaxed text-[var(--dl-text)]">
                      {exportData.python_script}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
