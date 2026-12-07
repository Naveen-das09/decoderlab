import { useEffect, useMemo, useRef, useState } from "react";
import type * as echarts from "echarts";
import {
  AlertTriangle,
  Archive,
  ArrowUpRight,
  CheckCircle2,
  Download,
  FileCode2,
  FlaskConical,
  Play,
  X,
} from "lucide-react";
import {
  api,
  codeLabel,
  type CodePreset,
  type ExportBundleResponse,
  type GateResult,
  type LatencyProfile,
  type QuantFlipRecord,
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

interface QuantLatencyArenaProps {
  theme: "dark" | "light";
  presets: CodePreset[];
  onInspectShotInDebugger: (run: RunRecord) => void;
  onInspectFlipInDebugger: (flip: QuantFlipRecord) => void;
}

export function QuantLatencyArena({
  theme,
  presets,
  onInspectShotInDebugger,
  onInspectFlipInDebugger,
}: QuantLatencyArenaProps) {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [gateG2, setGateG2] = useState<GateResult | null>(null);
  const [profiles, setProfiles] = useState<LatencyProfile[]>([]);
  const [quantFlips, setQuantFlips] = useState<QuantFlipRecord[]>([]);
  const [codeFilter, setCodeFilter] = useState<string>("bb18");
  const [suiteFilter, setSuiteFilter] = useState<string>("all");
  const [modeFilter, setModeFilter] = useState<string>("code_capacity");
  const [batchSize, setBatchSize] = useState<number>(1);
  const [deadlineKey, setDeadlineKey] = useState<"superconducting" | "trapped_ion" | "neutral_atom">(
    "trapped_ion"
  );
  const [selectedRun, setSelectedRun] = useState<RunRecord | null>(null);
  const [exportOpen, setExportOpen] = useState(false);
  const [exportData, setExportData] = useState<ExportBundleResponse | null>(null);

  // Live Custom Experiment Builder Drawer state
  const [expDrawerOpen, setExpDrawerOpen] = useState(false);
  const [expSuite, setExpSuite] = useState("custom_live");
  const [expCode, setExpCode] = useState("bb18");
  const [expMode, setExpMode] = useState<"code_capacity" | "phenomenological" | "circuit_level">(
    "code_capacity"
  );
  const [expNoise, setExpNoise] = useState<"depolarizing" | "z_biased" | "erasure" | "crosstalk">(
    "z_biased"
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

  const lerChartRef = useRef<echarts.ECharts | null>(null);

  const refreshData = async () => {
    const [rRes, lRes, qRes] = await Promise.all([
      api.listRuns(),
      api.listLatency(),
      api.listQuantFlips(),
    ]);
    setRuns(rRes.runs);
    setGateG2(rRes.gate_g2);
    setProfiles(lRes.profiles);
    setQuantFlips(qRes.quant_flips);
  };

  useEffect(() => {
    void refreshData();
  }, []);

  const availableSuites = useMemo(
    () => Array.from(new Set(runs.map((r) => r.suite_id))).sort(),
    [runs]
  );

  const availableCodes = useMemo(
    () => Array.from(new Set(runs.map((r) => codeLabel(r.code_config)))).sort(),
    [runs]
  );

  const filteredRuns = useMemo(
    () =>
      runs.filter(
        (r) =>
          (suiteFilter === "all" || r.suite_id === suiteFilter) &&
          codeLabel(r.code_config) === codeFilter &&
          r.simulation_mode === modeFilter
      ),
    [runs, suiteFilter, codeFilter, modeFilter]
  );

  const handleRunCustomExperiment = async () => {
    setExpRunning(true);
    setExpError(null);
    try {
      const pVals = expPText
        .split(",")
        .map((s) => parseFloat(s.trim()))
        .filter((v) => !Number.isNaN(v) && v >= 0 && v <= 0.5);
      if (pVals.length === 0) throw new Error("Enter at least one valid p value in [0, 0.5].");
      const res = await api.runExperiment({
        suite_id: expSuite.trim() || "custom_live",
        code_preset: expCode,
        simulation_mode: expMode,
        basis: "Z",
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
      await refreshData();
      setSuiteFilter(res.suite_id);
      setCodeFilter(expCode);
      setModeFilter(expMode);
      setExpBanner(
        `Live sweep complete: created ${res.created_count} validated run(s) in suite "${res.suite_id}" (${expNoise}).`
      );
      setExpDrawerOpen(false);
    } catch (e) {
      setExpError(e instanceof Error ? e.message : "Experiment failed");
    } finally {
      setExpRunning(false);
    }
  };

  // Check protocol matching on currently displayed runs
  const protocolWarning = useMemo(() => {
    const bases = new Set(filteredRuns.map((r) => r.basis));
    const rounds = new Set(filteredRuns.map((r) => r.rounds));
    const diffs: string[] = [];
    if (bases.size > 1) diffs.push("basis");
    if (rounds.size > 1) diffs.push("rounds");
    return diffs.length > 0 ? `Unmatched protocol across overlaid runs: ${diffs.join(", ")}` : null;
  }, [filteredRuns]);

  const deadlineUs =
    deadlineKey === "superconducting" ? 1.0 : deadlineKey === "trapped_ion" ? 100.0 : 1000.0;

  const isDark = theme === "dark";
  const axisColor = isDark ? "#8CA1BE" : "#475569";
  const gridColor = isDark ? "#1E3048" : "#E2E8F0";

  // Primary Chart: Block Logical Error Rate vs Physical Error Rate (log y)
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
          const yVal = r.is_upper_bound && r.upper_bound ? r.upper_bound : Math.max(r.logical_error_rate, 1e-5);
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
              p = ${r.noise_config.p} · shots = ${r.num_shots}<br/>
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

  // Secondary Chart: Accuracy (at p=0.04) vs Batch-Size p99 Latency Pareto Frontier
  const paretoOption = useMemo(() => {
    const codeProfs = profiles.filter(
      (p) => codeLabel(p.code_config) === codeFilter && p.batch_size === batchSize
    );
    const refRuns = filteredRuns.filter((r) => Math.abs(r.noise_config.p - 0.04) < 0.005);
    const lerByKey = new Map<string, number>();
    for (const r of refRuns) {
      const prec = String(r.decoder_config.params?.precision ?? "classical");
      lerByKey.set(`${r.decoder_config.name}:${prec}`, Math.max(r.logical_error_rate, 1e-4));
    }

    const shortLabel = (dec: string, prec: string) => {
      if (dec === "bposd") return "BP+OSD";
      if (dec === "bplsd") return "BP+LSD";
      if (dec === "mwpm") return "MWPM";
      if (dec === "equivariant_mpnn") return `Equiv ${prec.toUpperCase()}`;
      return `${dec} ${prec}`;
    };

    const scatterPts = codeProfs.map((p) => {
      const key = `${p.decoder_name}:${p.precision}`;
      const ler = lerByKey.get(key) ?? 0.05;
      const color = SERIES_COLORS[`${p.decoder_name} · ${p.precision}`] ?? "#81A2FF";
      return {
        name: shortLabel(p.decoder_name, p.precision),
        value: [Math.max(p.latency.p99_us, 0.5), ler],
        itemStyle: { color },
        profile: p,
      };
    });

    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        backgroundColor: isDark ? "#152437" : "#FFFFFF",
        borderColor: isDark ? "#293D54" : "#CBD5E1",
        textStyle: { color: isDark ? "#E8F0FA" : "#0F172A", fontSize: 11 },
        formatter: (params: { data?: { profile?: LatencyProfile; value?: number[] } }) => {
          const p = params.data?.profile;
          if (!p) return "";
          const ratio = p.latency.p99_us / (p.rounds * deadlineUs);
          return `
            <div style="font-family:JetBrains Mono,monospace">
              <strong>${p.decoder_name} (${p.precision})</strong><br/>
              Runtime: ${p.runtime} · batch=${p.batch_size}<br/>
              p50=${p.latency.p50_us.toFixed(1)} µs · <b>p99=${p.latency.p99_us.toFixed(1)} µs</b><br/>
              Size: ${p.model_size_kb.toFixed(1)} KB<br/>
              Backlog ratio: <span style="color:${ratio <= 1 ? "#5BDDC5" : "#FF8B9D"}">${ratio.toFixed(3)}×</span>
            </div>`;
        },
      },
      grid: { left: 56, right: 24, top: 34, bottom: 42 },
      xAxis: {
        type: "log",
        min: 0.8,
        max: 2000,
        name: `Batch-${batchSize} p99 Latency (µs, log)`,
        nameLocation: "middle",
        nameGap: 26,
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: { color: axisColor, fontSize: 10, fontFamily: "JetBrains Mono" },
        splitLine: { lineStyle: { color: gridColor, type: "dashed" } },
      },
      yAxis: {
        type: "log",
        min: 1e-3,
        max: 1,
        name: "Block LER @ p=4%",
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: {
          color: axisColor,
          fontSize: 10,
          fontFamily: "JetBrains Mono",
          formatter: (v: number) => v.toExponential(0),
        },
        splitLine: { lineStyle: { color: gridColor } },
      },
      series: [
        {
          type: "scatter",
          symbolSize: 12,
          label: {
            show: true,
            position: "top",
            distance: 6,
            formatter: "{b}",
            color: axisColor,
            fontSize: 9.5,
            fontFamily: "JetBrains Mono",
          },
          labelLayout: {
            moveOverlap: "shiftY",
          },
          data: scatterPts,
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: "#F5BB73", type: "dashed", width: 1.5 },
            label: {
              formatter: `${deadlineKey.replace("_", "-")} (${deadlineUs} µs)`,
              color: "#F5BB73",
              fontSize: 10,
              fontFamily: "JetBrains Mono",
            },
            data: [{ xAxis: deadlineUs }],
          },
        },
      ],
    };
  }, [profiles, filteredRuns, codeFilter, batchSize, deadlineKey, deadlineUs, isDark, axisColor, gridColor]);

  const openExportDrawer = async () => {
    setExportOpen(true);
    const res = await api.exportBundle({
      run_ids: filteredRuns.map((r) => r.run_id),
      title: `DecoderLab · ${codeFilter.toUpperCase()} (${modeFilter})`,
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

  const downloadChartSvg = () => {
    const chart = lerChartRef.current;
    if (!chart) return;
    const svgUrl = chart.getDataURL({ type: "svg", backgroundColor: "#FFFFFF" });
    const a = document.createElement("a");
    a.href = svgUrl;
    a.download = `decoderlab_${codeFilter}_ler.svg`;
    a.click();
  };

  const codeFlips = useMemo(
    () => quantFlips.filter((q) => codeLabel(q.code_config) === codeFilter),
    [quantFlips, codeFilter]
  );

  return (
    <div className="flex flex-col gap-4">
      {/* Precision Filter Bar */}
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
              Mode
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

          <div className="inline-flex rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5">
            {[1, 64].map((b) => (
              <button
                key={b}
                onClick={() => setBatchSize(b)}
                className={`font-mono-num rounded px-2 py-0.5 ${
                  batchSize === b
                    ? "bg-[var(--dl-surface-2)] font-semibold text-[var(--dl-text)]"
                    : "text-[var(--dl-muted)]"
                }`}
              >
                B={b}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              QPU Clock
            </span>
            <select
              value={deadlineKey}
              onChange={(e) =>
                setDeadlineKey(e.target.value as "superconducting" | "trapped_ion" | "neutral_atom")
              }
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-warning)]"
            >
              <option value="superconducting">Superconducting (1 µs)</option>
              <option value="trapped_ion">Trapped-Ion (100 µs)</option>
              <option value="neutral_atom">Neutral-Atom (1,000 µs)</option>
            </select>
          </label>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => {
              setExpError(null);
              setExpDrawerOpen(true);
            }}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--dl-success)] px-3 py-1.5 text-xs font-semibold text-[#0C1422] transition-opacity hover:opacity-90"
          >
            <FlaskConical className="h-3.5 w-3.5" />
            + New Experiment
          </button>

          <button
            onClick={() => void openExportDrawer()}
            className="inline-flex items-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-3 py-1.5 text-xs font-semibold text-[#0C1422] transition-opacity hover:opacity-90"
          >
            <Download className="h-3.5 w-3.5" />
            Export Figure
          </button>

          <a
            href={api.bundleDownloadUrl(suiteFilter)}
            download
            title="Download self-contained reproducible ZIP (catalog.db, custom codes, models, LaTeX, reproduce.py, SHA-256 manifest)"
            className="inline-flex items-center gap-1.5 rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-3 py-1.5 text-xs font-semibold text-[var(--dl-text)] transition-colors hover:border-[var(--dl-primary)] hover:text-[var(--dl-primary)]"
          >
            <Archive className="h-3.5 w-3.5" />
            Bundle (.zip)
          </a>
        </div>
      </div>

      {expBanner && (
        <div className="flex items-center justify-between rounded-lg border border-[var(--dl-success)]/50 bg-[var(--dl-success)]/10 px-4 py-2 text-xs text-[var(--dl-success)]">
          <span className="inline-flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 shrink-0" />
            {expBanner}
          </span>
          <button onClick={() => setExpBanner(null)} className="text-[var(--dl-muted)] hover:text-[var(--dl-text)]">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Unmatched Protocol Warning (Gate G2) */}
      {(protocolWarning || (gateG2 && !gateG2.passed && filteredRuns.length === 0)) && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--dl-warning)]/50 bg-[var(--dl-warning)]/10 px-4 py-2 text-xs text-[var(--dl-warning)]">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{protocolWarning ?? gateG2?.detail}</span>
        </div>
      )}

      {/* Main 2-Chart + Point Inspector Layout */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        {/* Primary Plot: Block LER */}
        <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4 xl:col-span-8">
          <div className="mb-1 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Block Logical Failure Probability ({codeFilter.toUpperCase()})
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Click any point to inspect Wilson 95% CI, hashes &amp; failed shots · ▼ marks zero-failure 95% upper bound
              </p>
            </div>
            <span className="font-mono-num rounded bg-[var(--dl-canvas)] px-2 py-0.5 text-[10px] text-[var(--dl-success)]">
              {filteredRuns.length} validated pts
            </span>
          </div>
          <EChartBox
            option={lerOption}
            height={300}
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

        {/* Right: Point Inspector */}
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
            <div className="flex h-[260px] flex-col items-center justify-center rounded-md border border-dashed border-[var(--dl-border)] p-6 text-center text-xs text-[var(--dl-muted)]">
              Click any data point on the Block LER plot to inspect exact shot counts, Wilson 95% CI, circuit SHA-256 hash, and deep-link failed shots into the Debugger.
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
                <span className="text-[var(--dl-muted)]">Shots / Fails</span>
                <span className="font-mono-num text-right text-[var(--dl-text)]">
                  {selectedRun.num_shots} / {selectedRun.num_logical_errors}
                </span>
                <span className="text-[var(--dl-muted)]">Batch-1 p99</span>
                <span className="font-mono-num text-right text-[var(--dl-text)]">
                  {selectedRun.latency.p99_us.toFixed(1)} µs
                </span>
                <span className="text-[var(--dl-muted)]">Mode / Basis</span>
                <span className="font-mono-num text-right text-[var(--dl-text)]">
                  {selectedRun.simulation_mode} · {selectedRun.basis}
                </span>
                <span className="text-[var(--dl-muted)]">Circuit Hash</span>
                <span className="font-mono-num text-right text-[var(--dl-success)]">
                  {selectedRun.circuit_hash.slice(0, 12)}
                </span>
                <span className="text-[var(--dl-muted)]">Run ID</span>
                <span className="font-mono-num text-right text-[var(--dl-text)]">
                  {selectedRun.run_id}
                </span>
              </div>

              <button
                onClick={() => onInspectShotInDebugger(selectedRun)}
                className="mt-1 inline-flex w-full items-center justify-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-3 py-2 text-xs font-semibold text-[#0C1422] transition-opacity hover:opacity-90"
              >
                Inspect Failed Shots in Debugger
                <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </div>
          )}
        </div>
      </div>

      {/* Bottom Row: Pareto Frontier + Quantization Flip Table */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4 xl:col-span-7">
          <div className="mb-1 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Accuracy vs. Batch-{batchSize} p99 Latency Pareto Frontier
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Points left of the dashed QPU line meet the real-time syndrome clock without backlog
              </p>
            </div>
          </div>
          <EChartBox option={paretoOption} height={265} renderer="svg" />
        </div>

        <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-4 xl:col-span-5">
          <h2 className="mb-2 text-sm font-semibold text-[var(--dl-text)]">
            FP32 → INT8 Quantization Impact ({codeFilter.toUpperCase()})
          </h2>
          {codeFlips.length === 0 ? (
            <div className="rounded border border-dashed border-[var(--dl-border)] p-6 text-center text-xs text-[var(--dl-muted)]">
              No quantization flip records for {codeFilter}.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--dl-border)] text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                    <th className="py-1.5 pr-2">Mode</th>
                    <th className="py-1.5 pr-2">Size</th>
                    <th className="py-1.5 pr-2">ΔLER</th>
                    <th className="py-1.5 pr-2">Flips</th>
                    <th className="py-1.5 pr-2">Drift</th>
                    <th className="py-1.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {codeFlips.map((f) => (
                    <tr key={f.flip_id} className="border-b border-[var(--dl-border)]/50">
                      <td className="font-mono-num py-2 pr-2 font-semibold text-[var(--dl-text)]">
                        {f.quant_mode}
                      </td>
                      <td className="font-mono-num py-2 pr-2 text-[var(--dl-success)]">
                        {f.compression_ratio.toFixed(2)}×
                      </td>
                      <td
                        className={`font-mono-num py-2 pr-2 ${
                          f.delta_ler > 0.01 ? "text-[var(--dl-warning)]" : "text-[var(--dl-success)]"
                        }`}
                      >
                        {f.delta_ler >= 0 ? "+" : ""}
                        {(f.delta_ler * 100).toFixed(2)}%
                      </td>
                      <td className="font-mono-num py-2 pr-2 text-[var(--dl-error)]">
                        {f.fp32_pass_quant_fail}
                      </td>
                      <td className="font-mono-num py-2 pr-2 text-[var(--dl-muted)]">
                        {f.mean_posterior_drift.toFixed(4)}
                      </td>
                      <td className="py-2 text-right">
                        <button
                          onClick={() => onInspectFlipInDebugger(f)}
                          className="rounded border border-[var(--dl-border)] px-2 py-0.5 text-[10px] font-medium text-[var(--dl-primary)] hover:border-[var(--dl-primary)]"
                        >
                          Debug →
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      {/* Journal-Light Reproducible Publication Export Drawer */}
      {exportOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-[2px]"
          onClick={() => setExportOpen(false)}
        >
          <div
            className="flex h-full w-full max-w-xl flex-col border-l border-[var(--dl-border)] bg-[var(--dl-surface)] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between border-b border-[var(--dl-border)] pb-3">
              <div>
                <h3 className="text-sm font-bold text-[var(--dl-text)]">
                  Journal-Light Publication Export Package
                </h3>
                <p className="text-[11px] text-[var(--dl-muted)]">
                  Gate G4 clean-checkout reproducibility: vector SVG, raw counts CSV, JSON manifest &amp; Python script
                </p>
              </div>
              <button
                onClick={() => setExportOpen(false)}
                className="rounded p-1 text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            {exportData && (
              <div className="flex flex-1 flex-col gap-3 overflow-y-auto text-xs">
                <div className="grid grid-cols-2 gap-2">
                  <button
                    onClick={downloadChartSvg}
                    className="inline-flex items-center justify-center gap-1.5 rounded-md bg-[var(--dl-primary)] px-3 py-2 font-semibold text-[#0C1422]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    White-Theme Vector SVG
                  </button>
                  <button
                    onClick={() =>
                      downloadText(`decoderlab_${codeFilter}_counts.csv`, exportData.csv, "text/csv")
                    }
                    className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-3 py-2 font-medium text-[var(--dl-text)]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Raw Counts CSV
                  </button>
                  <button
                    onClick={() =>
                      downloadText(
                        `decoderlab_${codeFilter}_manifest.json`,
                        JSON.stringify(exportData.manifest, null, 2),
                        "application/json"
                      )
                    }
                    className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-3 py-2 font-medium text-[var(--dl-text)]"
                  >
                    <Download className="h-3.5 w-3.5" />
                    JSON Manifest
                  </button>
                  <button
                    onClick={() =>
                      downloadText(
                        `regenerate_${codeFilter}_figure.py`,
                        exportData.python_script,
                        "text/x-python"
                      )
                    }
                    className="inline-flex items-center justify-center gap-1.5 rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-3 py-2 font-medium text-[var(--dl-success)]"
                  >
                    <FileCode2 className="h-3.5 w-3.5" />
                    Python Regen Script
                  </button>
                </div>

                <div className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3">
                  <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                    Standalone Python Regeneration Script Preview
                  </div>
                  <pre className="font-mono-num max-h-64 overflow-auto text-[10.5px] leading-relaxed text-[var(--dl-text)]">
                    {exportData.python_script}
                  </pre>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* Live Custom Experiment Builder Drawer */}
      {expDrawerOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-[2px]"
          onClick={() => setExpDrawerOpen(false)}
        >
          <div
            className="flex h-full w-full max-w-md flex-col border-l border-[var(--dl-border)] bg-[var(--dl-surface)] p-5 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="mb-4 flex items-center justify-between border-b border-[var(--dl-border)] pb-3">
              <div>
                <h3 className="text-sm font-bold text-[var(--dl-text)]">
                  Run Live Custom QEC Experiment
                </h3>
                <p className="text-[11px] text-[var(--dl-muted)]">
                  Executes real Stim sampling + G0–G3 gates + classical &amp; ONNX decoders live on CPU
                </p>
              </div>
              <button
                onClick={() => setExpDrawerOpen(false)}
                className="rounded p-1 text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)]"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="flex flex-1 flex-col gap-3 overflow-y-auto text-xs">
              <div className="grid grid-cols-2 gap-2.5">
                <label className="flex flex-col gap-1">
                  <span className="text-[var(--dl-muted)]">Suite Name</span>
                  <input
                    value={expSuite}
                    onChange={(e) => setExpSuite(e.target.value)}
                    className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                  />
                </label>
                <label className="flex flex-col gap-1">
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
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <label className="flex flex-col gap-1">
                  <span className="text-[var(--dl-muted)]">Simulation Mode</span>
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
                    <option value="phenomenological">phenomenological (3 rounds)</option>
                    <option value="circuit_level">circuit_level (Surface only)</option>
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
                    <option value="z_biased">Z-Biased (auto X+Z dual basis)</option>
                    <option value="erasure">Heralded Erasure (Stim)</option>
                    <option value="crosstalk">Correlated Crosstalk</option>
                  </select>
                </label>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <label className="flex flex-col gap-1">
                  <span className="text-[var(--dl-muted)]">Physical Error Sweep p</span>
                  <input
                    value={expPText}
                    onChange={(e) => setExpPText(e.target.value)}
                    placeholder="0.01, 0.03, 0.05"
                    className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                  />
                </label>
                <label className="flex flex-col gap-1">
                  <span className="text-[var(--dl-muted)]">Shots / Point (20–1000)</span>
                  <input
                    value={expShots}
                    onChange={(e) => setExpShots(e.target.value)}
                    className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                  />
                </label>
              </div>

              {expNoise === "z_biased" && (
                <label className="flex flex-col gap-1">
                  <span className="text-[var(--dl-muted)]">
                    Bias Ratio η = p_Z / (p_X + p_Y) — automatically runs X, Z &amp; combined CSS
                  </span>
                  <input
                    value={expEta}
                    onChange={(e) => setExpEta(e.target.value)}
                    className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                  />
                </label>
              )}

              {expNoise === "erasure" && (
                <label className="flex flex-col gap-1">
                  <span className="text-[var(--dl-muted)]">Heralded Erasure Probability</span>
                  <input
                    value={expErasure}
                    onChange={(e) => setExpErasure(e.target.value)}
                    className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                  />
                </label>
              )}

              <div className="flex flex-col gap-1.5">
                <span className="text-[var(--dl-muted)]">Decoders to Benchmark</span>
                <div className="grid grid-cols-2 gap-1.5">
                  {[
                    ["bposd", "BP+OSD"],
                    ["bplsd", "BP+LSD"],
                    ["mwpm", "MWPM (Surface)"],
                    ["equivariant_mpnn_fp32", "Equiv MPNN · FP32"],
                    ["equivariant_mpnn_int8_qat", "Equiv MPNN · INT8-QAT"],
                    ["equivariant_mpnn_osd_int8", "Equiv+OSD · INT8"],
                  ].map(([id, lbl]) => {
                    const checked = expDecoders.includes(id);
                    return (
                      <label
                        key={id}
                        className="flex cursor-pointer items-center gap-2 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5"
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setExpDecoders((prev) =>
                              checked ? prev.filter((x) => x !== id) : [...prev, id]
                            )
                          }
                          className="accent-[var(--dl-primary)]"
                        />
                        <span className="text-[11px] text-[var(--dl-text)]">{lbl}</span>
                      </label>
                    );
                  })}
                </div>
              </div>

              {expError && (
                <div className="rounded border border-[var(--dl-error)]/50 bg-[var(--dl-error)]/10 p-2.5 text-[11px] text-[var(--dl-error)]">
                  {expError}
                </div>
              )}

              <button
                disabled={expRunning || expDecoders.length === 0}
                onClick={() => void handleRunCustomExperiment()}
                className="mt-2 inline-flex w-full items-center justify-center gap-1.5 rounded-md bg-[var(--dl-success)] px-3 py-2 font-semibold text-[#0C1422] disabled:opacity-60"
              >
                <Play className="h-3.5 w-3.5" />
                {expRunning ? "Running Live Stim Sweep on CPU..." : "Run Experiment & Plot Results"}
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
