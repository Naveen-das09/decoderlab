import { useEffect, useMemo, useState } from "react";
import type * as echarts from "echarts";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FlaskConical,
  Play,
  Trophy,
  X,
} from "lucide-react";
import {
  api,
  codeLabel,
  type CodePreset,
  type GateResult,
  type LatencyProfile,
  type QpuDeadlineKey,
  type QuantFlipRecord,
  type RunRecord,
} from "../api/client";
import { EChartBox } from "../components/EChartBox";

const SERIES_COLORS: Record<string, string> = {
  "mwpm · classical": "#38BDF8",
  "bposd · classical": "#6EA8FF",
  "bplsd · classical": "#F6BE72",
  "equivariant_mpnn · fp32": "#FF6E8A",
  "equivariant_mpnn · int8_ptq": "#FB923C",
  "equivariant_mpnn · int8_qat": "#2CE5B5",
  "equivariant_mpnn_osd · int8_qat": "#A78BFA",
};

interface BenchmarkArenaProps {
  theme: "dark" | "light";
  presets: CodePreset[];
  studyCodeId: string;
  studySuite: string;
  studyQpu: QpuDeadlineKey;
  onSuiteCreated: (suiteId: string) => void;
  onInspectShotInDebugger: (run: RunRecord) => void;
  onNextStage: () => void;
  onGoToPublish: () => void;
}

export function BenchmarkArena({
  theme,
  studyCodeId,
  studySuite,
  studyQpu,
  onSuiteCreated,
  onInspectShotInDebugger,
  onNextStage,
  onGoToPublish,
}: BenchmarkArenaProps) {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [gateG2, setGateG2] = useState<GateResult | null>(null);
  const [profiles, setProfiles] = useState<LatencyProfile[]>([]);
  const [flips, setFlips] = useState<QuantFlipRecord[]>([]);
  const [modeFilter, setModeFilter] = useState<string>("code_capacity");
  const [batchSize, setBatchSize] = useState<number>(1);

  // Live Custom / Standard Suite Runner
  const [runnerOpen, setRunnerOpen] = useState(false);
  const [expSuite, setExpSuite] = useState("std_benchmark");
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

  const refreshData = async () => {
    const [rRes, lRes, fRes] = await Promise.all([
      api.listRuns(),
      api.listLatency(),
      api.listQuantFlips(),
    ]);
    setRuns(rRes.runs);
    setGateG2(rRes.gate_g2);
    setProfiles(lRes.profiles);
    setFlips(fRes.quant_flips);
  };

  useEffect(() => {
    void refreshData();
  }, []);

  const filteredRuns = useMemo(
    () =>
      runs.filter(
        (r) =>
          (studySuite === "all" || r.suite_id === studySuite) &&
          codeLabel(r.code_config) === studyCodeId &&
          r.simulation_mode === modeFilter
      ),
    [runs, studySuite, studyCodeId, modeFilter]
  );

  const codeProfiles = useMemo(
    () =>
      profiles.filter((p) => codeLabel(p.code_config) === studyCodeId && p.batch_size === batchSize),
    [profiles, studyCodeId, batchSize]
  );

  const codeFlips = useMemo(
    () => flips.filter((f) => codeLabel(f.code_config) === studyCodeId),
    [flips, studyCodeId]
  );

  const deadlineUs =
    studyQpu === "superconducting" ? 1.0 : studyQpu === "trapped_ion" ? 100.0 : 1000.0;

  const toggleDecoder = (id: string) => {
    setExpDecoders((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const runSweep = async (override?: {
    suite: string;
    noise: "depolarizing" | "z_biased" | "erasure" | "crosstalk";
    pVals: number[];
    eta?: number;
    pErasure?: number;
    shots?: number;
  }) => {
    setExpError(null);
    setExpBanner(null);
    const pVals =
      override?.pVals ??
      expPText
        .split(/[,\s]+/)
        .map((s) => parseFloat(s.trim()))
        .filter((v) => !Number.isNaN(v) && v > 0 && v < 0.5)
        .slice(0, 6);
    if (pVals.length === 0) {
      setExpError("Enter 1–6 physical error rates between 0 and 0.5.");
      return;
    }
    const decs = expDecoders.length > 0 ? expDecoders : ["bposd", "bplsd"];
    const noiseType = override?.noise ?? expNoise;
    const suiteName = override?.suite ?? (expSuite.trim() || `${studyCodeId}_bench`);

    setExpRunning(true);
    try {
      const res = await api.runExperiment({
        suite_id: suiteName,
        code_preset: studyCodeId,
        simulation_mode: expMode,
        basis: noiseType === "z_biased" ? "CSS" : "Z",
        rounds: expMode === "code_capacity" ? 1 : 3,
        noise_type: noiseType,
        p_values: pVals,
        eta: override?.eta ?? (parseFloat(expEta) || 1.0),
        p_erasure:
          noiseType === "erasure" ? (override?.pErasure ?? (parseFloat(expErasure) || 0.1)) : 0.0,
        p_crosstalk: noiseType === "crosstalk" ? 0.04 : 0.0,
        decoders: decs,
        shots_per_point: override?.shots ?? Math.min(1000, Math.max(20, parseInt(expShots, 10) || 150)),
        seed: Math.floor(Math.random() * 10000),
      });
      await refreshData();
      onSuiteCreated(res.suite_id);
      setModeFilter(expMode);
      setExpBanner(
        `Standard Benchmark complete: ${res.created_count} Gate G0–G3 validated run(s) saved to suite "${res.suite_id}".`
      );
      setRunnerOpen(false);
    } catch (e) {
      setExpError(e instanceof Error ? e.message : "Benchmark failed");
    } finally {
      setExpRunning(false);
    }
  };

  const isDark = theme === "dark";
  const axisColor = isDark ? "#8EA3C1" : "#4E627D";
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
      const color = SERIES_COLORS[label] ?? "#6EA8FF";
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
        backgroundColor: isDark ? "#101B2C" : "#FFFFFF",
        borderColor: isDark ? "#22354F" : "#CBD5E1",
        textStyle: { color: isDark ? "#EDF4FC" : "#0D1726", fontSize: 11 },
        formatter: (params: { data?: { run?: RunRecord } }) => {
          const r = params.data?.run;
          if (!r) return "";
          const prec = String(r.decoder_config.params?.precision ?? "classical");
          return `<div style="font-family:JetBrains Mono,monospace">
            <strong>${r.decoder_config.name} (${prec})</strong><br/>
            p = ${r.noise_config.p} · shots = ${r.num_shots} · basis = ${r.basis}<br/>
            LER = ${(r.logical_error_rate * 100).toFixed(2)}% [${(r.ci_low * 100).toFixed(1)}–${(r.ci_high * 100).toFixed(1)}%]<br/>
            p99 = ${r.latency.p99_us.toFixed(1)} µs
          </div>`;
        },
      },
      legend: { top: 0, textStyle: { color: axisColor, fontSize: 10 } },
      grid: { left: 56, right: 18, top: 72, bottom: 42 },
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

  const paretoOption = useMemo(() => {
    const refRuns = filteredRuns.filter((r) => Math.abs(r.noise_config.p - 0.04) < 0.005);
    const lerByKey = new Map<string, number>();
    for (const r of refRuns) {
      const prec = String(r.decoder_config.params?.precision ?? "classical");
      lerByKey.set(`${r.decoder_config.name}:${prec}`, Math.max(r.logical_error_rate, 1e-4));
    }
    for (const f of codeFlips) {
      if (Math.abs(f.noise_config.p - 0.04) < 0.005) {
        if (!lerByKey.has("equivariant_mpnn:fp32")) {
          lerByKey.set("equivariant_mpnn:fp32", Math.max(f.fp32_ler, 1e-4));
        }
        if (!lerByKey.has(`equivariant_mpnn:${f.quant_mode}`)) {
          lerByKey.set(`equivariant_mpnn:${f.quant_mode}`, Math.max(f.quant_ler, 1e-4));
        }
      }
    }

    const shortLabel = (dec: string, prec: string) => {
      if (dec === "bposd") return "BP+OSD";
      if (dec === "bplsd") return "BP+LSD";
      if (dec === "mwpm") return "MWPM";
      if (dec === "equivariant_mpnn") return `Equiv ${prec.toUpperCase()}`;
      return `${dec} ${prec}`;
    };

    const labelPos = (dec: string, prec: string): "top" | "bottom" | "left" | "right" => {
      if (dec === "bposd") return "top";
      if (dec === "bplsd") return "bottom";
      if (dec === "mwpm") return "left";
      if (prec === "fp32") return "left";
      if (prec === "int8_ptq") return "top";
      if (prec === "int8_qat") return "bottom";
      return "right";
    };

    const scatterPts = codeProfiles
      .filter((p) => lerByKey.has(`${p.decoder_name}:${p.precision}`))
      .map((p) => {
        const key = `${p.decoder_name}:${p.precision}`;
        const ler = lerByKey.get(key)!;
        const color = SERIES_COLORS[`${p.decoder_name} · ${p.precision}`] ?? "#6EA8FF";
        return {
          name: shortLabel(p.decoder_name, p.precision),
          value: [Math.max(p.latency.p99_us, 0.5), ler],
          itemStyle: { color, shadowBlur: 10, shadowColor: `${color}66` },
          label: { position: labelPos(p.decoder_name, p.precision), distance: 8 },
          profile: p,
        };
      });

    const minLat = Math.min(deadlineUs, ...scatterPts.map((s) => s.value[0]));
    const maxLat = Math.max(deadlineUs, ...scatterPts.map((s) => s.value[0]));
    const xMin = Math.max(0.5, Number((minLat * 0.4).toPrecision(1)));
    const xMax = Math.max(deadlineUs * 2, Number((maxLat * 2.5).toPrecision(1)));

    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "item",
        backgroundColor: isDark ? "#101B2C" : "#FFFFFF",
        borderColor: isDark ? "#22354F" : "#CBD5E1",
        textStyle: { color: isDark ? "#EDF4FC" : "#0D1726", fontSize: 11 },
        formatter: (params: { data?: { profile?: LatencyProfile } }) => {
          const p = params.data?.profile;
          if (!p) return "";
          const ratio = p.latency.p99_us / (p.rounds * deadlineUs);
          return `<div style="font-family:JetBrains Mono,monospace">
            <strong>${p.decoder_name} (${p.precision})</strong><br/>
            p99 = <b>${p.latency.p99_us.toFixed(1)} µs</b> · Size = ${p.model_size_kb.toFixed(1)} KB<br/>
            Backlog ratio = <span style="color:${ratio <= 1 ? "#2CE5B5" : "#FF6E8A"}">${ratio.toFixed(3)}×</span>
          </div>`;
        },
      },
      grid: { left: 56, right: 28, top: 40, bottom: 42 },
      xAxis: {
        type: "log",
        min: xMin,
        max: xMax,
        name: `Batch-${batchSize} p99 latency (µs)`,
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
          symbolSize: 13,
          label: {
            show: true,
            formatter: "{b}",
            color: axisColor,
            fontSize: 10,
            fontFamily: "JetBrains Mono",
          },
          labelLayout: { moveOverlap: "shiftY" },
          data: scatterPts,
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: "#F6BE72", type: "dashed", width: 2 },
            label: {
              formatter: `${studyQpu.replace("_", "-")} (${deadlineUs} µs)`,
              color: "#F6BE72",
              fontSize: 10,
              fontFamily: "JetBrains Mono",
            },
            data: [{ xAxis: deadlineUs }],
          },
        },
      ],
    };
  }, [filteredRuns, codeProfiles, codeFlips, batchSize, deadlineUs, studyQpu, isDark, axisColor, gridColor]);

  return (
    <div className="flex flex-col gap-4">
      {/* Standardized Benchmark Action Bar */}
      <div className="dl-card flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
            Standard Suites:
          </span>
          <button
            disabled={expRunning}
            onClick={() =>
              void runSweep({
                suite: `${studyCodeId}_std_depol`,
                noise: "depolarizing",
                pVals: [0.01, 0.03, 0.05],
                shots: 150,
              })
            }
            className="dl-btn-secondary rounded-md px-2.5 py-1 text-[11px] font-medium text-[var(--dl-text)] disabled:opacity-50"
          >
            Run Depolarizing Suite
          </button>
          <button
            disabled={expRunning}
            onClick={() =>
              void runSweep({
                suite: `${studyCodeId}_cat_zbias`,
                noise: "z_biased",
                pVals: [0.01, 0.03, 0.05],
                eta: 10,
                shots: 150,
              })
            }
            className="dl-btn-secondary rounded-md px-2.5 py-1 text-[11px] font-medium text-[var(--dl-text)] disabled:opacity-50"
          >
            Run Cat-Qubit Z-Bias (η=10)
          </button>
          <button
            onClick={() => setRunnerOpen((v) => !v)}
            className="dl-btn-accent inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold"
          >
            <FlaskConical className="h-3.5 w-3.5" />
            {runnerOpen ? "Close Custom Runner" : "+ Custom Benchmark"}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <select
            value={modeFilter}
            onChange={(e) => setModeFilter(e.target.value)}
            className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-text)]"
          >
            <option value="code_capacity">code_capacity</option>
            <option value="phenomenological">phenomenological</option>
            <option value="circuit_level">circuit_level</option>
          </select>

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

          <button
            onClick={onNextStage}
            className="dl-btn-secondary inline-flex items-center gap-1 rounded-md px-2.5 py-1 text-xs font-semibold text-[var(--dl-text)]"
          >
            Track &amp; Debug
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
          <button
            onClick={onGoToPublish}
            className="dl-btn-primary inline-flex items-center gap-1 rounded-md px-3 py-1 text-xs font-semibold"
          >
            Publish Kit →
          </button>
        </div>
      </div>

      {/* Expandable Custom Benchmark Builder */}
      {runnerOpen && (
        <div className="dl-card rounded-xl border-[var(--dl-success)]/45 p-4 text-xs">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--dl-border)] pb-2.5">
            <div>
              <h3 className="text-sm font-semibold text-[var(--dl-text)]">
                Custom Benchmark Sweep ({studyCodeId.toUpperCase()})
              </h3>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Runs locked Stim noise circuits, enforces Gates G0–G3, and compares classical, ONNX, and custom plugin decoders.
              </p>
            </div>
            <button
              onClick={() => void runSweep()}
              disabled={expRunning}
              className="dl-btn-accent inline-flex items-center gap-1.5 rounded-md px-4 py-1.5 font-semibold disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              {expRunning ? "Running Benchmark..." : "Run Live Benchmark"}
            </button>
          </div>
          <div className="grid grid-cols-2 gap-3 md:grid-cols-6">
            <label className="flex flex-col gap-1">
              <span className="text-[var(--dl-muted)]">Suite ID</span>
              <input
                value={expSuite}
                onChange={(e) => setExpSuite(e.target.value)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[var(--dl-muted)]">Protocol</span>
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
                <option value="phenomenological">phenomenological</option>
                <option value="circuit_level">circuit_level</option>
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
              <span className="text-[var(--dl-muted)]">p Sweep</span>
              <input
                value={expPText}
                onChange={(e) => setExpPText(e.target.value)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>
            <label className="flex flex-col gap-1">
              <span className="text-[var(--dl-muted)]">
                {expNoise === "z_biased" ? "Z-Bias η" : expNoise === "erasure" ? "Erasure" : "Shots/pt"}
              </span>
              <input
                value={expNoise === "z_biased" ? expEta : expNoise === "erasure" ? expErasure : expShots}
                onChange={(e) => {
                  if (expNoise === "z_biased") setExpEta(e.target.value);
                  else if (expNoise === "erasure") setExpErasure(e.target.value);
                  else setExpShots(e.target.value);
                }}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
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
          <div className="mt-3 flex flex-wrap items-center gap-1.5">
            <span className="mr-1 text-[var(--dl-muted)]">Decoders:</span>
            {[
              { id: "bposd", label: "BP+OSD" },
              { id: "bplsd", label: "BP+LSD" },
              { id: "mwpm", label: "MWPM" },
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
                  className={`rounded-md border px-2.5 py-1 text-[11px] font-medium ${
                    active
                      ? "border-[var(--dl-primary)] bg-[var(--dl-primary)]/15 text-[var(--dl-primary)]"
                      : "border-[var(--dl-border)] bg-[var(--dl-canvas)] text-[var(--dl-muted)]"
                  }`}
                >
                  {d.label}
                </button>
              );
            })}
          </div>
          {expError && (
            <div className="mt-2.5 rounded border border-[var(--dl-error)]/40 bg-[var(--dl-error)]/10 px-3 py-1.5 text-[11px] text-[var(--dl-error)]">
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
          <button onClick={() => setExpBanner(null)} className="text-[var(--dl-muted)]">
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {gateG2 && !gateG2.passed && filteredRuns.length === 0 && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--dl-warning)]/50 bg-[var(--dl-warning)]/10 px-4 py-2 text-xs text-[var(--dl-warning)]">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{gateG2.detail}</span>
        </div>
      )}

      {/* Unified Benchmark Verdict: Accuracy + QPU Latency Pareto Side-by-Side */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="dl-card rounded-xl p-4 xl:col-span-6">
          <div className="mb-1 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Block Logical Error Rate ({studyCodeId.toUpperCase()})
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Wilson 95% CIs · ▼ marks zero-failure upper bound · click any dot to debug shot
              </p>
            </div>
            <span className="font-mono-num rounded bg-[var(--dl-canvas)] px-2 py-0.5 text-[10px] text-[var(--dl-success)]">
              {filteredRuns.length} pts
            </span>
          </div>
          {filteredRuns.length === 0 ? (
            <div className="flex h-[290px] items-center justify-center rounded border border-dashed border-[var(--dl-border)] px-6 text-center text-xs text-[var(--dl-muted)]">
              No runs for {studyCodeId} in this suite yet — click a Standard Suite button above to run a live benchmark!
            </div>
          ) : (
            <EChartBox
              option={lerOption}
              height={295}
              renderer="svg"
              onPointClick={(p) => {
                const run = (p as { data?: { run?: RunRecord } })?.data?.run;
                if (run) onInspectShotInDebugger(run);
              }}
            />
          )}
        </div>

        <div className="dl-card rounded-xl p-4 xl:col-span-6">
          <div className="mb-1 flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Accuracy vs. Batch-{batchSize} p99 Latency Pareto ({studyCodeId.toUpperCase()})
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Left of dashed line = real-time QPU feasible (backlog ratio ≤ 1.0× at {deadlineUs} µs)
              </p>
            </div>
            <span className="font-mono-num rounded bg-[var(--dl-canvas)] px-2 py-0.5 text-[10px] text-[var(--dl-warning)]">
              {studyQpu.replace("_", "-")}
            </span>
          </div>
          {codeProfiles.length === 0 ? (
            <div className="flex h-[290px] items-center justify-center rounded border border-dashed border-[var(--dl-border)] px-6 text-center text-xs text-[var(--dl-muted)]">
              No latency profiles recorded for {studyCodeId}. Switch Study Code to <code>bb18</code>, <code>bb72</code>, or <code>surface_d3</code>, or run <code>decoderlab bench-latency</code>.
            </div>
          ) : (
            <EChartBox option={paretoOption} height={295} renderer="svg" />
          )}
        </div>
      </div>

      {/* Standardized Decoder Leaderboard */}
      <div className="dl-card rounded-xl p-4">
        <div className="mb-3 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Trophy className="h-4 w-4 text-[var(--dl-warning)]" />
            <h3 className="text-sm font-semibold text-[var(--dl-text)]">
              Standardized Benchmark Leaderboard ({studyCodeId.toUpperCase()} · {modeFilter})
            </h3>
          </div>
          <span className="font-mono-num text-[11px] text-[var(--dl-muted)]">
            QPU Deadline: {deadlineUs} µs · Gates G0–G3 enforced
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-[var(--dl-border)] text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                <th className="pb-2">Decoder</th>
                <th className="pb-2">Precision</th>
                <th className="pb-2">Noise · Basis</th>
                <th className="pb-2">p</th>
                <th className="pb-2">Block LER (95% CI)</th>
                <th className="pb-2">
                  p99 <span className="normal-case">(µs)</span>
                </th>
                <th className="pb-2">QPU Clock</th>
                <th className="pb-2">Syndrome OK</th>
                <th className="pb-2 text-right">Debug</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--dl-border)]/50">
              {filteredRuns
                .slice()
                .sort((a, b) => a.noise_config.p - b.noise_config.p || a.logical_error_rate - b.logical_error_rate)
                .map((r) => {
                  const prec = String(r.decoder_config.params?.precision ?? "classical");
                  const passesQpu = r.latency.p99_us <= r.rounds * deadlineUs;
                  const synOk = r.syndrome_consistency_rate;
                  return (
                    <tr key={r.run_id} className="hover:bg-[var(--dl-canvas)]/60">
                      <td className="font-mono-num py-2 font-semibold text-[var(--dl-text)]">
                        {r.decoder_config.name}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-muted)]">{prec}</td>
                      <td className="font-mono-num py-2 text-[var(--dl-muted)]">
                        {r.noise_config.noise_type} · {r.basis}
                      </td>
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
                      <td className="py-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                            passesQpu
                              ? "bg-[var(--dl-success)]/15 text-[var(--dl-success)]"
                              : "bg-[var(--dl-error)]/15 text-[var(--dl-error)]"
                          }`}
                        >
                          {passesQpu ? "PASS" : "BACKLOG"}
                        </span>
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-success)]">
                        {synOk !== null && synOk !== undefined ? `${(synOk * 100).toFixed(1)}%` : "—"}
                      </td>
                      <td className="py-2 text-right">
                        <button
                          onClick={() => onInspectShotInDebugger(r)}
                          className="rounded border border-[var(--dl-border)] px-2 py-0.5 text-[11px] text-[var(--dl-primary)] hover:border-[var(--dl-primary)]"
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
    </div>
  );
}
