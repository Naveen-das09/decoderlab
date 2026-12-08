import { useEffect, useMemo, useState } from "react";
import { Check, Copy, Cpu, Gauge, Server } from "lucide-react";
import {
  api,
  codeLabel,
  type CodePreset,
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

interface HardwareQuantizationArenaProps {
  theme: "dark" | "light";
  presets: CodePreset[];
  onInspectFlipInDebugger: (flip: QuantFlipRecord) => void;
}

export function HardwareQuantizationArena({
  theme,
  presets,
  onInspectFlipInDebugger,
}: HardwareQuantizationArenaProps) {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [profiles, setProfiles] = useState<LatencyProfile[]>([]);
  const [quantFlips, setQuantFlips] = useState<QuantFlipRecord[]>([]);
  const [codeFilter, setCodeFilter] = useState<string>("bb72");
  const [batchSize, setBatchSize] = useState<number>(1);
  const [deadlineKey, setDeadlineKey] = useState<"superconducting" | "trapped_ion" | "neutral_atom">(
    "trapped_ion"
  );
  const [hpcEnv, setHpcEnv] = useState<"uv" | "conda" | "apptainer">("uv");
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    void Promise.all([api.listRuns(), api.listLatency(), api.listQuantFlips()]).then(
      ([rRes, lRes, qRes]) => {
        setRuns(rRes.runs);
        setProfiles(lRes.profiles);
        setQuantFlips(qRes.quant_flips);
      }
    );
  }, []);

  const availableCodes = useMemo(() => {
    const s = new Set<string>();
    for (const p of profiles) s.add(codeLabel(p.code_config));
    for (const f of quantFlips) s.add(codeLabel(f.code_config));
    for (const p of presets) s.add(p.id);
    return Array.from(s).sort();
  }, [profiles, quantFlips, presets]);

  const deadlineUs =
    deadlineKey === "superconducting" ? 1.0 : deadlineKey === "trapped_ion" ? 100.0 : 1000.0;

  const codeProfiles = useMemo(
    () => profiles.filter((p) => codeLabel(p.code_config) === codeFilter && p.batch_size === batchSize),
    [profiles, codeFilter, batchSize]
  );

  const codeFlips = useMemo(
    () => quantFlips.filter((f) => codeLabel(f.code_config) === codeFilter),
    [quantFlips, codeFilter]
  );

  const codeRuns = useMemo(
    () => runs.filter((r) => codeLabel(r.code_config) === codeFilter && r.simulation_mode === "code_capacity"),
    [runs, codeFilter]
  );

  const passingCount = useMemo(
    () => codeProfiles.filter((p) => p.latency.p99_us <= p.rounds * deadlineUs).length,
    [codeProfiles, deadlineUs]
  );

  const fastestNeural = useMemo(() => {
    const neurals = codeProfiles.filter((p) => p.decoder_name.includes("mpnn"));
    if (neurals.length === 0) return null;
    return neurals.reduce((best, cur) => (cur.latency.p99_us < best.latency.p99_us ? cur : best));
  }, [codeProfiles]);

  const bestCompression = useMemo(() => {
    if (codeFlips.length === 0) return null;
    return codeFlips.reduce((best, cur) =>
      cur.compression_ratio > best.compression_ratio ? cur : best
    );
  }, [codeFlips]);

  const isDark = theme === "dark";
  const axisColor = isDark ? "#8CA1BE" : "#475569";
  const gridColor = isDark ? "#1E3048" : "#E2E8F0";

  const paretoOption = useMemo(() => {
    const refRuns = codeRuns.filter((r) => Math.abs(r.noise_config.p - 0.04) < 0.005);
    const lerByKey = new Map<string, number>();
    for (const r of refRuns) {
      const prec = String(r.decoder_config.params?.precision ?? "classical");
      lerByKey.set(`${r.decoder_config.name}:${prec}`, Math.max(r.logical_error_rate, 1e-4));
    }
    // Use real measured paired-flip LERs at p=0.04 (e.g. int8_ptq) — never fabricate a fallback LER
    for (const f of codeFlips) {
      if (Math.abs(f.noise_config.p - 0.04) < 0.005) {
        if (!lerByKey.has(`equivariant_mpnn:fp32`)) {
          lerByKey.set(`equivariant_mpnn:fp32`, Math.max(f.fp32_ler, 1e-4));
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
      if (dec === "bposd") return "right";
      if (dec === "bplsd") return "bottom";
      if (dec === "mwpm") return "top";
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
        backgroundColor: isDark ? "#152437" : "#FFFFFF",
        borderColor: isDark ? "#293D54" : "#CBD5E1",
        textStyle: { color: isDark ? "#E8F0FA" : "#0F172A", fontSize: 11 },
        formatter: (params: { data?: { profile?: LatencyProfile } }) => {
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
      grid: { left: 58, right: 32, top: 40, bottom: 44 },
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
            position: "top",
            distance: 6,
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
            lineStyle: { color: "#F5BB73", type: "dashed", width: 2 },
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
  }, [
    codeProfiles,
    codeRuns,
    codeFlips,
    batchSize,
    deadlineUs,
    deadlineKey,
    isDark,
    axisColor,
    gridColor,
  ]);

  const copyCommand = (id: string, cmd: string) => {
    void navigator.clipboard.writeText(cmd);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1600);
  };

  const trainCmd = `uv run decoderlab train --code ${codeFilter} --arch equivariant_mpnn --hidden-dim 32 --num-iters 3 --qat --db bundles/v1_seed/catalog.db`;
  const benchCmd = `uv run decoderlab bench-latency --models-dir models --db bundles/v1_seed/catalog.db --suite ${codeFilter}_latency`;
  const hpcCmd = `uv run decoderlab hpc-emit --suite ${codeFilter}_hpc --env ${hpcEnv} --out-dir hpc_scripts`;

  return (
    <div className="flex flex-col gap-4">
      {/* Clean Hardware Control Bar */}
      <div className="dl-card flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3 text-xs">
        <div className="flex flex-wrap items-center gap-3">
          <label className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Code
            </span>
            <select
              value={codeFilter}
              onChange={(e) => setCodeFilter(e.target.value)}
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2 py-1 text-[var(--dl-text)]"
            >
              {availableCodes.map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
          </label>

          <div className="inline-flex rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5">
            {[
              { b: 1, label: "B=1 (Real-Time QPU)" },
              { b: 64, label: "B=64 (Throughput)" },
            ].map((item) => (
              <button
                key={item.b}
                onClick={() => setBatchSize(item.b)}
                className={`font-mono-num rounded px-2.5 py-0.5 ${
                  batchSize === item.b
                    ? "bg-[var(--dl-surface-2)] font-semibold text-[var(--dl-text)]"
                    : "text-[var(--dl-muted)]"
                }`}
              >
                {item.label}
              </button>
            ))}
          </div>

          <label className="flex items-center gap-1.5">
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              QPU Clock Deadline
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

        <span className="font-mono-num text-[11px] text-[var(--dl-muted)]">
          Backlog ratio = p99 / (rounds × T_cycle) · ≤ 1.0× means zero syndrome queue growth
        </span>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
        <div className="dl-card dl-card-interactive rounded-xl px-4 py-3.5">
          <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
            <Gauge className="h-3.5 w-3.5 text-[var(--dl-warning)]" />
            <span>
              QPU Deadline Feasibility <span className="normal-case">({deadlineUs} µs)</span>
            </span>
          </div>
          <div className="font-mono-num mt-1 text-lg font-bold text-[var(--dl-text)]">
            {codeProfiles.length > 0 ? (
              <span
                className={
                  passingCount > 0 ? "text-[var(--dl-success)]" : "text-[var(--dl-error)]"
                }
              >
                {passingCount} / {codeProfiles.length} runtimes pass
              </span>
            ) : (
              <span className="text-sm text-[var(--dl-muted)]">No latency profiles yet</span>
            )}
          </div>
          <div className="mt-0.5 text-[11px] text-[var(--dl-muted)]">
            {codeFilter.toUpperCase()} · Batch-{batchSize} ONNX &amp; Classical CPU
          </div>
        </div>

        <div className="dl-card dl-card-interactive rounded-xl px-4 py-3.5">
          <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
            <Cpu className="h-3.5 w-3.5 text-[var(--dl-primary)]" />
            Fastest Neural Runtime
          </div>
          <div className="font-mono-num mt-1 text-lg font-bold text-[var(--dl-primary)]">
            {fastestNeural
              ? `${fastestNeural.latency.p99_us.toFixed(1)} µs`
              : "Train ONNX below"}
          </div>
          <div className="mt-0.5 font-mono-num text-[11px] text-[var(--dl-muted)]">
            {fastestNeural
              ? `${fastestNeural.decoder_name} (${fastestNeural.precision}) · ${fastestNeural.model_size_kb.toFixed(1)} KB`
              : `No trained ONNX checkpoint registered for ${codeFilter}`}
          </div>
        </div>

        <div className="dl-card dl-card-interactive rounded-xl px-4 py-3.5">
          <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
            <Server className="h-3.5 w-3.5 text-[var(--dl-success)]" />
            Static INT8 Compression
          </div>
          <div className="font-mono-num mt-1 text-lg font-bold text-[var(--dl-success)]">
            {bestCompression ? `${bestCompression.compression_ratio.toFixed(2)}× smaller` : "—"}
          </div>
          <div className="mt-0.5 font-mono-num text-[11px] text-[var(--dl-muted)]">
            {bestCompression
              ? `${bestCompression.quant_mode} · ${bestCompression.fp32_pass_quant_fail} regression flips`
              : "Run decoderlab train --qat to profile INT8"}
          </div>
        </div>
      </div>

      {/* Main Row: Pareto Frontier + INT8 Impact Table */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="dl-card rounded-xl p-4 xl:col-span-7">
          <div className="mb-1">
            <h2 className="text-sm font-semibold text-[var(--dl-text)]">
              Accuracy vs. Batch-{batchSize} p99 Latency Pareto Frontier ({codeFilter.toUpperCase()})
            </h2>
            <p className="text-[11px] text-[var(--dl-muted)]">
              Points left of the dashed QPU line meet the real-time syndrome cycle clock without backlog
            </p>
          </div>
          {codeProfiles.length === 0 ? (
            <div className="flex h-[290px] items-center justify-center rounded border border-dashed border-[var(--dl-border)] text-xs text-[var(--dl-muted)]">
              No latency profiles recorded for {codeFilter}. Use the CLI commands below to train &amp; profile it.
            </div>
          ) : (
            <EChartBox option={paretoOption} height={300} renderer="svg" />
          )}
        </div>

        <div className="dl-card rounded-xl p-4 xl:col-span-5">
          <h2 className="mb-1 text-sm font-semibold text-[var(--dl-text)]">
            FP32 → INT8 Quantization Impact ({codeFilter.toUpperCase()})
          </h2>
          <p className="mb-3 text-[11px] text-[var(--dl-muted)]">
            Paired identical-shot comparison of static QOperator INT8-PTQ vs. INT8-QAT
          </p>
          {codeFlips.length === 0 ? (
            <div className="flex h-[240px] items-center justify-center rounded border border-dashed border-[var(--dl-border)] px-4 text-center text-xs text-[var(--dl-muted)]">
              No paired FP32 vs. INT8 flip records for {codeFilter} yet. Switch to bb18 or bb72, or train a new checkpoint below.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--dl-border)] text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                    <th className="pb-2">Mode</th>
                    <th className="pb-2">Size</th>
                    <th className="pb-2">ΔLER</th>
                    <th className="pb-2">Flips</th>
                    <th className="pb-2">Drift</th>
                    <th className="pb-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--dl-border)]/50">
                  {codeFlips.map((f) => (
                    <tr key={f.flip_id} className="hover:bg-[var(--dl-canvas)]/60">
                      <td className="font-mono-num py-2.5 font-semibold text-[var(--dl-text)]">
                        {f.quant_mode}
                      </td>
                      <td className="font-mono-num py-2.5 text-[var(--dl-success)]">
                        {f.compression_ratio.toFixed(2)}×
                      </td>
                      <td
                        className={`font-mono-num py-2.5 ${
                          f.delta_ler > 0.005 ? "text-[var(--dl-error)]" : "text-[var(--dl-success)]"
                        }`}
                      >
                        {f.delta_ler >= 0 ? "+" : ""}
                        {(f.delta_ler * 100).toFixed(2)}%
                      </td>
                      <td className="font-mono-num py-2.5 text-[var(--dl-error)]">
                        {f.fp32_pass_quant_fail}
                      </td>
                      <td className="font-mono-num py-2.5 text-[var(--dl-muted)]">
                        {f.mean_posterior_drift.toFixed(4)}
                      </td>
                      <td className="py-2.5 text-right">
                        <button
                          onClick={() => onInspectFlipInDebugger(f)}
                          className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] px-2 py-0.5 text-[11px] text-[var(--dl-primary)] hover:border-[var(--dl-primary)]"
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

      {/* Train & Scale on Your Own Compute (BYO-GPU / Slurm HPC) */}
      <div className="dl-card rounded-xl p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-[var(--dl-text)]">
              Train &amp; Scale on Your Own Compute ({codeFilter})
            </h2>
            <p className="text-[11px] text-[var(--dl-muted)]">
              Run locally on your GPU/laptop or emit credential-free Slurm scripts for any HPC cluster, then merge results back into catalog.db.
            </p>
          </div>
          <div className="inline-flex items-center gap-1 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5 text-[11px]">
            <span className="px-2 text-[var(--dl-muted)]">HPC Env:</span>
            {(["uv", "conda", "apptainer"] as const).map((env) => (
              <button
                key={env}
                onClick={() => setHpcEnv(env)}
                className={`font-mono-num rounded px-2 py-0.5 ${
                  hpcEnv === env
                    ? "bg-[var(--dl-primary)] font-semibold text-[#0C1422]"
                    : "text-[var(--dl-muted)]"
                }`}
              >
                {env}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 lg:grid-cols-3">
          {[
            {
              id: "train",
              title: "1. Train EquivariantMPNN + Static INT8-QAT",
              desc: "Trains FP32 & QAT, verifies Gate G5 equivariance, exports ONNX.",
              cmd: trainCmd,
            },
            {
              id: "bench",
              title: "2. Profile Batch-1 & Batch-64 Latencies",
              desc: "Measures CPU/ONNX p50/p99 µs and QPU backlog ratios.",
              cmd: benchCmd,
            },
            {
              id: "hpc",
              title: "3. Generate Portable Slurm Cluster Scripts",
              desc: "Credential-free Slurm templates + offline hpc-merge.",
              cmd: hpcCmd,
            },
          ].map((item) => (
            <div
              key={item.id}
              className="flex flex-col justify-between rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3"
            >
              <div>
                <div className="text-xs font-semibold text-[var(--dl-text)]">{item.title}</div>
                <div className="mt-0.5 text-[11px] text-[var(--dl-muted)]">{item.desc}</div>
              </div>
              <div className="mt-2.5 flex items-center gap-2">
                <code className="font-mono-num flex-1 overflow-x-auto whitespace-nowrap rounded border border-[var(--dl-border)] bg-[var(--dl-surface)] px-2 py-1 text-[10px] text-[var(--dl-success)]">
                  {item.cmd}
                </code>
                <button
                  onClick={() => copyCommand(item.id, item.cmd)}
                  className="shrink-0 rounded border border-[var(--dl-border)] bg-[var(--dl-surface)] p-1.5 text-[var(--dl-muted)] hover:border-[var(--dl-primary)] hover:text-[var(--dl-text)]"
                  title="Copy command"
                >
                  {copiedId === item.id ? (
                    <Check className="h-3.5 w-3.5 text-[var(--dl-success)]" />
                  ) : (
                    <Copy className="h-3.5 w-3.5" />
                  )}
                </button>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
