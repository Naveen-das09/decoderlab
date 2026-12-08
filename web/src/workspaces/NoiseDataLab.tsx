import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Dice5,
  Download,
  Radio,
  ShieldCheck,
} from "lucide-react";
import { api, type NoisePreviewResponse } from "../api/client";
import { EChartBox } from "../components/EChartBox";

interface NoiseDataLabProps {
  theme: "dark" | "light";
  studyCodeId: string;
  onNextStage: () => void;
}

export function NoiseDataLab({ theme, studyCodeId, onNextStage }: NoiseDataLabProps) {
  const [simMode, setSimMode] = useState<"code_capacity" | "phenomenological" | "circuit_level">(
    "code_capacity"
  );
  const [noiseType, setNoiseType] = useState<"depolarizing" | "z_biased" | "erasure" | "crosstalk">(
    "depolarizing"
  );
  const [basis, setBasis] = useState<"Z" | "X">("Z");
  const [rounds, setRounds] = useState<number>(3);
  const [pVal, setPVal] = useState<number>(0.04);
  const [eta, setEta] = useState<number>(10);
  const [pErasure, setPErasure] = useState<number>(0.08);
  const [pCrosstalk, setPCrosstalk] = useState<number>(0.04);
  const [shots, setShots] = useState<number>(250);
  const [seed, setSeed] = useState<number>(42);
  const [preview, setPreview] = useState<NoisePreviewResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const runPreview = async (overrideSeed?: number) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.noisePreview({
        code_preset: studyCodeId,
        simulation_mode: simMode,
        basis,
        rounds: simMode === "code_capacity" ? 1 : rounds,
        noise_type: noiseType,
        p: pVal,
        eta: noiseType === "z_biased" ? eta : 1.0,
        p_erasure: noiseType === "erasure" ? pErasure : 0.0,
        p_crosstalk: noiseType === "crosstalk" ? pCrosstalk : 0.0,
        shots,
        seed: overrideSeed ?? seed,
      });
      setPreview(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to sample Stim dataset");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void runPreview();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [studyCodeId, simMode, noiseType, basis, rounds, pVal, eta, pErasure, pCrosstalk, shots]);

  const isDark = theme === "dark";
  const axisColor = isDark ? "#8EA3C1" : "#4E627D";
  const gridColor = isDark ? "#1E3048" : "#E2E8F0";

  const weightDistOption = useMemo(() => {
    if (!preview) return {};
    const maxW = Math.max(
      preview.error_weight_hist.length,
      preview.syndrome_weight_hist.length
    );
    const categories = Array.from({ length: maxW }, (_, i) => String(i));
    const errCounts = categories.map(
      (_, i) => preview.error_weight_hist.find((x) => x.weight === i)?.count ?? 0
    );
    const synCounts = categories.map(
      (_, i) => preview.syndrome_weight_hist.find((x) => x.weight === i)?.count ?? 0
    );

    const series = [];
    if (preview.error_weight_hist.length > 0) {
      series.push({
        name: "Physical Error Weight |E|",
        type: "bar",
        itemStyle: { color: "#FF6E8A", borderRadius: [3, 3, 0, 0] },
        data: errCounts,
      });
    }
    series.push({
      name: "Triggered Checks |s|",
      type: "bar",
      itemStyle: { color: "#6EA8FF", borderRadius: [3, 3, 0, 0] },
      data: synCounts,
    });

    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: isDark ? "#101B2C" : "#FFFFFF",
        borderColor: isDark ? "#22354F" : "#CBD5E1",
        textStyle: { color: isDark ? "#EDF4FC" : "#0D1726", fontSize: 11 },
      },
      legend: { top: 0, textStyle: { color: axisColor, fontSize: 10 } },
      grid: { left: 44, right: 16, top: 38, bottom: 38 },
      xAxis: {
        type: "category",
        name: "Hamming weight",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: { color: axisColor, fontSize: 10, fontFamily: "JetBrains Mono" },
        data: categories,
      },
      yAxis: {
        type: "value",
        name: "Shots",
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: { color: axisColor, fontSize: 10, fontFamily: "JetBrains Mono" },
        splitLine: { lineStyle: { color: gridColor, type: "dashed" } },
      },
      series,
    };
  }, [preview, isDark, axisColor, gridColor]);

  const checkRateOption = useMemo(() => {
    if (!preview) return {};
    return {
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        backgroundColor: isDark ? "#101B2C" : "#FFFFFF",
        borderColor: isDark ? "#22354F" : "#CBD5E1",
        textStyle: { color: isDark ? "#EDF4FC" : "#0D1726", fontSize: 11 },
        formatter: (params: Array<{ name: string; value: number }>) => {
          const item = params[0];
          if (!item) return "";
          return `Detector #${item.name}<br/>Trigger rate: <b>${(item.value * 100).toFixed(1)}%</b>`;
        },
      },
      grid: { left: 48, right: 16, top: 24, bottom: 38 },
      xAxis: {
        type: "category",
        name: "Detector / Stabilizer Check ID",
        nameLocation: "middle",
        nameGap: 24,
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: { color: axisColor, fontSize: 9, fontFamily: "JetBrains Mono" },
        data: preview.check_trigger_rates.map((_, i) => String(i)),
      },
      yAxis: {
        type: "value",
        min: 0,
        max: Math.min(1, Math.max(0.35, ...preview.check_trigger_rates) * 1.15),
        name: "P(s_i = 1)",
        nameTextStyle: { color: axisColor, fontSize: 11 },
        axisLabel: {
          color: axisColor,
          fontSize: 10,
          fontFamily: "JetBrains Mono",
          formatter: (v: number) => `${Math.round(v * 100)}%`,
        },
        splitLine: { lineStyle: { color: gridColor, type: "dashed" } },
      },
      series: [
        {
          type: "bar",
          itemStyle: { color: "#2CE5B5", borderRadius: [3, 3, 0, 0] },
          data: preview.check_trigger_rates,
        },
      ],
    };
  }, [preview, isDark, axisColor, gridColor]);

  const downloadSampleJson = () => {
    if (!preview) return;
    const blob = new Blob([JSON.stringify(preview, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `decoderlab_noise_${preview.code_id}_${preview.noise_type}_p${preview.p}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex flex-col gap-4">
      {/* Channel & Simulation Configurator */}
      <div className="dl-card rounded-xl p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2 border-b border-[var(--dl-border)] pb-3">
          <div className="flex items-center gap-2">
            <Radio className="h-4 w-4 text-[var(--dl-success)]" />
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Physical Noise Channel &amp; Stim Dataset Simulator ({studyCodeId.toUpperCase()})
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Explore error weights, syndrome densities, check trigger rates, and Gate G1 noiseless sanity before decoding.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => {
                const next = seed + 1;
                setSeed(next);
                void runPreview(next);
              }}
              disabled={loading}
              className="dl-btn-secondary inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold text-[var(--dl-text)]"
            >
              <Dice5 className="h-3.5 w-3.5 text-[var(--dl-success)]" />
              {loading ? "Sampling..." : "Re-Sample Live"}
            </button>
            <button
              onClick={onNextStage}
              className="dl-btn-primary inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold"
            >
              Next: Decoders
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        <div className="grid grid-cols-2 gap-3 text-xs md:grid-cols-6">
          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Noise Channel
            </span>
            <select
              value={noiseType}
              onChange={(e) =>
                setNoiseType(
                  e.target.value as "depolarizing" | "z_biased" | "erasure" | "crosstalk"
                )
              }
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
            >
              <option value="depolarizing">Depolarizing</option>
              <option value="z_biased">Cat-Qubit Z-Biased (η)</option>
              <option value="erasure">Heralded Erasure</option>
              <option value="crosstalk">Correlated Crosstalk</option>
            </select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Protocol
            </span>
            <select
              value={simMode}
              onChange={(e) =>
                setSimMode(
                  e.target.value as "code_capacity" | "phenomenological" | "circuit_level"
                )
              }
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
            >
              <option value="code_capacity">code_capacity</option>
              <option value="phenomenological">phenomenological</option>
              <option value="circuit_level">circuit_level (Surface)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Basis
            </span>
            <select
              value={basis}
              onChange={(e) => setBasis(e.target.value as "Z" | "X")}
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
            >
              <option value="Z">Z-Memory (X errors)</option>
              <option value="X">X-Memory (Z errors)</option>
            </select>
          </label>

          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Physical Error p = {pVal.toFixed(3)}
            </span>
            <input
              type="range"
              min={0.005}
              max={0.15}
              step={0.005}
              value={pVal}
              onChange={(e) => setPVal(parseFloat(e.target.value))}
              className="mt-1.5 accent-[var(--dl-primary)]"
            />
          </label>

          {noiseType === "z_biased" ? (
            <label className="flex flex-col gap-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Bias η (Z / X)
              </span>
              <input
                type="number"
                min={1}
                max={1000}
                value={eta}
                onChange={(e) => setEta(Math.max(1, parseFloat(e.target.value) || 10))}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>
          ) : noiseType === "erasure" ? (
            <label className="flex flex-col gap-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Erasure Rate
              </span>
              <input
                type="number"
                step={0.02}
                min={0.01}
                max={0.4}
                value={pErasure}
                onChange={(e) => setPErasure(parseFloat(e.target.value) || 0.08)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>
          ) : noiseType === "crosstalk" ? (
            <label className="flex flex-col gap-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Crosstalk Rate
              </span>
              <input
                type="number"
                step={0.01}
                min={0.01}
                max={0.3}
                value={pCrosstalk}
                onChange={(e) => setPCrosstalk(parseFloat(e.target.value) || 0.04)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
              />
            </label>
          ) : (
            <label className="flex flex-col gap-1">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Rounds
              </span>
              <input
                type="number"
                min={1}
                max={5}
                disabled={simMode === "code_capacity"}
                value={simMode === "code_capacity" ? 1 : rounds}
                onChange={(e) => setRounds(Math.max(1, Math.min(5, parseInt(e.target.value, 10) || 3)))}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)] disabled:opacity-50"
              />
            </label>
          )}

          <label className="flex flex-col gap-1">
            <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
              Preview Shots
            </span>
            <select
              value={shots}
              onChange={(e) => setShots(parseInt(e.target.value, 10))}
              className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
            >
              <option value={100}>100 shots</option>
              <option value={250}>250 shots</option>
              <option value={500}>500 shots</option>
            </select>
          </label>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--dl-error)]/50 bg-[var(--dl-error)]/10 px-4 py-2.5 text-xs text-[var(--dl-error)]">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {preview && (
        <>
          {/* KPI Summary Row */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Gate G1 (Noiseless)
              </div>
              <div className="mt-0.5 flex items-center gap-1.5 text-sm font-bold text-[var(--dl-success)]">
                <ShieldCheck className="h-4 w-4" />
                {preview.gate_g1.passed ? "VERIFIED" : "FAILED"}
              </div>
              <div className="text-[11px] text-[var(--dl-muted)]">
                0 triggers at p = 0
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Non-Zero Syndrome Rate
              </div>
              <div className="font-mono-num mt-0.5 text-base font-bold text-[var(--dl-primary)]">
                {(preview.nonzero_syndrome_rate * 100).toFixed(1)}%
              </div>
              <div className="font-mono-num text-[11px] text-[var(--dl-muted)]">
                mean |s| = {preview.mean_syndrome_weight.toFixed(2)} / {preview.num_detectors}
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Mean Error Weight
              </div>
              <div className="font-mono-num mt-0.5 text-base font-bold text-[var(--dl-error)]">
                {preview.simulation_mode === "code_capacity"
                  ? `${preview.mean_error_weight.toFixed(2)} qubits`
                  : `${preview.rounds} rounds`}
              </div>
              <div className="font-mono-num text-[11px] text-[var(--dl-muted)]">
                eff p_flip = {preview.effective_p_flip.toFixed(4)}
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Channel LLR Prior
              </div>
              <div className="font-mono-num mt-0.5 text-base font-bold text-[var(--dl-text)]">
                {preview.llr_summary.mean.toFixed(2)}
              </div>
              <div className="font-mono-num text-[11px] text-[var(--dl-muted)]">
                range [{preview.llr_summary.min.toFixed(1)}, {preview.llr_summary.max.toFixed(1)}]
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Stim Circuit Hash
              </div>
              <div className="font-mono-num mt-0.5 text-sm font-bold text-[var(--dl-success)]">
                {preview.circuit_hash.slice(0, 12)}
              </div>
              <div className="font-mono-num text-[11px] text-[var(--dl-muted)]">
                {preview.num_detectors} det · {preview.num_observables} obs
              </div>
            </div>
          </div>

          {/* Visual Data Distributions */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
            <div className="dl-card rounded-xl p-4 xl:col-span-6">
              <h3 className="text-sm font-semibold text-[var(--dl-text)]">
                Error &amp; Syndrome Weight Distribution ({preview.shots} Stim Shots)
              </h3>
              <p className="mb-2 text-[11px] text-[var(--dl-muted)]">
                Shows how often multi-qubit errors and stabilizer triggers occur under {preview.noise_type} noise
              </p>
              <EChartBox option={weightDistOption} height={265} renderer="svg" />
            </div>

            <div className="dl-card rounded-xl p-4 xl:col-span-6">
              <h3 className="text-sm font-semibold text-[var(--dl-text)]">
                Per-Detector Trigger Probability Heatmap
              </h3>
              <p className="mb-2 text-[11px] text-[var(--dl-muted)]">
                Uniform bars indicate symmetric bulk checks; spikes reveal boundary effects or correlated crosstalk
              </p>
              <EChartBox option={checkRateOption} height={265} renderer="svg" />
            </div>
          </div>

          {/* Sampled Raw Shots Table */}
          <div className="dl-card rounded-xl p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <CheckCircle2 className="h-4 w-4 text-[var(--dl-success)]" />
                <h3 className="text-sm font-semibold text-[var(--dl-text)]">
                  Sampled Stim Shots Inspector (First 8 of {preview.shots})
                </h3>
              </div>
              <button
                onClick={downloadSampleJson}
                className="dl-btn-secondary inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-[11px] font-medium text-[var(--dl-text)]"
              >
                <Download className="h-3.5 w-3.5" />
                Export Preview JSON
              </button>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--dl-border)] text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                    <th className="pb-2">Shot</th>
                    <th className="pb-2">Error Wt</th>
                    <th className="pb-2">Flipped Qubits</th>
                    <th className="pb-2">Syndrome Wt</th>
                    <th className="pb-2">Triggered Checks</th>
                    <th className="pb-2 text-right">Logical Obs</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--dl-border)]/50">
                  {preview.sample_shots.map((s) => (
                    <tr key={s.shot_id} className="hover:bg-[var(--dl-canvas)]/60">
                      <td className="font-mono-num py-2 text-[var(--dl-muted)]">#{s.shot_id}</td>
                      <td className="font-mono-num py-2 text-[var(--dl-error)]">
                        {s.error_weight ?? "—"}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-text)]">
                        {s.error_qubits && s.error_qubits.length > 0
                          ? `[${s.error_qubits.join(", ")}]`
                          : "none"}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-primary)]">
                        {s.syndrome_weight}
                      </td>
                      <td className="font-mono-num py-2 text-[var(--dl-muted)]">
                        {s.triggered_checks.length > 0
                          ? `[${s.triggered_checks.join(", ")}]`
                          : "trivial (0)"}
                      </td>
                      <td className="font-mono-num py-2 text-right text-[var(--dl-warning)]">
                        [{s.observable.join("")}]
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
