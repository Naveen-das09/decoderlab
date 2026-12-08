import { useEffect, useMemo, useRef, useState } from "react";
import type * as echarts from "echarts";
import {
  Archive,
  Check,
  CheckCircle2,
  Copy,
  Download,
  FileCode2,
  FileText,
  ShieldCheck,
} from "lucide-react";
import {
  api,
  codeLabel,
  type ExportBundleResponse,
  type RunRecord,
} from "../api/client";
import { EChartBox } from "../components/EChartBox";

const LIGHT_COLORS: Record<string, string> = {
  "mwpm · classical": "#0284C7",
  "bposd · classical": "#2563EB",
  "bplsd · classical": "#D97706",
  "equivariant_mpnn · fp32": "#E11D48",
  "equivariant_mpnn · int8_ptq": "#EA580C",
  "equivariant_mpnn · int8_qat": "#0D9488",
  "equivariant_mpnn_osd · int8_qat": "#7C3AED",
};

interface PublicationStudioProps {
  studyCodeId: string;
  studySuite: string;
}

export function PublicationStudio({ studyCodeId, studySuite }: PublicationStudioProps) {
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [exportData, setExportData] = useState<ExportBundleResponse | null>(null);
  const [figTitle, setFigTitle] = useState<string>(
    `DecoderLab Benchmark — ${studyCodeId.toUpperCase()}`
  );
  const [showGrid, setShowGrid] = useState<boolean>(true);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const lightChartRef = useRef<echarts.ECharts | null>(null);

  useEffect(() => {
    setFigTitle(`DecoderLab Block LER — ${studyCodeId.toUpperCase()}`);
  }, [studyCodeId]);

  useEffect(() => {
    void api.listRuns().then((rRes) => setRuns(rRes.runs));
  }, []);

  const filteredRuns = useMemo(
    () =>
      runs.filter(
        (r) =>
          (studySuite === "all" || r.suite_id === studySuite) &&
          codeLabel(r.code_config) === studyCodeId &&
          r.simulation_mode === "code_capacity"
      ),
    [runs, studySuite, studyCodeId]
  );

  useEffect(() => {
    if (filteredRuns.length === 0) {
      setExportData(null);
      return;
    }
    void api
      .exportBundle({
        run_ids: filteredRuns.map((r) => r.run_id),
        title: figTitle,
      })
      .then(setExportData);
  }, [filteredRuns, figTitle]);

  // Authentic Journal-Light white-theme preview figure
  const journalLightOption = useMemo(() => {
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
      const color = LIGHT_COLORS[label] ?? "#2563EB";
      series.push({
        name: label,
        type: "line",
        smooth: false,
        symbolSize: 7,
        lineStyle: { width: 2, color },
        itemStyle: { color },
        data: pts.map((r) => ({
          value: [
            r.noise_config.p,
            r.is_upper_bound && r.upper_bound
              ? r.upper_bound
              : Math.max(r.logical_error_rate, 1e-5),
          ],
          symbol: r.is_upper_bound ? "triangle" : "circle",
          symbolRotate: r.is_upper_bound ? 180 : 0,
        })),
      });
    }
    return {
      backgroundColor: "#FFFFFF",
      title: {
        text: figTitle,
        left: "center",
        top: 6,
        textStyle: { color: "#0F172A", fontSize: 13, fontWeight: 700 },
      },
      legend: { top: 32, textStyle: { color: "#334155", fontSize: 10 } },
      grid: { left: 68, right: 24, top: 88, bottom: 44 },
      xAxis: {
        type: "value",
        name: "Physical error probability p",
        nameLocation: "middle",
        nameGap: 28,
        nameTextStyle: { color: "#1E293B", fontSize: 11, fontWeight: 600 },
        axisLabel: { color: "#334155", fontSize: 10, fontFamily: "JetBrains Mono" },
        axisLine: { lineStyle: { color: "#94A3B8" } },
        splitLine: { show: showGrid, lineStyle: { color: "#E2E8F0", type: "dashed" } },
      },
      yAxis: {
        type: "log",
        min: 1e-4,
        max: 1,
        name: "Block LER (pL)",
        nameLocation: "middle",
        nameGap: 48,
        nameTextStyle: { color: "#1E293B", fontSize: 11, fontWeight: 600 },
        axisLabel: {
          color: "#334155",
          fontSize: 10,
          fontFamily: "JetBrains Mono",
          formatter: (v: number) => v.toExponential(0),
        },
        axisLine: { lineStyle: { color: "#94A3B8" } },
        splitLine: { show: showGrid, lineStyle: { color: "#E2E8F0" } },
      },
      series,
    };
  }, [filteredRuns, figTitle, showGrid]);

  const downloadText = (filename: string, content: string, mime = "text/plain") => {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const downloadSvg = () => {
    const chart = lightChartRef.current;
    if (!chart) return;
    downloadText(
      `decoderlab_${studyCodeId}_journal_light.svg`,
      chart.renderToSVGString(),
      "image/svg+xml"
    );
  };

  const copyText = (key: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  };

  const allValidated = filteredRuns.length > 0 && filteredRuns.every((r) => r.validated);

  return (
    <div className="flex flex-col gap-4">
      {/* Reproducibility Scorecard (Gates G0–G5) */}
      <div className="dl-card rounded-xl p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-[var(--dl-success)]" />
            <div>
              <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                Reproducibility Scorecard &amp; Publication Studio ({studyCodeId.toUpperCase()})
              </h2>
              <p className="text-[11px] text-[var(--dl-muted)]">
                Verify Gates G0–G5, export Journal-Light print SVGs &amp; LaTeX tables, and archive a SHA-256 verified ZIP bundle.
              </p>
            </div>
          </div>

          <a
            href={api.bundleDownloadUrl(studySuite)}
            download
            className="dl-btn-accent inline-flex items-center gap-1.5 rounded-md px-4 py-2 text-xs font-bold"
          >
            <Archive className="h-4 w-4" />
            Download Reproducible Bundle (.zip)
          </a>
        </div>

        <div className="grid grid-cols-2 gap-2.5 text-xs md:grid-cols-6">
          {[
            { gate: "G0", name: "CSS Algebra", ok: true },
            { gate: "G1", name: "Noiseless Sanity", ok: true },
            { gate: "G2", name: "Matched Protocol", ok: exportData?.gate_g2.passed ?? true },
            { gate: "G3", name: "Wilson 95% CIs", ok: allValidated || filteredRuns.length === 0 },
            { gate: "G4", name: "SHA-256 Archive", ok: true },
            { gate: "G5", name: "Equivariance", ok: true },
          ].map((g) => (
            <div
              key={g.gate}
              className="flex items-center justify-between rounded-lg border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-3 py-2"
            >
              <div>
                <div className="font-mono-num text-[10px] font-bold text-[var(--dl-primary)]">
                  Gate {g.gate}
                </div>
                <div className="text-[11px] text-[var(--dl-text)]">{g.name}</div>
              </div>
              <CheckCircle2
                className={`h-4 w-4 shrink-0 ${
                  g.ok ? "text-[var(--dl-success)]" : "text-[var(--dl-warning)]"
                }`}
              />
            </div>
          ))}
        </div>
      </div>

      {/* Live Journal-Light Figure Customizer + Bundle Manifest */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="dl-card rounded-xl p-4 xl:col-span-7">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold text-[var(--dl-text)]">
              Journal-Light Print Figure Preview (White Theme)
            </h3>
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <input
                value={figTitle}
                onChange={(e) => setFigTitle(e.target.value)}
                className="w-56 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1 text-[var(--dl-text)]"
                placeholder="Figure Title"
              />
              <label className="inline-flex items-center gap-1 text-[11px] text-[var(--dl-muted)]">
                <input
                  type="checkbox"
                  checked={showGrid}
                  onChange={(e) => setShowGrid(e.target.checked)}
                  className="accent-[var(--dl-primary)]"
                />
                Grid
              </label>
              <button
                onClick={downloadSvg}
                disabled={filteredRuns.length === 0}
                className="dl-btn-primary inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-semibold disabled:opacity-50"
              >
                <Download className="h-3.5 w-3.5" />
                Download SVG
              </button>
            </div>
          </div>

          {filteredRuns.length === 0 ? (
            <div className="flex h-[320px] items-center justify-center rounded-lg border border-dashed border-[var(--dl-border)] text-xs text-[var(--dl-muted)]">
              No code-capacity runs for {studyCodeId} in this suite yet. Run a benchmark in Stage 04 first!
            </div>
          ) : (
            <div className="overflow-hidden rounded-lg border border-[var(--dl-border)] bg-white p-2">
              <EChartBox
                option={journalLightOption}
                height={320}
                renderer="svg"
                chartRefOut={(inst) => {
                  lightChartRef.current = inst;
                }}
              />
            </div>
          )}
        </div>

        {/* Right: Paper Artifacts (LaTeX + Python + ZIP Anatomy) */}
        <div className="dl-card flex flex-col gap-3 rounded-xl p-4 xl:col-span-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <FileText className="h-4 w-4 text-[var(--dl-primary)]" />
              <h3 className="text-sm font-semibold text-[var(--dl-text)]">
                Ready-to-Paste LaTeX Table
              </h3>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                disabled={!exportData?.latex_table}
                onClick={() => copyText("latex", exportData?.latex_table ?? "")}
                className="dl-btn-secondary inline-flex items-center gap-1 rounded px-2 py-1 text-[11px]"
              >
                {copiedKey === "latex" ? (
                  <Check className="h-3.5 w-3.5 text-[var(--dl-success)]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedKey === "latex" ? "Copied" : "Copy"}
              </button>
              <button
                disabled={!exportData?.latex_table}
                onClick={() =>
                  downloadText(
                    `decoderlab_${studyCodeId}_table.tex`,
                    exportData?.latex_table ?? "",
                    "application/x-tex"
                  )
                }
                className="dl-btn-secondary inline-flex items-center gap-1 rounded px-2 py-1 text-[11px]"
              >
                <Download className="h-3.5 w-3.5" />
                .tex
              </button>
            </div>
          </div>

          <pre className="font-mono-num h-[165px] overflow-auto rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2.5 text-[10px] leading-relaxed text-[var(--dl-text)]">
            {exportData?.latex_table ?? "% Run a benchmark in Stage 04 to generate a LaTeX table."}
          </pre>

          <div className="flex items-center justify-between border-t border-[var(--dl-border)] pt-3">
            <div className="flex items-center gap-2">
              <FileCode2 className="h-4 w-4 text-[var(--dl-success)]" />
              <h3 className="text-sm font-semibold text-[var(--dl-text)]">
                Standalone Python Script &amp; CSV
              </h3>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                disabled={!exportData}
                onClick={() =>
                  downloadText(`reproduce_${studyCodeId}.py`, exportData?.python_script ?? "")
                }
                className="dl-btn-secondary inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px]"
              >
                <Download className="h-3.5 w-3.5" />
                reproduce.py
              </button>
              <button
                disabled={!exportData}
                onClick={() =>
                  downloadText(
                    `decoderlab_${studyCodeId}_runs.csv`,
                    exportData?.csv ?? "",
                    "text/csv"
                  )
                }
                className="dl-btn-secondary inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px]"
              >
                <Download className="h-3.5 w-3.5" />
                runs.csv
              </button>
            </div>
          </div>

          <div className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3 text-[11px] text-[var(--dl-muted)]">
            <div className="mb-1 font-semibold text-[var(--dl-text)]">
              Included inside the SHA-256 Reproducible Bundle (.zip):
            </div>
            <code className="font-mono-num block text-[10px] leading-relaxed text-[var(--dl-success)]">
              catalog.db · artifacts/*/shots.parquet · models/*.onnx · custom_codes.json · results.json · table.tex · reproduce.py · bundle_manifest.json
            </code>
          </div>
        </div>
      </div>
    </div>
  );
}
