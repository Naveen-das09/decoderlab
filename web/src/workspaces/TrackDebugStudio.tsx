import { useEffect, useMemo, useState } from "react";
import { Activity, ArrowRight, CheckCircle2, GitCompare, Search, Table2 } from "lucide-react";
import { api, codeLabel, type CodePreset, type RunRecord } from "../api/client";
import { PrecisionDebuggerAgent, type DeepLinkShot } from "./PrecisionDebuggerAgent";

interface TrackDebugStudioProps {
  presets: CodePreset[];
  studyCodeId: string;
  initialTarget: DeepLinkShot | null;
  onInspectRunInDebugger: (run: RunRecord) => void;
  onNextStage: () => void;
}

export function TrackDebugStudio({
  presets,
  studyCodeId,
  initialTarget,
  onInspectRunInDebugger,
  onNextStage,
}: TrackDebugStudioProps) {
  const [subMode, setSubMode] = useState<"debugger" | "tracker">(
    initialTarget ? "debugger" : "tracker"
  );
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [query, setQuery] = useState<string>("");
  const [compareIds, setCompareIds] = useState<string[]>([]);

  useEffect(() => {
    void api.listRuns().then((r) => setRuns(r.runs));
  }, []);

  // Automatically focus live debugger when user deep-links a failed shot or INT8 flip
  useEffect(() => {
    if (initialTarget) {
      setSubMode("debugger");
    }
  }, [initialTarget]);

  const filteredRuns = useMemo(() => {
    const q = query.trim().toLowerCase();
    return runs
      .filter((r) => {
        if (!q) return true;
        const hay = `${r.run_id} ${r.suite_id} ${codeLabel(r.code_config)} ${r.decoder_config.name} ${r.noise_config.noise_type} ${r.basis}`.toLowerCase();
        return hay.includes(q);
      })
      .sort((a, b) => {
        const aMatch = codeLabel(a.code_config) === studyCodeId ? 0 : 1;
        const bMatch = codeLabel(b.code_config) === studyCodeId ? 0 : 1;
        if (aMatch !== bMatch) return aMatch - bMatch;
        return a.noise_config.p - b.noise_config.p;
      });
  }, [runs, query, studyCodeId]);

  const toggleCompare = (runId: string) => {
    setCompareIds((prev) => {
      if (prev.includes(runId)) return prev.filter((x) => x !== runId);
      return [...prev.slice(-1), runId];
    });
  };

  const comparedRuns = useMemo(
    () => compareIds.map((id) => runs.find((r) => r.run_id === id)).filter(Boolean) as RunRecord[],
    [compareIds, runs]
  );

  const studyConfig = useMemo(() => {
    const found = presets.find((p) => p.id === studyCodeId);
    return found?.config ?? { family: "bb" as const, preset: "bb18" };
  }, [presets, studyCodeId]);

  return (
    <div className="flex flex-col gap-4">
      {/* Sub-mode Switcher: W&B Run Tracker vs. Live Shot Debugger & Agent */}
      <div className="dl-card flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3 text-xs">
        <div className="inline-flex rounded-lg border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5">
          <button
            onClick={() => setSubMode("tracker")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-semibold ${
              subMode === "tracker"
                ? "bg-[var(--dl-primary)] text-[#08101D]"
                : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
            }`}
          >
            <Table2 className="h-3.5 w-3.5" />
            Experiment Run Tracker ({runs.length})
          </button>
          <button
            onClick={() => setSubMode("debugger")}
            className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 font-semibold ${
              subMode === "debugger"
                ? "bg-[var(--dl-primary)] text-[#08101D]"
                : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
            }`}
          >
            <Activity className="h-3.5 w-3.5" />
            Live CPU Debugger &amp; Diagnosis Agent
          </button>
        </div>

        <button
          onClick={onNextStage}
          className="dl-btn-primary inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold"
        >
          Next: Publish &amp; Export
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>

      {subMode === "tracker" ? (
        <div className="flex flex-col gap-4">
          {/* Side-by-Side Run Diff Card (W&B style) */}
          {comparedRuns.length === 2 && (
            <div className="dl-card rounded-xl border-[var(--dl-primary)]/45 p-4 text-xs">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2 font-semibold text-[var(--dl-text)]">
                  <GitCompare className="h-4 w-4 text-[var(--dl-primary)]" />
                  Side-by-Side Run Comparison
                </div>
                <button
                  onClick={() => setCompareIds([])}
                  className="text-[11px] text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                >
                  Clear comparison
                </button>
              </div>
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {comparedRuns.map((r, idx) => (
                  <div
                    key={r.run_id}
                    className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3"
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono-num font-bold text-[var(--dl-primary)]">
                        Run {idx === 0 ? "A" : "B"} · {r.run_id}
                      </span>
                      <span className="font-mono-num text-[10px] text-[var(--dl-muted)]">
                        {r.suite_id}
                      </span>
                    </div>
                    <div className="mt-2 grid grid-cols-2 gap-y-1 text-[11px]">
                      <span className="text-[var(--dl-muted)]">Code / Decoder</span>
                      <span className="font-mono-num text-right text-[var(--dl-text)]">
                        {codeLabel(r.code_config)} · {r.decoder_config.name}
                      </span>
                      <span className="text-[var(--dl-muted)]">Noise / Basis / p</span>
                      <span className="font-mono-num text-right text-[var(--dl-text)]">
                        {r.noise_config.noise_type} · {r.basis} · {r.noise_config.p}
                      </span>
                      <span className="text-[var(--dl-muted)]">Block LER (95% CI)</span>
                      <span className="font-mono-num text-right text-[var(--dl-primary)]">
                        {(r.logical_error_rate * 100).toFixed(2)}% [{(r.ci_low * 100).toFixed(1)}–
                        {(r.ci_high * 100).toFixed(1)}%]
                      </span>
                      <span className="text-[var(--dl-muted)]">Shots / Fails</span>
                      <span className="font-mono-num text-right text-[var(--dl-text)]">
                        {r.num_shots} / {r.num_logical_errors}
                      </span>
                      <span className="text-[var(--dl-muted)]">p99 Latency</span>
                      <span className="font-mono-num text-right text-[var(--dl-warning)]">
                        {r.latency.p99_us.toFixed(1)} µs
                      </span>
                      <span className="text-[var(--dl-muted)]">Circuit SHA-256</span>
                      <span className="font-mono-num text-right text-[var(--dl-success)]">
                        {r.circuit_hash.slice(0, 12)}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* Full Experiment Ledger */}
          <div className="dl-card rounded-xl p-4">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                  Experiment Run Ledger (SQLite + Parquet Provenance)
                </h2>
                <p className="text-[11px] text-[var(--dl-muted)]">
                  Select any 2 runs to diff side-by-side, or click Debug Shot to load failed shots in the Live CPU Debugger.
                </p>
              </div>
              <div className="relative">
                <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-[var(--dl-muted)]" />
                <input
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                  placeholder="Filter suite, code, decoder..."
                  className="font-mono-num w-60 rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] py-1.5 pl-8 pr-3 text-xs text-[var(--dl-text)]"
                />
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--dl-border)] text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                    <th className="pb-2 pr-2">Diff</th>
                    <th className="pb-2">Run ID</th>
                    <th className="pb-2">Suite</th>
                    <th className="pb-2">Code</th>
                    <th className="pb-2">Decoder</th>
                    <th className="pb-2">p</th>
                    <th className="pb-2">Shots</th>
                    <th className="pb-2">Block LER</th>
                    <th className="pb-2">
                      p99 <span className="normal-case">(µs)</span>
                    </th>
                    <th className="pb-2">Gates</th>
                    <th className="pb-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--dl-border)]/50">
                  {filteredRuns.slice(0, 50).map((r) => {
                    const checked = compareIds.includes(r.run_id);
                    const prec = String(r.decoder_config.params?.precision ?? "classical");
                    return (
                      <tr
                        key={r.run_id}
                        className={`hover:bg-[var(--dl-canvas)]/60 ${
                          checked ? "bg-[var(--dl-primary)]/10" : ""
                        }`}
                      >
                        <td className="py-2 pr-2">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleCompare(r.run_id)}
                            className="accent-[var(--dl-primary)]"
                          />
                        </td>
                        <td className="font-mono-num py-2 text-[var(--dl-muted)]">{r.run_id}</td>
                        <td className="font-mono-num py-2 text-[var(--dl-muted)]">{r.suite_id}</td>
                        <td className="font-mono-num py-2 font-semibold text-[var(--dl-text)]">
                          {codeLabel(r.code_config)}
                        </td>
                        <td className="font-mono-num py-2 text-[var(--dl-text)]">
                          {r.decoder_config.name}
                          <span className="ml-1 text-[10px] text-[var(--dl-muted)]">({prec})</span>
                        </td>
                        <td className="font-mono-num py-2 text-[var(--dl-text)]">
                          {r.noise_config.p}
                        </td>
                        <td className="font-mono-num py-2 text-[var(--dl-muted)]">{r.num_shots}</td>
                        <td className="font-mono-num py-2 text-[var(--dl-primary)]">
                          {(r.logical_error_rate * 100).toFixed(2)}%
                        </td>
                        <td className="font-mono-num py-2 text-[var(--dl-warning)]">
                          {r.latency.p99_us.toFixed(1)}
                        </td>
                        <td className="py-2">
                          <span className="inline-flex items-center gap-1 rounded bg-[var(--dl-success)]/15 px-1.5 py-0.5 text-[10px] font-semibold text-[var(--dl-success)]">
                            <CheckCircle2 className="h-3 w-3" />
                            G0–G3
                          </span>
                        </td>
                        <td className="py-2 text-right">
                          <button
                            onClick={() => {
                              onInspectRunInDebugger(r);
                              setSubMode("debugger");
                            }}
                            className="rounded border border-[var(--dl-border)] px-2 py-0.5 text-[11px] text-[var(--dl-primary)] hover:border-[var(--dl-primary)]"
                          >
                            Debug Shot →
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
      ) : (
        <PrecisionDebuggerAgent
          presets={presets}
          initialTarget={initialTarget ?? { codeConfig: studyConfig }}
        />
      )}
    </div>
  );
}
