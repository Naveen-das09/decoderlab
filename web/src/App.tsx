import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BookOpen,
  Command,
  FlaskConical,
  Gauge,
  HelpCircle,
  Hexagon,
  Moon,
  Sun,
  X,
} from "lucide-react";
import {
  api,
  type CodeConfig,
  type CodePreset,
  type HealthResponse,
  type QuantFlipRecord,
  type RunRecord,
  type WorkspaceTab,
} from "./api/client";
import { CommandPalette, type CommandItem } from "./components/CommandPalette";
import { CodeSymmetryStudio } from "./workspaces/CodeSymmetryStudio";
import { ExperimentPublicationStudio } from "./workspaces/ExperimentPublicationStudio";
import { HardwareQuantizationArena } from "./workspaces/HardwareQuantizationArena";
import {
  PrecisionDebuggerAgent,
  type DeepLinkShot,
} from "./workspaces/PrecisionDebuggerAgent";

function readInitialTab(): WorkspaceTab {
  const params = new URLSearchParams(window.location.search);
  const tab = params.get("tab");
  if (tab === "codes" || tab === "experiments" || tab === "hardware" || tab === "debugger") {
    return tab;
  }
  if (tab === "arena") return "experiments";
  return "codes";
}

export function App() {
  const [tab, setTab] = useState<WorkspaceTab>(readInitialTab);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<CodePreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("bb18");
  const [benchmarkTargetCode, setBenchmarkTargetCode] = useState<string | null>(null);
  const [debuggerTarget, setDebuggerTarget] = useState<DeepLinkShot | null>(null);
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [showGuide, setShowGuide] = useState<boolean>(false);

  // Sync theme class on document root
  useEffect(() => {
    const root = document.documentElement;
    if (theme === "light") {
      root.classList.add("light");
      root.classList.remove("dark");
    } else {
      root.classList.add("dark");
      root.classList.remove("light");
    }
  }, [theme]);

  // Sync active workspace to URL query params for shareable links
  useEffect(() => {
    const url = new URL(window.location.href);
    url.searchParams.set("tab", tab);
    url.searchParams.set("code", selectedPresetId);
    window.history.replaceState({}, "", url.toString());
  }, [tab, selectedPresetId]);

  // Global keyboard shortcuts: Cmd/Ctrl+K, 1/2/3/4 workspace switch
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "1") setTab("codes");
      if (e.key === "2") setTab("experiments");
      if (e.key === "3") setTab("hardware");
      if (e.key === "4") setTab("debugger");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const refreshCatalog = async () => {
    const [h, p] = await Promise.all([api.health(), api.codePresets()]);
    setHealth(h);
    setPresets(p.presets);
  };

  useEffect(() => {
    void refreshCatalog();
  }, []);

  const handleBenchmarkCode = (codeId: string) => {
    setBenchmarkTargetCode(codeId);
    setTab("experiments");
  };

  const handleOpenInDebugger = (cfg: CodeConfig) => {
    setDebuggerTarget({ codeConfig: cfg });
    setTab("debugger");
  };

  const handleInspectRunInDebugger = async (run: RunRecord) => {
    const res = await api.getRunShots(run.run_id);
    const failed = res.shots.find((s) => s.logical_error) ?? res.shots[0];
    setDebuggerTarget({ run, codeConfig: run.code_config, shot: failed });
    setTab("debugger");
  };

  const handleInspectFlipInDebugger = (flip: QuantFlipRecord) => {
    const sample = flip.sample_flip_shots[0];
    setDebuggerTarget({
      codeConfig: flip.code_config,
      errorVector: sample?.error,
    });
    setTab("debugger");
  };

  const commandItems: CommandItem[] = useMemo(() => {
    const base: CommandItem[] = [
      {
        id: "tab-codes",
        label: "01 · Code Studio (Construct, Verify & Orbits)",
        group: "Workflow",
        hint: "1",
        action: () => setTab("codes"),
      },
      {
        id: "tab-experiments",
        label: "02 · Experiment & Publication Studio (Sweeps, LER, LaTeX, ZIP)",
        group: "Workflow",
        hint: "2",
        action: () => setTab("experiments"),
      },
      {
        id: "tab-hardware",
        label: "03 · Hardware & Quantization (QPU Clocks, INT8, BYO-HPC)",
        group: "Workflow",
        hint: "3",
        action: () => setTab("hardware"),
      },
      {
        id: "tab-debugger",
        label: "04 · Live Debugger & Agent (CPU Sandbox, MCP Traces)",
        group: "Workflow",
        hint: "4",
        action: () => setTab("debugger"),
      },
      {
        id: "toggle-theme",
        label: `Switch to ${theme === "dark" ? "Precision Light" : "Precision Dark"} Theme`,
        group: "Appearance",
        action: () => setTheme((t) => (t === "dark" ? "light" : "dark")),
      },
    ];
    for (const p of presets) {
      base.push({
        id: `preset-${p.id}`,
        label: `Inspect ${p.label}`,
        group: "Code",
        action: () => {
          setSelectedPresetId(p.id);
          setTab("codes");
        },
      });
    }
    return base;
  }, [presets, theme]);

  const navItems: Array<{
    id: WorkspaceTab;
    num: string;
    label: string;
    sub: string;
    icon: typeof Hexagon;
  }> = [
    {
      id: "codes",
      num: "01",
      label: "Code Studio",
      sub: "Construct · Verify · Orbits",
      icon: Hexagon,
    },
    {
      id: "experiments",
      num: "02",
      label: "Experiments & Pub",
      sub: "Sweeps · LER · LaTeX · ZIP",
      icon: FlaskConical,
    },
    {
      id: "hardware",
      num: "03",
      label: "Hardware & Quant",
      sub: "QPU Clocks · INT8 · HPC",
      icon: Gauge,
    },
    {
      id: "debugger",
      num: "04",
      label: "Debugger & Agent",
      sub: "Live CPU · MCP Traces",
      icon: Activity,
    },
  ];

  const activeNav = navItems.find((n) => n.id === tab) ?? navItems[0];

  return (
    <div className="dl-workspace-bg flex min-h-screen text-[var(--dl-text)]">
      {/* Calm Precision Left Rail (236px) */}
      <aside className="flex w-[236px] shrink-0 flex-col justify-between border-r border-[var(--dl-border)] bg-[var(--dl-surface)]/95 p-3.5 backdrop-blur-md">
        <div className="flex flex-col gap-5">
          {/* Brand Header with Custom DecoderLab Mark */}
          <div className="flex items-center gap-2.5 rounded-lg px-1.5 py-1">
            <div className="relative h-9 w-9 shrink-0 overflow-hidden rounded-lg border border-[var(--dl-primary)]/35 bg-[#09101D] shadow-[0_0_18px_-4px_rgba(44,229,181,0.45)]">
              <img
                src="/decoderlab-mark.png"
                alt="DecoderLab Emblem"
                className="h-full w-full object-cover"
              />
            </div>
            <div className="min-w-0">
              <div className="text-[15px] font-bold tracking-tight text-[var(--dl-text)]">
                Decoder<span className="text-[var(--dl-success)]">Lab</span>
              </div>
              <div className="font-mono-num text-[10px] tracking-wide text-[var(--dl-muted)]">
                QEC &amp; AI · v{health?.version ?? "0.1.0"}
              </div>
            </div>
          </div>

          {/* 4-Stage Research Workflow Pipeline */}
          <nav className="flex flex-col gap-1.5">
            <div className="mb-0.5 px-2 text-[10px] font-semibold uppercase tracking-widest text-[var(--dl-muted)]">
              Research Pipeline
            </div>
            {navItems.map((item, idx) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`group relative flex items-start gap-2.5 rounded-lg px-2.5 py-2.5 text-left transition-all ${
                    active
                      ? "border border-[var(--dl-primary)]/40 bg-gradient-to-r from-[var(--dl-primary)]/18 via-[var(--dl-primary)]/8 to-transparent text-[var(--dl-text)] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                      : "border border-transparent text-[var(--dl-muted)] hover:border-[var(--dl-border)] hover:bg-[var(--dl-surface-2)]/70 hover:text-[var(--dl-text)]"
                  }`}
                >
                  {active && (
                    <span className="absolute inset-y-2 left-0 w-[3px] rounded-r-full bg-gradient-to-b from-[var(--dl-primary)] to-[var(--dl-success)] shadow-[0_0_10px_rgba(44,229,181,0.8)]" />
                  )}
                  <Icon
                    className={`mt-0.5 h-4 w-4 shrink-0 transition-colors ${
                      active
                        ? "text-[var(--dl-success)]"
                        : "text-[var(--dl-muted)] group-hover:text-[var(--dl-primary)]"
                    }`}
                  />
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between gap-1 text-xs font-semibold">
                      <span className="flex items-center gap-1.5 truncate">
                        <span
                          className={`font-mono-num text-[10px] ${
                            active ? "text-[var(--dl-primary)]" : "text-[var(--dl-muted)]"
                          }`}
                        >
                          {item.num}
                        </span>
                        <span className="truncate">{item.label}</span>
                      </span>
                      <kbd className="font-mono-num rounded bg-[var(--dl-canvas)]/70 px-1 text-[9px] text-[var(--dl-muted)] opacity-0 transition-opacity group-hover:opacity-100">
                        {idx + 1}
                      </kbd>
                    </div>
                    <div className="truncate text-[10px] text-[var(--dl-muted)]">{item.sub}</div>
                  </div>
                </button>
              );
            })}
          </nav>

          {/* Active Dataset Provenance Card */}
          <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-canvas)]/90 p-3 text-[11px] shadow-[inset_0_1px_0_rgba(255,255,255,0.03)]">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Active Catalog
              </span>
              <span className="inline-flex items-center gap-1.5 text-[10px] font-semibold text-[var(--dl-success)]">
                <span className="relative flex h-2 w-2">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[var(--dl-success)] opacity-45" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-[var(--dl-success)]" />
                </span>
                CPU Live
              </span>
            </div>
            <div className="font-mono-num truncate font-semibold text-[var(--dl-text)]">
              {health?.suites[0] ?? "v1_flagship_seed"}
            </div>
            <div className="font-mono-num mt-2 grid grid-cols-2 gap-x-2 gap-y-1 border-t border-[var(--dl-border)]/70 pt-2 text-[10px] text-[var(--dl-muted)]">
              <span>
                <strong className="text-[var(--dl-text)]">{health?.counts.runs ?? 0}</strong> runs
              </span>
              <span>
                <strong className="text-[var(--dl-text)]">{health?.counts.models ?? 0}</strong> ONNX
              </span>
              <span>
                <strong className="text-[var(--dl-text)]">{health?.counts.latency_profiles ?? 0}</strong> profs
              </span>
              <span>
                <strong className="text-[var(--dl-success)]">{health?.counts.custom_codes ?? 0}</strong> custom
              </span>
            </div>
          </div>
        </div>

        {/* Footer Links */}
        <div className="flex flex-col gap-1.5 border-t border-[var(--dl-border)] pt-3 text-[11px] text-[var(--dl-muted)]">
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded-md px-2 py-1.5 hover:bg-[var(--dl-surface-2)] hover:text-[var(--dl-text)]"
          >
            <BookOpen className="h-3.5 w-3.5 text-[var(--dl-primary)]" />
            OpenAPI /docs
          </a>
          <div className="px-2 text-[10px] text-[var(--dl-muted)]/85">
            Apache-2.0 · PyTorch-free ONNX
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Precision Glass Breadcrumb Bar */}
        <header className="sticky top-0 z-30 flex h-[52px] shrink-0 items-center justify-between border-b border-[var(--dl-border)] bg-[var(--dl-surface)]/85 px-5 backdrop-blur-md">
          <div className="pointer-events-none absolute inset-x-0 bottom-0 h-[1px] bg-gradient-to-r from-transparent via-[var(--dl-primary)]/35 to-transparent" />
          <div className="flex items-center gap-2 text-xs">
            <span className="font-medium text-[var(--dl-muted)]">
              Decoder<span className="text-[var(--dl-success)]">Lab</span>
            </span>
            <span className="text-[var(--dl-border-strong)]">/</span>
            <span className="font-mono-num rounded bg-[var(--dl-primary)]/12 px-1.5 py-0.5 text-[10px] font-semibold text-[var(--dl-primary)]">
              {activeNav.num}
            </span>
            <span className="font-semibold text-[var(--dl-text)]">{activeNav.label}</span>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowGuide((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1.5 text-xs font-medium ${
                showGuide
                  ? "border-[var(--dl-success)]/60 bg-[var(--dl-success)]/12 text-[var(--dl-success)]"
                  : "dl-btn-secondary text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
              }`}
              title="Toggle step-by-step workspace guide"
            >
              <HelpCircle className="h-3.5 w-3.5" />
              <span>How to Use</span>
            </button>

            <button
              onClick={() => setPaletteOpen(true)}
              className="dl-btn-secondary inline-flex items-center gap-2 rounded-md px-2.5 py-1.5 text-xs font-medium text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
            >
              <Command className="h-3.5 w-3.5" />
              <span>Quick Jump</span>
              <kbd className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-1 text-[10px]">
                ⌘K
              </kbd>
            </button>

            <button
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="dl-btn-secondary rounded-md p-1.5 text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
              title="Toggle Precision Dark / Light Theme"
            >
              {theme === "dark" ? <Sun className="h-3.5 w-3.5" /> : <Moon className="h-3.5 w-3.5" />}
            </button>
          </div>
        </header>

        {/* Active Workspace Canvas */}
        <main className="flex-1 overflow-y-auto p-5">
          {showGuide && (
            <div className="mb-4 flex items-start justify-between gap-4 rounded-lg border border-[var(--dl-primary)]/35 bg-[var(--dl-surface)] px-4 py-3 text-xs">
              <div className="flex flex-col gap-1.5">
                <div className="flex items-center gap-2">
                  <span className="rounded bg-[var(--dl-primary)]/20 px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider text-[var(--dl-primary)]">
                    Quick Guide · {activeNav.num} {activeNav.label}
                  </span>
                </div>
                <div className="grid grid-cols-1 gap-2 pt-0.5 text-[11px] text-[var(--dl-text)] md:grid-cols-3">
                  {tab === "codes" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">1. Explore Orbits:</strong>{" "}
                        Click any <code>O0–O5</code> pill or colored cell in <code>H_Z / H_X</code> to see shared weights in <code>EquivariantMPNN</code>.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">2. Build &amp; Save Custom:</strong>{" "}
                        Click <strong>+ Build Custom Code</strong> to construct BB, HGP, or Raw CSS <code>(H_X, H_Z)</code> codes and save to your lab catalog.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">3. Handoff to Benchmark:</strong>{" "}
                        Click <strong>Benchmark Code</strong> to jump straight to 02 Experiments &amp; Pub pre-configured for this code.
                      </div>
                    </>
                  )}
                  {tab === "experiments" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">1. Run Live Sweep:</strong>{" "}
                        Click <strong>+ New Experiment</strong> to simulate Depolarizing, Z-Biased, Erasure, or Crosstalk noise live on CPU.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">2. Inspect &amp; Debug:</strong>{" "}
                        Click any curve point or table row for Wilson 95% CIs, SHA-256 hashes, and one-click failed-shot debugging.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">3. Publish &amp; Archive:</strong>{" "}
                        Open <strong>Publication &amp; Export Kit</strong> for white-theme SVGs, copyable LaTeX tables, Python scripts, and SHA-256 ZIP bundles.
                      </div>
                    </>
                  )}
                  {tab === "hardware" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">1. Check QPU Deadlines:</strong>{" "}
                        Switch <strong>QPU Clock Deadline</strong> (1 µs / 100 µs / 1 ms) and <strong>B=1 vs B=64</strong> to see backlog feasibility.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">2. Audit INT8 Flips:</strong>{" "}
                        Compare FP32 vs. static INT8-PTQ/QAT compression and click <strong>Debug →</strong> to inspect any quantization flip shot.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">3. Train on Your Compute:</strong>{" "}
                        Copy the pre-filled CLI / Slurm commands below to train and benchmark on your own GPU or HPC cluster.
                      </div>
                    </>
                  )}
                  {tab === "debugger" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">1. Inject Errors Live:</strong>{" "}
                        Click data qubits (or <strong>Sample</strong>) to run FP32 ONNX, INT8-QAT ONNX &amp; BP+OSD live on CPU.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">2. Spot INT8 Drift:</strong>{" "}
                        Toggle <code>|Δp| FP32 vs INT8</code> or click a decoder card to inspect its correction ring <code>C</code> on the graph.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">3. Run MCP Agent:</strong>{" "}
                        Click <strong>Run Diagnosis</strong> on the right (no key needed, or BYOK) or click <code>shot_id ↗</code> to replay failed shots.
                      </div>
                    </>
                  )}
                </div>
              </div>
              <button
                onClick={() => setShowGuide(false)}
                className="rounded p-1 text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)] hover:text-[var(--dl-text)]"
                title="Hide guide"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          )}

          {tab === "codes" && (
            <CodeSymmetryStudio
              presets={presets}
              selectedPresetId={selectedPresetId}
              onSelectPresetId={setSelectedPresetId}
              onOpenInDebugger={handleOpenInDebugger}
              onBenchmarkCode={handleBenchmarkCode}
              onCodesChanged={() => void refreshCatalog()}
            />
          )}
          {tab === "experiments" && (
            <ExperimentPublicationStudio
              theme={theme}
              presets={presets}
              targetCodeId={benchmarkTargetCode}
              autoOpenRunner={benchmarkTargetCode !== null}
              onClearTarget={() => setBenchmarkTargetCode(null)}
              onInspectShotInDebugger={(r) => void handleInspectRunInDebugger(r)}
            />
          )}
          {tab === "hardware" && (
            <HardwareQuantizationArena
              theme={theme}
              presets={presets}
              onInspectFlipInDebugger={handleInspectFlipInDebugger}
            />
          )}
          {tab === "debugger" && (
            <PrecisionDebuggerAgent presets={presets} initialTarget={debuggerTarget} />
          )}
        </main>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        items={commandItems}
        onSwitchTab={setTab}
      />
    </div>
  );
}

export default App;
