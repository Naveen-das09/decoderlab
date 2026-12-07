import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  Command,
  Cpu,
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
import { QuantLatencyArena } from "./workspaces/QuantLatencyArena";
import {
  PrecisionDebuggerAgent,
  type DeepLinkShot,
} from "./workspaces/PrecisionDebuggerAgent";

function readInitialTab(): WorkspaceTab {
  const params = new URLSearchParams(window.location.search);
  const tab = params.get("tab");
  if (tab === "codes" || tab === "arena" || tab === "debugger") return tab;
  return "codes";
}

export function App() {
  const [tab, setTab] = useState<WorkspaceTab>(readInitialTab);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<CodePreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("bb18");
  const [debuggerTarget, setDebuggerTarget] = useState<DeepLinkShot | null>(null);
  const [paletteOpen, setPaletteOpen] = useState<boolean>(false);
  const [showGuide, setShowGuide] = useState<boolean>(true);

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

  // Global keyboard shortcuts: Cmd/Ctrl+K, 1/2/3 workspace switch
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
      if (e.key === "2") setTab("arena");
      if (e.key === "3") setTab("debugger");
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
        label: "Workspace 1 · Algebraic Code & Symmetry Studio",
        group: "Workspace",
        hint: "1",
        action: () => setTab("codes"),
      },
      {
        id: "tab-arena",
        label: "Workspace 2 · Quantization & Latency Pareto Arena",
        group: "Workspace",
        hint: "2",
        action: () => setTab("arena"),
      },
      {
        id: "tab-debugger",
        label: "Workspace 3 · Live Precision Debugger & Agent Traces",
        group: "Workspace",
        hint: "3",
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
      label: "Code & Symmetry",
      sub: "Algebra · Tanner · Orbits",
      icon: Hexagon,
    },
    {
      id: "arena",
      num: "02",
      label: "Quant & Latency",
      sub: "LER · Pareto · QPU Clocks",
      icon: BarChart3,
    },
    {
      id: "debugger",
      num: "03",
      label: "Precision Debugger",
      sub: "Live ONNX · Agent Traces",
      icon: Activity,
    },
  ];

  const activeNav = navItems.find((n) => n.id === tab) ?? navItems[0];

  return (
    <div className="flex min-h-screen bg-[var(--dl-canvas)] text-[var(--dl-text)]">
      {/* Calm Precision Left Rail (220px) */}
      <aside className="flex w-[224px] shrink-0 flex-col justify-between border-r border-[var(--dl-border)] bg-[var(--dl-surface)] p-3.5">
        <div className="flex flex-col gap-5">
          {/* Brand */}
          <div className="flex items-center gap-2.5 px-1">
            <div className="flex h-7 w-7 items-center justify-center rounded-md bg-[var(--dl-primary)]/15 text-[var(--dl-primary)] ring-1 ring-[var(--dl-primary)]/40">
              <Cpu className="h-4 w-4" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-[var(--dl-text)]">
                DecoderLab
              </div>
              <div className="font-mono-num text-[10px] text-[var(--dl-muted)]">
                v{health?.version ?? "0.1.0"} · Apache-2.0
              </div>
            </div>
          </div>

          {/* Strictly 3 Workspaces */}
          <nav className="flex flex-col gap-1">
            <div className="mb-1 px-2 text-[10px] font-semibold uppercase tracking-widest text-[var(--dl-muted)]">
              Workspaces
            </div>
            {navItems.map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`flex items-start gap-2.5 rounded-md px-2.5 py-2 text-left transition-colors ${
                    active
                      ? "bg-[var(--dl-primary)]/15 text-[var(--dl-text)] ring-1 ring-[var(--dl-primary)]/40"
                      : "text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)] hover:text-[var(--dl-text)]"
                  }`}
                >
                  <Icon
                    className={`mt-0.5 h-4 w-4 shrink-0 ${
                      active ? "text-[var(--dl-primary)]" : "text-[var(--dl-muted)]"
                    }`}
                  />
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-xs font-semibold">
                      <span className="font-mono-num text-[10px] text-[var(--dl-primary)]">
                        {item.num}
                      </span>
                      <span className="truncate">{item.label}</span>
                    </div>
                    <div className="truncate text-[10px] text-[var(--dl-muted)]">{item.sub}</div>
                  </div>
                </button>
              );
            })}
          </nav>

          {/* Active Dataset Provenance Card */}
          <div className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3 text-[11px]">
            <div className="mb-1.5 flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Active Bundle
              </span>
              <span className="inline-flex items-center gap-1 text-[10px] font-semibold text-[var(--dl-success)]">
                <span className="h-1.5 w-1.5 rounded-full bg-[var(--dl-success)]" />
                CPU Live
              </span>
            </div>
            <div className="font-mono-num font-semibold text-[var(--dl-text)]">
              {health?.suites[0] ?? "v1_flagship_seed"}
            </div>
            <div className="font-mono-num mt-1.5 grid grid-cols-2 gap-1 text-[10px] text-[var(--dl-muted)]">
              <span>{health?.counts.runs ?? 0} runs</span>
              <span>{health?.counts.models ?? 0} ONNX</span>
              <span>{health?.counts.latency_profiles ?? 0} profiles</span>
              <span>{health?.counts.agent_traces ?? 0} traces</span>
            </div>
          </div>
        </div>

        {/* Footer Links */}
        <div className="flex flex-col gap-1.5 border-t border-[var(--dl-border)] pt-3 text-[11px] text-[var(--dl-muted)]">
          <a
            href="/docs"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 rounded px-2 py-1 hover:bg-[var(--dl-surface-2)] hover:text-[var(--dl-text)]"
          >
            <BookOpen className="h-3.5 w-3.5" />
            OpenAPI /docs
          </a>
          <div className="px-2 text-[10px]">
            PyTorch-free runtime · ONNX INT8
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Precision Breadcrumb Bar */}
        <header className="flex h-12 shrink-0 items-center justify-between border-b border-[var(--dl-border)] bg-[var(--dl-surface)] px-5">
          <div className="flex items-center gap-2 text-xs">
            <span className="text-[var(--dl-muted)]">DecoderLab</span>
            <span className="text-[var(--dl-border)]">/</span>
            <span className="font-semibold text-[var(--dl-text)]">{activeNav.label}</span>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={() => setShowGuide((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-md border px-2.5 py-1 text-xs transition-colors ${
                showGuide
                  ? "border-[var(--dl-success)]/60 bg-[var(--dl-success)]/10 text-[var(--dl-success)]"
                  : "border-[var(--dl-border)] bg-[var(--dl-canvas)] text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
              }`}
              title="Toggle step-by-step workspace guide"
            >
              <HelpCircle className="h-3.5 w-3.5" />
              <span>How to Use</span>
            </button>

            <button
              onClick={() => setPaletteOpen(true)}
              className="inline-flex items-center gap-2 rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1 text-xs text-[var(--dl-muted)] hover:border-[var(--dl-primary)] hover:text-[var(--dl-text)]"
            >
              <Command className="h-3.5 w-3.5" />
              <span>Quick Jump</span>
              <kbd className="font-mono-num rounded bg-[var(--dl-surface)] px-1 text-[10px]">
                ⌘K
              </kbd>
            </button>

            <button
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
              className="rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-1.5 text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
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
                    Quick Guide · {activeNav.label}
                  </span>
                  <span className="text-[11px] text-[var(--dl-muted)]">
                    {tab === "codes" &&
                      "Construct algebraic codes, inspect symmetries, and verify Gate G0 CSS algebra."}
                    {tab === "arena" &&
                      "Run custom live sweeps or compare classical & quantized neural decoders against QPU cycle clocks."}
                    {tab === "debugger" &&
                      "Inject physical errors or erasures live on CPU and audit automated MCP deployment diagnoses."}
                  </span>
                </div>
                <div className="grid grid-cols-1 gap-2 pt-0.5 text-[11px] text-[var(--dl-text)] md:grid-cols-3">
                  {tab === "codes" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">1. Explore Orbits:</strong>{" "}
                        Click any <code>O0–O5</code> pill to highlight Tanner edges sharing tied weights in <code>EquivariantMPNN</code>.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">2. Cross-Link Matrix:</strong>{" "}
                        Click any colored cell in <code>H_Z / H_X</code> to isolate that exact stabilizer check and data qubit.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">3. Build Your Own:</strong>{" "}
                        Click <strong>Custom Algebra</strong> to edit BB polynomials or HGP seed matrices and test Gate G0 live.
                      </div>
                    </>
                  )}
                  {tab === "arena" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">1. Run Live Sweep:</strong>{" "}
                        Click <strong>+ New Experiment</strong> to sweep your own noise model (try <code>Z-biased</code> or <code>Erasure</code>) live.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">2. Inspect Any Point:</strong>{" "}
                        Click any dot on the LER plot to view Wilson 95% CIs, SHA-256 hashes, and jump straight to failed shots.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">3. Check QPU Backlog:</strong>{" "}
                        Switch <strong>QPU Clock</strong> (1 µs / 100 µs / 1 ms) and export paper-ready white-theme SVG + Python scripts.
                      </div>
                    </>
                  )}
                  {tab === "debugger" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">1. Inject Errors Live:</strong>{" "}
                        Click any data qubit (or <strong>Sample</strong>) to run FP32 ONNX, INT8-QAT ONNX &amp; BP+OSD live on CPU.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">2. Spot INT8 Drift:</strong>{" "}
                        Toggle <code>|Δp| FP32 vs INT8</code> or click a decoder card to inspect its correction ring <code>C</code> on the graph.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">3. Run MCP Agent:</strong>{" "}
                        Click <strong>Run Diagnosis</strong> on the right (no key needed, or BYOK) or click <code>shot_id ↗</code> to load failed shots.
                      </div>
                    </>
                  )}
                </div>
              </div>
              <button
                onClick={() => setShowGuide(false)}
                className="rounded p-1 text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)] hover:text-[var(--dl-text)]"
                title="Hide guide (re-open via 'How to Use' anytime)"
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
              onCodesChanged={() => void refreshCatalog()}
            />
          )}
          {tab === "arena" && (
            <QuantLatencyArena
              theme={theme}
              presets={presets}
              onInspectShotInDebugger={(r) => void handleInspectRunInDebugger(r)}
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
