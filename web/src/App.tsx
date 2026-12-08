import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  Archive,
  BookOpen,
  Command,
  Cpu,
  HelpCircle,
  Hexagon,
  Moon,
  Radio,
  Sun,
  Trophy,
  X,
} from "lucide-react";
import {
  api,
  type CodeConfig,
  type CodePreset,
  type HealthResponse,
  type QpuDeadlineKey,
  type QuantFlipRecord,
  type RunRecord,
  type WorkspaceTab,
} from "./api/client";
import { CommandPalette, type CommandItem } from "./components/CommandPalette";
import { BenchmarkArena } from "./workspaces/BenchmarkArena";
import { CodeSymmetryStudio } from "./workspaces/CodeSymmetryStudio";
import { DecodersStudio } from "./workspaces/DecodersStudio";
import { NoiseDataLab } from "./workspaces/NoiseDataLab";
import { type DeepLinkShot } from "./workspaces/PrecisionDebuggerAgent";
import { PublicationStudio } from "./workspaces/PublicationStudio";
import { TrackDebugStudio } from "./workspaces/TrackDebugStudio";

const TAB_ORDER: WorkspaceTab[] = ["codes", "noise", "decoders", "benchmark", "track", "publish"];

function readInitialTab(): WorkspaceTab {
  const params = new URLSearchParams(window.location.search);
  const tab = params.get("tab");
  if (
    tab === "codes" ||
    tab === "noise" ||
    tab === "decoders" ||
    tab === "benchmark" ||
    tab === "track" ||
    tab === "publish"
  ) {
    return tab;
  }
  if (tab === "arena" || tab === "experiments") return "benchmark";
  if (tab === "hardware") return "decoders";
  if (tab === "debugger") return "track";
  return "codes";
}

function readInitialCode(): string {
  const params = new URLSearchParams(window.location.search);
  return params.get("code") || "bb18";
}

function readInitialSuite(): string {
  const params = new URLSearchParams(window.location.search);
  return params.get("suite") || "all";
}

const QPU_OPTIONS: Array<{ key: QpuDeadlineKey; label: string; budget: string }> = [
  { key: "superconducting", label: "Superconducting", budget: "1 µs" },
  { key: "trapped_ion", label: "Trapped Ion", budget: "100 µs" },
  { key: "neutral_atom", label: "Neutral Atom", budget: "1 ms" },
];

export function App() {
  const [tab, setTab] = useState<WorkspaceTab>(readInitialTab);
  const [theme, setTheme] = useState<"dark" | "light">("dark");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [presets, setPresets] = useState<CodePreset[]>([]);
  const [studyCodeId, setStudyCodeId] = useState<string>(readInitialCode);
  const [studySuite, setStudySuite] = useState<string>(readInitialSuite);
  const [studyQpu, setStudyQpu] = useState<QpuDeadlineKey>("trapped_ion");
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

  // Sync active stage + study context to URL query params for shareable links
  useEffect(() => {
    const url = new URL(window.location.href);
    url.searchParams.set("tab", tab);
    url.searchParams.set("code", studyCodeId);
    if (studySuite !== "all") {
      url.searchParams.set("suite", studySuite);
    } else {
      url.searchParams.delete("suite");
    }
    window.history.replaceState({}, "", url.toString());
  }, [tab, studyCodeId, studySuite]);

  // Global keyboard shortcuts: Cmd/Ctrl+K, 1..6 stage switcher
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setPaletteOpen((v) => !v);
        return;
      }
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const idx = Number(e.key) - 1;
      if (idx >= 0 && idx < TAB_ORDER.length) {
        setTab(TAB_ORDER[idx]);
      }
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
    setTab("track");
  };

  const handleInspectRunInDebugger = async (run: RunRecord) => {
    const res = await api.getRunShots(run.run_id);
    const failed = res.shots.find((s) => s.logical_error) ?? res.shots[0];
    setDebuggerTarget({ run, codeConfig: run.code_config, shot: failed });
    setTab("track");
  };

  const handleInspectFlipInDebugger = (flip: QuantFlipRecord) => {
    const sample = flip.sample_flip_shots[0];
    setDebuggerTarget({
      codeConfig: flip.code_config,
      errorVector: sample?.error,
    });
    setTab("track");
  };

  const handleSuiteCreated = (suiteId: string) => {
    setStudySuite(suiteId);
    void refreshCatalog();
  };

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
      label: "Codes",
      sub: "Build · Explore · Orbits",
      icon: Hexagon,
    },
    {
      id: "noise",
      num: "02",
      label: "Noise & Data",
      sub: "Simulate · Distributions",
      icon: Radio,
    },
    {
      id: "decoders",
      num: "03",
      label: "Decoders",
      sub: "Baselines · ONNX · INT8",
      icon: Cpu,
    },
    {
      id: "benchmark",
      num: "04",
      label: "Benchmark",
      sub: "Suites · LER · Pareto",
      icon: Trophy,
    },
    {
      id: "track",
      num: "05",
      label: "Track & Debug",
      sub: "Run Ledger · CPU · Agent",
      icon: Activity,
    },
    {
      id: "publish",
      num: "06",
      label: "Publish",
      sub: "Scorecard · SVG · LaTeX · ZIP",
      icon: Archive,
    },
  ];

  const commandItems: CommandItem[] = useMemo(() => {
    const base: CommandItem[] = [
      ...navItems.map((n, idx) => ({
        id: `tab-${n.id}`,
        label: `${n.num} · ${n.label} (${n.sub})`,
        group: "Pipeline",
        hint: String(idx + 1),
        action: () => setTab(n.id),
      })),
      ...QPU_OPTIONS.map((q) => ({
        id: `qpu-${q.key}`,
        label: `Target QPU: ${q.label} (${q.budget})`,
        group: "Hardware",
        action: () => setStudyQpu(q.key),
      })),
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
        label: `Study Code: ${p.label}`,
        group: "Code",
        action: () => {
          setStudyCodeId(p.id);
        },
      });
    }
    return base;
  }, [presets, theme]);

  const activeNav = navItems.find((n) => n.id === tab) ?? navItems[0];
  const activeStepIdx = TAB_ORDER.indexOf(tab);
  const availableSuites = useMemo(() => {
    const set = new Set<string>(health?.suites ?? []);
    if (studySuite !== "all") set.add(studySuite);
    return Array.from(set);
  }, [health?.suites, studySuite]);

  return (
    <div className="dl-workspace-bg flex min-h-screen text-[var(--dl-text)]">
      {/* Calm Precision Left Rail (236px) */}
      <aside className="flex w-[236px] shrink-0 flex-col justify-between border-r border-[var(--dl-border)] bg-[var(--dl-surface)]/95 p-3.5 backdrop-blur-md">
        <div className="flex flex-col gap-4">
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
                QEC &amp; AI · v{health?.version ?? "0.2.0"}
              </div>
            </div>
          </div>

          {/* 6-Stage Research Pipeline */}
          <nav className="flex flex-col gap-1">
            <div className="mb-0.5 flex items-center justify-between px-2 text-[10px] font-semibold uppercase tracking-widest text-[var(--dl-muted)]">
              <span>Research Pipeline</span>
              <span className="font-mono-num text-[9px] text-[var(--dl-primary)]">
                {activeStepIdx + 1}/6
              </span>
            </div>
            {navItems.map((item, idx) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  onClick={() => setTab(item.id)}
                  className={`group relative flex items-start gap-2.5 rounded-lg px-2.5 py-2 text-left transition-all ${
                    active
                      ? "border border-[var(--dl-primary)]/40 bg-gradient-to-r from-[var(--dl-primary)]/18 via-[var(--dl-primary)]/8 to-transparent text-[var(--dl-text)] shadow-[inset_0_1px_0_rgba(255,255,255,0.06)]"
                      : "border border-transparent text-[var(--dl-muted)] hover:border-[var(--dl-border)] hover:bg-[var(--dl-surface-2)]/70 hover:text-[var(--dl-text)]"
                  }`}
                >
                  {active && (
                    <span className="absolute inset-y-1.5 left-0 w-[3px] rounded-r-full bg-gradient-to-b from-[var(--dl-primary)] to-[var(--dl-success)] shadow-[0_0_10px_rgba(44,229,181,0.8)]" />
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
              {studySuite === "all" ? (health?.suites[0] ?? "v1_flagship_seed") : studySuite}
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
        {/* Top Precision Glass Header + Global Study Context Bar */}
        <header className="sticky top-0 z-30 flex flex-col border-b border-[var(--dl-border)] bg-[var(--dl-surface)]/90 backdrop-blur-md">
          {/* Primary Breadcrumb + Utility Row */}
          <div className="flex h-[48px] items-center justify-between px-5">
            <div className="flex items-center gap-2 text-xs">
              <span className="font-medium text-[var(--dl-muted)]">
                Decoder<span className="text-[var(--dl-success)]">Lab</span>
              </span>
              <span className="text-[var(--dl-border-strong)]">/</span>
              <span className="font-mono-num rounded bg-[var(--dl-primary)]/12 px-1.5 py-0.5 text-[10px] font-semibold text-[var(--dl-primary)]">
                {activeNav.num}
              </span>
              <span className="font-semibold text-[var(--dl-text)]">{activeNav.label}</span>
              <span className="hidden text-[11px] text-[var(--dl-muted)] md:inline">
                — {activeNav.sub}
              </span>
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
                {theme === "dark" ? (
                  <Sun className="h-3.5 w-3.5" />
                ) : (
                  <Moon className="h-3.5 w-3.5" />
                )}
              </button>
            </div>
          </div>

          {/* Persistent Global Study Bar synced across all 6 stages */}
          <div className="relative flex flex-wrap items-center justify-between gap-2 border-t border-[var(--dl-border)]/70 bg-[var(--dl-canvas)]/70 px-5 py-2 text-xs">
            <div className="pointer-events-none absolute inset-x-0 bottom-0 h-[1px] bg-gradient-to-r from-transparent via-[var(--dl-primary)]/35 to-transparent" />
            <div className="flex flex-wrap items-center gap-3">
              {/* Active Code Selector */}
              <label className="flex items-center gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                  Active Code
                </span>
                <select
                  value={studyCodeId}
                  onChange={(e) => setStudyCodeId(e.target.value)}
                  className="font-mono-num rounded-md border border-[var(--dl-border)] bg-[var(--dl-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--dl-text)]"
                >
                  {presets.length === 0 ? (
                    <option value={studyCodeId}>{studyCodeId}</option>
                  ) : (
                    presets.map((p) => (
                      <option key={p.id} value={p.id}>
                        {p.label}
                      </option>
                    ))
                  )}
                </select>
              </label>

              {/* Active Suite Selector */}
              <label className="flex items-center gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                  Suite
                </span>
                <select
                  value={studySuite}
                  onChange={(e) => setStudySuite(e.target.value)}
                  className="font-mono-num rounded-md border border-[var(--dl-border)] bg-[var(--dl-surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--dl-text)]"
                >
                  <option value="all">All Suites</option>
                  {availableSuites.map((s) => (
                    <option key={s} value={s}>
                      {s}
                    </option>
                  ))}
                </select>
              </label>

              {/* Target QPU Selector */}
              <div className="flex items-center gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                  Target QPU
                </span>
                <div className="inline-flex rounded-md border border-[var(--dl-border)] bg-[var(--dl-surface)] p-0.5 text-[11px]">
                  {QPU_OPTIONS.map((q) => (
                    <button
                      key={q.key}
                      onClick={() => setStudyQpu(q.key)}
                      className={`rounded px-2 py-0.5 transition-colors ${
                        studyQpu === q.key
                          ? "bg-[var(--dl-primary)]/20 font-semibold text-[var(--dl-primary)]"
                          : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                      }`}
                    >
                      <span>{q.label}</span>{" "}
                      <span className="font-mono-num text-[10px] opacity-80">({q.budget})</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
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
                        <strong className="text-[var(--dl-primary)]">
                          1. Explore Visually:
                        </strong>{" "}
                        Toggle <strong>2D Grid</strong> vs <strong>Bipartite</strong>, hover any
                        qubit/check to isolate its neighborhood, or overlay logical operators{" "}
                        <code>L0–L7</code>.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">
                          2. Build &amp; Save Custom:
                        </strong>{" "}
                        Click <strong>+ Build Custom Code</strong> to construct BB, HGP, or Raw CSS{" "}
                        <code>(H_X, H_Z)</code> codes (verified with Gate G0).
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">
                          3. Proceed to Noise:
                        </strong>{" "}
                        Your selected code stays synced in the Global Study Bar—click{" "}
                        <strong>Next: Noise &amp; Data →</strong> to sample Stim error shots.
                      </div>
                    </>
                  )}
                  {tab === "noise" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">
                          1. Configure Channel:
                        </strong>{" "}
                        Choose Code-Capacity, Phenomenological, or Circuit-Level simulation across
                        Depolarizing, Z-Biased (η), Erasure, or Crosstalk noise.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">
                          2. Inspect Distributions:
                        </strong>{" "}
                        Check Gate G1 (non-trivial syndromes), error/syndrome weight histograms, and
                        per-detector trigger rates before benchmarking.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">
                          3. Audit Sampled Shots:
                        </strong>{" "}
                        Download raw JSON shots or advance to <strong>03 Decoders</strong> to choose
                        your classical, neural, or custom decoders.
                      </div>
                    </>
                  )}
                  {tab === "decoders" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">
                          1. Compare Zoo &amp; ONNX:
                        </strong>{" "}
                        Inspect built-in classical baselines (MWPM, BP+OSD, BP+LSD), quantized ONNX
                        models (FP32 / INT8-PTQ / INT8-QAT), and Gate G5 parity checks.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">
                          2. Audit INT8 Flips:
                        </strong>{" "}
                        Review FP32 → INT8 quantization impact and click <strong>Debug →</strong> to
                        jump straight to any flipped shot in 05 Track &amp; Debug.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">
                          3. Bring Your Own Decoder:
                        </strong>{" "}
                        Switch to the <strong>BYO Decoder Plugin</strong> or{" "}
                        <strong>BYO-HPC Slurm</strong> tab to register your own Python decoder or
                        train with degeneracy-aware loss.
                      </div>
                    </>
                  )}
                  {tab === "benchmark" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">
                          1. Run Standard Suite:
                        </strong>{" "}
                        Use one-click <strong>Depolarizing</strong> or{" "}
                        <strong>Cat-Qubit Z-Bias (η=10)</strong> suites—or expand{" "}
                        <strong>Custom Benchmark</strong>—to evaluate decoders live on CPU.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">
                          2. Accuracy vs QPU Latency:
                        </strong>{" "}
                        Compare Block LER curves side-by-side with the{" "}
                        <code>p99 µs</code> Pareto frontier against the Target QPU deadline in the
                        Global Study Bar.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">
                          3. Deep-Link Failures:
                        </strong>{" "}
                        Inspect the standardized Leaderboard (95% CI, Syndrome OK %) and click{" "}
                        <strong>Debug →</strong> on any row to replay a failed shot.
                      </div>
                    </>
                  )}
                  {tab === "track" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">
                          1. Search &amp; Diff Runs:
                        </strong>{" "}
                        Use the W&amp;B-style Run Ledger to filter experiments by code/decoder/noise
                        and check any two runs for an instant side-by-side metric diff.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">
                          2. Live CPU Debugger:
                        </strong>{" "}
                        Switch to <strong>Live Debugger &amp; Agent</strong> to inject errors on the
                        Tanner graph and compare FP32 vs INT8-PTQ vs INT8-QAT vs BP+OSD live.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">
                          3. Citation-Verified Agent:
                        </strong>{" "}
                        Click <strong>Run Diagnosis</strong> (zero key required, or BYOK) to trace
                        logical errors back to exact <code>shot_id</code> records.
                      </div>
                    </>
                  )}
                  {tab === "publish" && (
                    <>
                      <div>
                        <strong className="text-[var(--dl-primary)]">
                          1. Verify Gates G0–G5:
                        </strong>{" "}
                        Review the automated scientific audit scorecard before exporting paper
                        figures and tables.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-success)]">
                          2. Journal-Light SVG &amp; LaTeX:
                        </strong>{" "}
                        Customize the white-background publication plot, download publication SVG,
                        and copy the formatted <code>booktabs</code> LaTeX table.
                      </div>
                      <div>
                        <strong className="text-[var(--dl-warning)]">
                          3. Export SHA-256 ZIP:
                        </strong>{" "}
                        Download the self-contained reproducible archive (CSV, JSONL, LaTeX,{" "}
                        <code>reproduce.py</code>, and SHA-256 manifest) for your paper appendix.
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
              selectedPresetId={studyCodeId}
              onSelectPresetId={setStudyCodeId}
              onOpenInDebugger={handleOpenInDebugger}
              onNextStage={() => setTab("noise")}
              onCodesChanged={() => void refreshCatalog()}
            />
          )}
          {tab === "noise" && (
            <NoiseDataLab
              theme={theme}
              studyCodeId={studyCodeId}
              onNextStage={() => setTab("decoders")}
            />
          )}
          {tab === "decoders" && (
            <DecodersStudio
              studyCodeId={studyCodeId}
              onInspectFlipInDebugger={handleInspectFlipInDebugger}
              onNextStage={() => setTab("benchmark")}
            />
          )}
          {tab === "benchmark" && (
            <BenchmarkArena
              theme={theme}
              presets={presets}
              studyCodeId={studyCodeId}
              studySuite={studySuite}
              studyQpu={studyQpu}
              onSuiteCreated={handleSuiteCreated}
              onInspectShotInDebugger={(r) => void handleInspectRunInDebugger(r)}
              onNextStage={() => setTab("track")}
              onGoToPublish={() => setTab("publish")}
            />
          )}
          {tab === "track" && (
            <TrackDebugStudio
              presets={presets}
              studyCodeId={studyCodeId}
              initialTarget={debuggerTarget}
              onInspectRunInDebugger={(r) => void handleInspectRunInDebugger(r)}
              onNextStage={() => setTab("publish")}
            />
          )}
          {tab === "publish" && (
            <PublicationStudio studyCodeId={studyCodeId} studySuite={studySuite} />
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
