import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  BookmarkPlus,
  CheckCircle2,
  Cpu,
  FlaskConical,
  Grid3X3,
  Layers,
  Plus,
  Trash2,
} from "lucide-react";
import { api, type CodeConfig, type CodeInspectResponse, type CodePreset } from "../api/client";

const ORBIT_COLORS = [
  "#81A2FF",
  "#5BDDC5",
  "#F5BB73",
  "#FF8B9D",
  "#C084FC",
  "#38BDF8",
  "#34D399",
  "#FB923C",
];

interface CodeSymmetryStudioProps {
  presets: CodePreset[];
  selectedPresetId: string;
  onSelectPresetId: (id: string) => void;
  onOpenInDebugger: (config: CodeConfig) => void;
  onNextStage?: () => void;
  onCodesChanged?: () => void;
}

const STEANE_MATRIX = "1,0,1,0,1,0,1\n0,1,1,0,0,1,1\n0,0,0,1,1,1,1";

export function CodeSymmetryStudio({
  presets,
  selectedPresetId,
  onSelectPresetId,
  onOpenInDebugger,
  onNextStage,
  onCodesChanged,
}: CodeSymmetryStudioProps) {
  const [data, setData] = useState<CodeInspectResponse | null>(null);
  const [activeConfig, setActiveConfig] = useState<CodeConfig>({ family: "bb", preset: "bb18" });
  const [sector, setSector] = useState<"Z" | "X">("Z");
  const [layoutMode, setLayoutMode] = useState<"spatial" | "bipartite">("spatial");
  const [selectedOrbit, setSelectedOrbit] = useState<number | null>(null);
  const [selectedLogical, setSelectedLogical] = useState<number | null>(null);
  const [selectedData, setSelectedData] = useState<number | null>(null);
  const [selectedCheck, setSelectedCheck] = useState<number | null>(null);
  const [hoveredData, setHoveredData] = useState<number | null>(null);
  const [hoveredCheck, setHoveredCheck] = useState<number | null>(null);
  const [showCustom, setShowCustom] = useState(false);
  const [customKind, setCustomKind] = useState<"bb" | "hgp" | "css">("bb");
  const [bbL, setBbL] = useState("3");
  const [bbM, setBbM] = useState("3");
  const [bbA, setBbA] = useState("1,0; 0,0; 0,1");
  const [bbB, setBbB] = useState("0,2; 0,0; 2,0");
  const [hgpSeed, setHgpSeed] = useState("1,1,0\n0,1,1");
  const [cssHx, setCssHx] = useState(STEANE_MATRIX);
  const [cssHz, setCssHz] = useState(STEANE_MATRIX);
  const [saveCodeId, setSaveCodeId] = useState("my_custom_code");
  const [savingCode, setSavingCode] = useState(false);
  const [saveBanner, setSaveBanner] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const loadInspect = async (cfg: CodeConfig) => {
    setLoading(true);
    setError(null);
    setSelectedOrbit(null);
    setSelectedLogical(null);
    setSelectedData(null);
    setSelectedCheck(null);
    try {
      const res = await api.inspectCode(cfg);
      setData(res);
      setActiveConfig(cfg);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to construct code");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    const match = presets.find((p) => p.id === selectedPresetId);
    if (match) {
      void loadInspect(match.config);
    }
  }, [selectedPresetId, presets]);

  const buildCustomConfigFromForm = (): CodeConfig => {
    const parseMatrix = (raw: string) =>
      raw
        .trim()
        .split("\n")
        .filter((line) => line.trim().length > 0)
        .map((row) =>
          row
            .split(/[,\s]+/)
            .filter(Boolean)
            .map((v) => parseInt(v.trim(), 10))
        );

    if (customKind === "bb") {
      const parseTerms = (s: string) =>
        s
          .split(";")
          .map((t) => t.trim())
          .filter(Boolean)
          .map((t) => t.split(",").map((x) => parseInt(x.trim(), 10)));
      return {
        family: "bb",
        params: {
          l: parseInt(bbL, 10),
          m: parseInt(bbM, 10),
          a_terms: parseTerms(bbA),
          b_terms: parseTerms(bbB),
        },
      };
    }
    if (customKind === "hgp") {
      const mat = parseMatrix(hgpSeed);
      return {
        family: "hgp",
        params: { h1: mat, h2: mat },
      };
    }
    return {
      family: "css",
      params: { hx: parseMatrix(cssHx), hz: parseMatrix(cssHz) },
    };
  };

  const handleBuildCustom = () => {
    try {
      setSaveBanner(null);
      void loadInspect(buildCustomConfigFromForm());
    } catch (e) {
      setError(e instanceof Error ? e.message : "Invalid custom algebraic parameters");
    }
  };

  const handleSaveCustomCode = async () => {
    setSavingCode(true);
    setError(null);
    setSaveBanner(null);
    try {
      const cfg = buildCustomConfigFromForm();
      const res = await api.saveCustomCode({
        code_id: saveCodeId.trim() || "my_custom_code",
        code_config: cfg,
      });
      await loadInspect(res.code.code_config);
      onCodesChanged?.();
      onSelectPresetId(res.code.code_id);
      setSaveBanner(
        `Saved "${res.code.code_id}" (${res.code.label}) to catalog.db — now selectable in Quant & Latency (+ New Experiment) and Precision Debugger.`
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to save custom code");
    } finally {
      setSavingCode(false);
    }
  };

  const handleDeleteCustomCode = async (codeId: string) => {
    try {
      await api.deleteCustomCode(codeId);
      onCodesChanged?.();
      if (selectedPresetId === codeId) {
        onSelectPresetId("bb18");
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to delete custom code");
    }
  };

  const sectorEdges = useMemo(() => {
    if (!data) return [];
    return data.edges.filter((e) => e.check_type === sector);
  }, [data, sector]);

  const parityMatrix = useMemo(() => {
    if (!data) return [];
    return sector === "Z" ? data.hz : data.hx;
  }, [data, sector]);

  const numOrbits = data ? (sector === "Z" ? data.summary.num_z_orbits : data.summary.num_x_orbits) : 0;

  // Map edge lookup for matrix cell orbit coloring
  const edgeOrbitLookup = useMemo(() => {
    const map = new Map<string, number>();
    for (const e of sectorEdges) {
      map.set(`${e.check_idx}:${e.data_idx}`, e.orbit_id);
    }
    return map;
  }, [sectorEdges]);

  const activeData = hoveredData ?? selectedData;
  const activeCheck = hoveredCheck ?? selectedCheck;

  const logicalSupportSet = useMemo(() => {
    const s = new Set<number>();
    if (!data || selectedLogical === null) return s;
    const mat = sector === "Z" ? data.lz : data.lx;
    const row = mat[selectedLogical];
    if (!row) return s;
    row.forEach((v, idx) => {
      if (v === 1) s.add(idx);
    });
    return s;
  }, [data, sector, selectedLogical]);

  const highlightedDataSet = useMemo(() => {
    const s = new Set<number>();
    if (activeData !== null) s.add(activeData);
    if (activeCheck !== null) {
      for (const e of sectorEdges) {
        if (e.check_idx === activeCheck) s.add(e.data_idx);
      }
    }
    return s;
  }, [activeData, activeCheck, sectorEdges]);

  const highlightedCheckSet = useMemo(() => {
    const s = new Set<number>();
    if (activeCheck !== null) s.add(activeCheck);
    if (activeData !== null) {
      for (const e of sectorEdges) {
        if (e.data_idx === activeData) s.add(e.check_idx);
      }
    }
    return s;
  }, [activeData, activeCheck, sectorEdges]);

  // Compute SVG positions for either 2D Spatial Lattice/Torus or Bipartite Tanner layout
  const svgGeometry = useMemo(() => {
    if (!data) return null;
    const width = 560;
    const height = 340;
    const n = data.summary.n;
    const m = parityMatrix.length;

    const canSpatial =
      data.summary.family !== "css" &&
      data.data_coords.length === n &&
      (sector === "Z" ? data.check_z_coords.length : data.check_x_coords.length) === m;

    if (layoutMode === "spatial" && canSpatial) {
      const checkCoords = sector === "Z" ? data.check_z_coords : data.check_x_coords;
      const allPts = [...data.data_coords, ...checkCoords];
      const xs = allPts.map((p) => p[0]);
      const ys = allPts.map((p) => p[1]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const pad = 34;
      const sx = (x: number) => pad + ((x - minX) / Math.max(1e-6, maxX - minX)) * (width - 2 * pad);
      const sy = (y: number) => pad + ((y - minY) / Math.max(1e-6, maxY - minY)) * (height - 2 * pad);
      return {
        width,
        height,
        dataPts: data.data_coords.map(([x, y]) => [sx(x), sy(y)] as [number, number]),
        checkPts: checkCoords.map(([x, y]) => [sx(x), sy(y)] as [number, number]),
        isBipartite: false,
      };
    }

    // Structured bipartite Tanner graph (Data nodes on top, Check nodes on bottom)
    const padX = 28;
    const usableW = width - 2 * padX;
    const dataPts: [number, number][] = Array.from({ length: n }, (_, i) => [
      padX + (n === 1 ? usableW / 2 : (i / (n - 1)) * usableW),
      n > 30 ? (i % 2 === 0 ? 52 : 84) : 68,
    ]);
    const checkPts: [number, number][] = Array.from({ length: m }, (_, i) => [
      padX + (m === 1 ? usableW / 2 : (i / (m - 1)) * usableW),
      m > 30 ? (i % 2 === 0 ? 256 : 288) : 270,
    ]);
    return { width, height, dataPts, checkPts, isBipartite: true };
  }, [data, parityMatrix.length, sector, layoutMode]);

  return (
    <div className="flex flex-col gap-4">
      {/* Top Precision Control Strip */}
      <div className="dl-card flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 text-[11px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
            Code
          </span>
          {presets.map((p) => {
            const active = p.id === selectedPresetId && !showCustom;
            return (
              <div key={p.id} className="inline-flex items-center">
                <button
                  onClick={() => {
                    setShowCustom(false);
                    onSelectPresetId(p.id);
                  }}
                  className={`font-mono-num rounded-md px-2.5 py-1 text-xs font-medium ${
                    active
                      ? "dl-btn-primary font-semibold"
                      : p.is_custom
                        ? "border border-[var(--dl-success)]/50 bg-[var(--dl-success)]/10 text-[var(--dl-success)] hover:border-[var(--dl-success)]"
                        : "border border-[var(--dl-border)] bg-[var(--dl-canvas)] text-[var(--dl-text)] hover:border-[var(--dl-border-strong)] hover:bg-[var(--dl-surface-2)]"
                  }`}
                >
                  {p.id}
                </button>
                {p.is_custom && (
                  <button
                    onClick={() => void handleDeleteCustomCode(p.id)}
                    title={`Remove custom code ${p.id}`}
                    className="ml-0.5 rounded p-1 text-[var(--dl-muted)] hover:text-[var(--dl-error)]"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                )}
              </div>
            );
          })}
          <button
            onClick={() => setShowCustom((v) => !v)}
            className={`ml-1 inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold ${
              showCustom
                ? "border border-[var(--dl-success)] bg-[var(--dl-success)]/15 text-[var(--dl-success)]"
                : "dl-btn-accent"
            }`}
          >
            <Plus className="h-3.5 w-3.5" />
            {showCustom ? "Close Builder" : "Build Custom Code"}
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5 text-xs">
            {(["Z", "X"] as const).map((s) => (
              <button
                key={s}
                onClick={() => {
                  setSector(s);
                  setSelectedOrbit(null);
                  setSelectedCheck(null);
                }}
                className={`rounded px-2.5 py-0.5 font-medium ${
                  sector === s
                    ? "bg-[var(--dl-surface-2)] text-[var(--dl-text)] shadow-sm"
                    : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                }`}
              >
                {s}-Checks (H<sub>{s}</sub>)
              </button>
            ))}
          </div>

          <button
            onClick={() => onOpenInDebugger(activeConfig)}
            className="dl-btn-secondary inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold text-[var(--dl-text)]"
          >
            <FlaskConical className="h-3.5 w-3.5 text-[var(--dl-primary)]" />
            Quick Debug
          </button>

          {onNextStage && (
            <button
              onClick={onNextStage}
              className="dl-btn-primary inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-semibold"
            >
              Next: Noise &amp; Data
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Collapsible Custom Algebra Builder */}
      {showCustom && (
        <div className="rounded-lg border border-[var(--dl-success)]/40 bg-[var(--dl-surface)] p-4">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-[var(--dl-text)]">
                Live Algebraic Code Constructor
              </span>
              <div className="inline-flex rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5 text-[11px]">
                <button
                  onClick={() => setCustomKind("bb")}
                  className={`rounded px-2 py-0.5 ${
                    customKind === "bb" ? "bg-[var(--dl-primary)] text-[#0C1422] font-semibold" : "text-[var(--dl-muted)]"
                  }`}
                >
                  Bivariate Bicycle (ℤₗ × ℤₘ)
                </button>
                <button
                  onClick={() => setCustomKind("hgp")}
                  className={`rounded px-2 py-0.5 ${
                    customKind === "hgp" ? "bg-[var(--dl-primary)] text-[#0C1422] font-semibold" : "text-[var(--dl-muted)]"
                  }`}
                >
                  Hypergraph Product (H₁ ⊗ H₂)
                </button>
                <button
                  onClick={() => setCustomKind("css")}
                  className={`rounded px-2 py-0.5 ${
                    customKind === "css" ? "bg-[var(--dl-primary)] text-[#0C1422] font-semibold" : "text-[var(--dl-muted)]"
                  }`}
                >
                  Raw CSS (H_X, H_Z)
                </button>
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                onClick={() => {
                  setCustomKind("css");
                  setCssHx(STEANE_MATRIX);
                  setCssHz(STEANE_MATRIX);
                  setSaveCodeId("steane7");
                  void loadInspect({
                    family: "css",
                    params: {
                      hx: [
                        [1, 0, 1, 0, 1, 0, 1],
                        [0, 1, 1, 0, 0, 1, 1],
                        [0, 0, 0, 1, 1, 1, 1],
                      ],
                      hz: [
                        [1, 0, 1, 0, 1, 0, 1],
                        [0, 1, 1, 0, 0, 1, 1],
                        [0, 0, 0, 1, 1, 1, 1],
                      ],
                    },
                  });
                }}
                className="rounded border border-[var(--dl-border)] px-2 py-1 text-[11px] text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
              >
                Try Steane [[7,1,3]] CSS
              </button>
              <button
                onClick={() => {
                  setCustomKind("hgp");
                  setHgpSeed("1,1,0\n0,1,1");
                  setSaveCodeId("hgp13");
                  void loadInspect({
                    family: "hgp",
                    params: {
                      h1: [
                        [1, 1, 0],
                        [0, 1, 1],
                      ],
                      h2: [
                        [1, 1, 0],
                        [0, 1, 1],
                      ],
                    },
                  });
                }}
                className="rounded border border-[var(--dl-border)] px-2 py-1 text-[11px] text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
              >
                Try [[13,1,3]] HGP
              </button>
              <button
                onClick={() => {
                  setCustomKind("bb");
                  setBbL("2");
                  setBbM("2");
                  setBbA("0,0");
                  setBbB("0,0");
                  void loadInspect({
                    family: "bb",
                    params: { l: 2, m: 2, a_terms: [[0, 0]], b_terms: [[0, 0]] },
                  });
                }}
                className="rounded border border-[var(--dl-error)]/40 px-2 py-1 text-[11px] text-[var(--dl-error)] hover:bg-[var(--dl-error)]/10"
              >
                Test Gate G0 Failure (k=0)
              </button>
              <button
                onClick={handleBuildCustom}
                className="rounded-md bg-[var(--dl-success)] px-3 py-1 text-xs font-semibold text-[#0C1422]"
              >
                Construct &amp; Verify Gate G0
              </button>
            </div>
          </div>

          {customKind === "bb" ? (
            <div className="grid grid-cols-4 gap-3 text-xs">
              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">l (cyclic x)</span>
                <input
                  value={bbL}
                  onChange={(e) => setBbL(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">m (cyclic y)</span>
                <input
                  value={bbM}
                  onChange={(e) => setBbM(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">A(x,y) exponents (ax,ay; ...)</span>
                <input
                  value={bbA}
                  onChange={(e) => setBbA(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">B(x,y) exponents (bx,by; ...)</span>
                <input
                  value={bbB}
                  onChange={(e) => setBbB(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1.5 text-[var(--dl-text)]"
                />
              </label>
            </div>
          ) : customKind === "hgp" ? (
            <label className="flex flex-col gap-1 text-xs">
              <span className="text-[var(--dl-muted)]">
                Classical Binary Seed Parity-Check Matrix H (rows separated by newline, comma-separated 0/1)
              </span>
              <textarea
                rows={3}
                value={hgpSeed}
                onChange={(e) => setHgpSeed(e.target.value)}
                className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2 text-[var(--dl-text)]"
              />
            </label>
          ) : (
            <div className="grid grid-cols-1 gap-3 text-xs md:grid-cols-2">
              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">
                  Raw Binary H_X Matrix (rows by newline, comma or space separated 0/1)
                </span>
                <textarea
                  rows={4}
                  value={cssHx}
                  onChange={(e) => setCssHx(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2 text-[var(--dl-text)]"
                />
              </label>
              <label className="flex flex-col gap-1">
                <span className="text-[var(--dl-muted)]">
                  Raw Binary H_Z Matrix (must satisfy H_X · H_Z^T = 0 mod 2)
                </span>
                <textarea
                  rows={4}
                  value={cssHz}
                  onChange={(e) => setCssHz(e.target.value)}
                  className="font-mono-num rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2 text-[var(--dl-text)]"
                />
              </label>
            </div>
          )}

          {/* Persistent Lab Registration Strip */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[var(--dl-border)] pt-3 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <span className="text-[var(--dl-muted)]">Register in Lab Catalog:</span>
              <input
                value={saveCodeId}
                onChange={(e) => setSaveCodeId(e.target.value)}
                placeholder="e.g. steane7, my_bb24"
                className="font-mono-num w-44 rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] px-2.5 py-1 text-[var(--dl-text)]"
              />
              <button
                onClick={() => void handleSaveCustomCode()}
                disabled={savingCode}
                className="inline-flex items-center gap-1.5 rounded-md border border-[var(--dl-primary)] bg-[var(--dl-primary)]/15 px-3 py-1 font-semibold text-[var(--dl-primary)] hover:bg-[var(--dl-primary)]/25 disabled:opacity-50"
              >
                <BookmarkPlus className="h-3.5 w-3.5" />
                {savingCode ? "Saving..." : "Save Code to Lab"}
              </button>
            </div>
            <span className="text-[11px] text-[var(--dl-muted)]">
              Saved codes immediately appear in Quant &amp; Latency (+ New Experiment), Precision Debugger, and CLI training.
            </span>
          </div>
        </div>
      )}

      {saveBanner && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--dl-success)]/50 bg-[var(--dl-success)]/10 px-4 py-2 text-xs text-[var(--dl-success)]">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{saveBanner}</span>
        </div>
      )}

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-[var(--dl-error)]/50 bg-[var(--dl-error)]/10 px-4 py-2.5 text-xs text-[var(--dl-error)]">
          <AlertTriangle className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {loading && !data && (
        <div className="rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] p-12 text-center text-xs text-[var(--dl-muted)]">
          Constructing algebraic code and verifying CSS commutation...
        </div>
      )}

      {data && svgGeometry && (
        <>
          {/* Compact Scientific Provenance & Gate Bar */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Code Parameters
              </div>
              <div className="font-mono-num mt-0.5 text-base font-bold text-[var(--dl-text)]">
                [[{data.summary.n}, {data.summary.k}, {data.summary.d_nominal ?? "?"}]]
              </div>
              <div className="text-[11px] text-[var(--dl-muted)]">
                {data.summary.name} · {data.summary.family.toUpperCase()}
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Symmetry Orbits ({sector})
              </div>
              <div className="font-mono-num mt-0.5 text-base font-bold text-[var(--dl-primary)]">
                {numOrbits} orbits
              </div>
              <div className="text-[11px] text-[var(--dl-muted)]">
                {data.summary.num_automorphism_generators} automorphism gen(s)
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Gate G0 (CSS Algebra)
              </div>
              <div className="mt-0.5 flex items-center gap-1.5 text-sm font-bold text-[var(--dl-success)]">
                <CheckCircle2 className="h-4 w-4" />
                {data.gate_g0.passed ? "VERIFIED" : "FAILED"}
              </div>
              <div className="truncate text-[11px] text-[var(--dl-muted)]">
                H<sub>X</sub>H<sub>Z</sub>ᵀ = 0 · {data.summary.k} logical pairs
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Equivariant Scaling
              </div>
              <div className="font-mono-num mt-0.5 text-base font-bold text-[var(--dl-success)]">
                {data.param_compression.reduction_factor >= 1.0
                  ? `${data.param_compression.reduction_factor}× fewer params`
                  : "O(K·C²) constant"}
              </div>
              <div className="font-mono-num text-[11px] text-[var(--dl-muted)]">
                {(data.param_compression.equivariant_params / 1000).toFixed(1)}k eq vs{" "}
                {(data.param_compression.standard_params / 1000).toFixed(1)}k std
              </div>
            </div>

            <div className="dl-card dl-card-interactive rounded-xl px-3.5 py-2.5">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                Static ONNX Zoo
              </div>
              <div className="mt-1 flex flex-wrap gap-1">
                {data.onnx_models_available.length > 0 ? (
                  data.onnx_models_available.map((m) => (
                    <span
                      key={m}
                      className="font-mono-num inline-flex items-center gap-1 rounded bg-[var(--dl-primary)]/15 px-1.5 py-0.5 text-[10px] font-semibold text-[var(--dl-primary)]"
                    >
                      <Cpu className="h-2.5 w-2.5" />
                      {m}
                    </span>
                  ))
                ) : (
                  <span className="text-[11px] text-[var(--dl-warning)]">
                    Classical only (no static ONNX)
                  </span>
                )}
              </div>
            </div>
          </div>

          {/* Linked Split Canvas: Tanner Graph + Parity-Check Sparsity Matrix */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
            {/* Left: Interactive SVG Lattice / Tanner Graph */}
            <div className="dl-card rounded-xl p-4 xl:col-span-7">
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Layers className="h-4 w-4 text-[var(--dl-primary)]" />
                  <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                    {svgGeometry.isBipartite
                      ? `Bipartite Tanner Graph (${sector}-Sector)`
                      : `2D Spatial Lattice (${sector}-Sector)`}
                  </h2>
                  {data.summary.family !== "css" && (
                    <div className="ml-1 inline-flex rounded border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5 text-[10px]">
                      {(["spatial", "bipartite"] as const).map((mode) => (
                        <button
                          key={mode}
                          onClick={() => setLayoutMode(mode)}
                          className={`rounded px-2 py-0.5 font-medium ${
                            layoutMode === mode
                              ? "bg-[var(--dl-surface-2)] text-[var(--dl-text)]"
                              : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                          }`}
                        >
                          {mode === "spatial" ? "2D Grid" : "Bipartite"}
                        </button>
                      ))}
                    </div>
                  )}
                </div>

                {/* Orbit Filter Pills */}
                <div className="flex flex-wrap items-center gap-1">
                  <button
                    onClick={() => setSelectedOrbit(null)}
                    className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                      selectedOrbit === null
                        ? "bg-[var(--dl-surface-2)] text-[var(--dl-text)]"
                        : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                    }`}
                  >
                    All Orbits
                  </button>
                  {Array.from({ length: Math.min(numOrbits, 8) }, (_, orb) => {
                    const color = ORBIT_COLORS[orb % ORBIT_COLORS.length];
                    const active = selectedOrbit === orb;
                    return (
                      <button
                        key={orb}
                        onClick={() => setSelectedOrbit(active ? null : orb)}
                        className="font-mono-num inline-flex items-center gap-1 rounded border px-1.5 py-0.5 text-[10px] transition-opacity"
                        style={{
                          borderColor: active ? color : "var(--dl-border)",
                          backgroundColor: active ? `${color}22` : "transparent",
                          color: active ? color : "var(--dl-muted)",
                        }}
                      >
                        <span
                          className="h-1.5 w-1.5 rounded-full"
                          style={{ backgroundColor: color }}
                        />
                        O{orb}
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Logical Operator Support Overlay Strip */}
              <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 rounded-md border border-[var(--dl-border)]/70 bg-[var(--dl-canvas)]/70 px-2.5 py-1.5 text-[10px]">
                <div className="flex flex-wrap items-center gap-1">
                  <span className="mr-1 font-semibold uppercase tracking-wider text-[var(--dl-muted)]">
                    Logical {sector} Overlay:
                  </span>
                  <button
                    onClick={() => setSelectedLogical(null)}
                    className={`rounded px-1.5 py-0.5 font-medium ${
                      selectedLogical === null
                        ? "bg-[var(--dl-surface-2)] text-[var(--dl-text)]"
                        : "text-[var(--dl-muted)]"
                    }`}
                  >
                    Off
                  </button>
                  {Array.from({ length: Math.min(data.summary.k, 8) }, (_, li) => {
                    const active = selectedLogical === li;
                    return (
                      <button
                        key={li}
                        onClick={() => setSelectedLogical(active ? null : li)}
                        className={`font-mono-num rounded border px-1.5 py-0.5 ${
                          active
                            ? "border-[var(--dl-warning)] bg-[var(--dl-warning)]/20 font-semibold text-[var(--dl-warning)]"
                            : "border-[var(--dl-border)] text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                        }`}
                      >
                        L{li}
                      </button>
                    );
                  })}
                </div>
                {selectedLogical !== null && (
                  <span className="font-mono-num text-[var(--dl-warning)]">
                    wt(L{selectedLogical}) = {logicalSupportSet.size} qubits highlighted in amber
                  </span>
                )}
              </div>

              <div className="overflow-hidden rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)]">
                <svg
                  viewBox={`0 0 ${svgGeometry.width} ${svgGeometry.height}`}
                  className="h-[340px] w-full"
                >
                  {svgGeometry.isBipartite && (
                    <>
                      <text x={14} y={24} fill="var(--dl-muted)" fontSize={10} fontWeight={600}>
                        DATA QUBITS (n = {data.summary.n}) — click any node to inspect neighborhood
                      </text>
                      <text x={14} y={326} fill="var(--dl-muted)" fontSize={10} fontWeight={600}>
                        {sector}-STABILIZER CHECKS (m = {parityMatrix.length}) — edge color = shared weight orbit
                      </text>
                    </>
                  )}

                  {/* Edges */}
                  {sectorEdges.map((e, idx) => {
                    const [x1, y1] = svgGeometry.dataPts[e.data_idx];
                    const [x2, y2] = svgGeometry.checkPts[e.check_idx];
                    const orbColor = ORBIT_COLORS[e.orbit_id % ORBIT_COLORS.length];
                    const isFocused =
                      (selectedOrbit !== null && e.orbit_id === selectedOrbit) ||
                      (activeData !== null && e.data_idx === activeData) ||
                      (activeCheck !== null && e.check_idx === activeCheck);
                    const hasFilter =
                      selectedOrbit !== null || activeData !== null || activeCheck !== null;
                    const opacity = hasFilter ? (isFocused ? 0.95 : 0.06) : data.summary.n > 80 ? 0.25 : 0.45;
                    const sw = isFocused ? 2.2 : data.summary.n > 80 ? 0.7 : 1.1;
                    return (
                      <line
                        key={idx}
                        x1={x1}
                        y1={y1}
                        x2={x2}
                        y2={y2}
                        stroke={orbColor}
                        strokeOpacity={opacity}
                        strokeWidth={sw}
                      />
                    );
                  })}

                  {/* Check nodes */}
                  {svgGeometry.checkPts.map(([cx, cy], ci) => {
                    const active = highlightedCheckSet.has(ci);
                    const r = data.summary.n > 80 ? 3.2 : data.summary.n > 40 ? 4.5 : 7;
                    return (
                      <g
                        key={`c-${ci}`}
                        onMouseEnter={() => setHoveredCheck(ci)}
                        onMouseLeave={() => setHoveredCheck(null)}
                        onClick={() => {
                          setSelectedData(null);
                          setSelectedCheck(selectedCheck === ci ? null : ci);
                        }}
                        className="cursor-pointer"
                      >
                        <rect
                          x={cx - r}
                          y={cy - r}
                          width={r * 2}
                          height={r * 2}
                          rx={2}
                          fill={active ? "#F6BE72" : sector === "Z" ? "#254EDB" : "#0F766E"}
                          stroke={active ? "#FFFFFF" : "#0C1422"}
                          strokeWidth={active ? 1.8 : 1}
                        />
                        {data.summary.n <= 25 && (
                          <text
                            x={cx}
                            y={cy + 3}
                            textAnchor="middle"
                            fontSize={8}
                            fill="#FFFFFF"
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {ci}
                          </text>
                        )}
                      </g>
                    );
                  })}

                  {/* Data qubit nodes */}
                  {svgGeometry.dataPts.map(([dx, dy], qi) => {
                    const active = highlightedDataSet.has(qi);
                    const inLogical = logicalSupportSet.has(qi);
                    const r = data.summary.n > 80 ? 3.1 : data.summary.n > 40 ? 4.2 : 7;
                    return (
                      <g
                        key={`q-${qi}`}
                        onMouseEnter={() => setHoveredData(qi)}
                        onMouseLeave={() => setHoveredData(null)}
                        onClick={() => {
                          setSelectedCheck(null);
                          setSelectedData(selectedData === qi ? null : qi);
                        }}
                        className="cursor-pointer"
                      >
                        {inLogical && (
                          <circle
                            cx={dx}
                            cy={dy}
                            r={r + 3.2}
                            fill="none"
                            stroke="#F6BE72"
                            strokeWidth={2}
                          />
                        )}
                        <circle
                          cx={dx}
                          cy={dy}
                          r={r}
                          fill={inLogical ? "#F6BE72" : active ? "#2CE5B5" : "#E8F0FA"}
                          stroke={active || inLogical ? "#FFFFFF" : "#152437"}
                          strokeWidth={active || inLogical ? 1.8 : 1.1}
                        />
                        {data.summary.n <= 25 && (
                          <text
                            x={dx}
                            y={dy + 3}
                            textAnchor="middle"
                            fontSize={8}
                            fill="#0C1422"
                            fontWeight={700}
                            fontFamily="JetBrains Mono, monospace"
                          >
                            {qi}
                          </text>
                        )}
                      </g>
                    );
                  })}
                </svg>
              </div>
              <div className="mt-2 flex items-center justify-between text-[11px] text-[var(--dl-muted)]">
                <span>
                  Click any data qubit, check, or orbit pill to inspect equivariant weight sharing.
                </span>
                {(selectedData !== null || selectedCheck !== null || selectedOrbit !== null) && (
                  <button
                    onClick={() => {
                      setSelectedData(null);
                      setSelectedCheck(null);
                      setSelectedOrbit(null);
                    }}
                    className="text-[var(--dl-primary)] hover:underline"
                  >
                    Clear selection
                  </button>
                )}
              </div>
            </div>

            {/* Right: Linked Parity-Check Sparsity Matrix */}
            <div className="dl-card rounded-xl p-4 xl:col-span-5">
              <div className="mb-3 flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <Grid3X3 className="h-4 w-4 text-[var(--dl-success)]" />
                  <h2 className="text-sm font-semibold text-[var(--dl-text)]">
                    Parity-Check Matrix H<sub>{sector}</sub> ({parityMatrix.length} × {data.summary.n})
                  </h2>
                </div>
                <span className="font-mono-num text-[11px] text-[var(--dl-muted)]">
                  wt = {(sector === "Z" ? data.summary.z_check_weights : data.summary.x_check_weights).join(", ")}
                </span>
              </div>

              <div className="overflow-hidden rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-2">
                <svg
                  viewBox={`0 0 ${Math.max(data.summary.n * 10, 100)} ${Math.max(parityMatrix.length * 10, 80)}`}
                  className="h-[322px] w-full"
                  preserveAspectRatio="xMidYMid meet"
                >
                  {parityMatrix.map((row, ci) =>
                    row.map((val, qi) => {
                      if (val === 0) return null;
                      const orb = edgeOrbitLookup.get(`${ci}:${qi}`) ?? 0;
                      const color = ORBIT_COLORS[orb % ORBIT_COLORS.length];
                      const active =
                        (selectedOrbit !== null && orb === selectedOrbit) ||
                        selectedCheck === ci ||
                        selectedData === qi;
                      const hasFilter =
                        selectedOrbit !== null || selectedCheck !== null || selectedData !== null;
                      return (
                        <rect
                          key={`${ci}-${qi}`}
                          x={qi * 10 + 1}
                          y={ci * 10 + 1}
                          width={8}
                          height={8}
                          rx={1.5}
                          fill={color}
                          fillOpacity={hasFilter ? (active ? 1.0 : 0.16) : 0.85}
                          className="cursor-pointer"
                          onClick={() => {
                            setSelectedCheck(ci);
                            setSelectedData(qi);
                            setSelectedOrbit(orb);
                          }}
                        />
                      );
                    })
                  )}
                </svg>
              </div>
              <div className="mt-2 flex items-center justify-between text-[11px] text-[var(--dl-muted)]">
                <span>Rows = checks · Columns = data qubits · Cell color = Orbit ID</span>
                {selectedCheck !== null && selectedData !== null && (
                  <span className="font-mono-num text-[var(--dl-success)]">
                    H[{selectedCheck}, {selectedData}] · Orbit O
                    {edgeOrbitLookup.get(`${selectedCheck}:${selectedData}`) ?? "?"}
                  </span>
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
