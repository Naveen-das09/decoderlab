import { useEffect, useMemo, useState } from "react";
import {
  ArrowRight,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Layers,
  Puzzle,
  Server,
  Zap,
} from "lucide-react";
import {
  api,
  codeLabel,
  type DecoderCatalogEntry,
  type ModelManifestRecord,
  type QuantFlipRecord,
} from "../api/client";

interface DecodersStudioProps {
  studyCodeId: string;
  onInspectFlipInDebugger: (flip: QuantFlipRecord) => void;
  onNextStage: () => void;
}

export function DecodersStudio({
  studyCodeId,
  onInspectFlipInDebugger,
  onNextStage,
}: DecodersStudioProps) {
  const [decoders, setDecoders] = useState<DecoderCatalogEntry[]>([]);
  const [models, setModels] = useState<ModelManifestRecord[]>([]);
  const [flips, setFlips] = useState<QuantFlipRecord[]>([]);
  const [guideTab, setGuideTab] = useState<"train" | "plugin" | "hpc">("train");
  const [lossType, setLossType] = useState<"syndrome_bce" | "degeneracy_aware" | "bce">(
    "degeneracy_aware"
  );
  const [hpcEnv, setHpcEnv] = useState<"uv" | "conda" | "apptainer">("uv");
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    void Promise.all([api.listDecoders(), api.listQuantFlips()]).then(([dRes, fRes]) => {
      setDecoders(dRes.decoders);
      setModels(dRes.models);
      setFlips(fRes.quant_flips);
    });
  }, []);

  const codeModels = useMemo(
    () => models.filter((m) => codeLabel(m.code_config) === studyCodeId),
    [models, studyCodeId]
  );

  const codeFlips = useMemo(
    () => flips.filter((f) => codeLabel(f.code_config) === studyCodeId),
    [flips, studyCodeId]
  );

  const copyText = (id: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedId(id);
    setTimeout(() => setCopiedId(null), 1600);
  };

  const trainSnippet = `uv run decoderlab train \\
  --code ${studyCodeId} \\
  --arch equivariant_mpnn \\
  --loss ${lossType} \\
  --hidden-dim 32 --num-iters 3 --epochs 10 --qat \\
  --out-dir models --db bundles/v1_seed/catalog.db

uv run decoderlab bench-latency --models-dir models --db bundles/v1_seed/catalog.db`;

  const hpcSnippet = `uv run decoderlab hpc-emit --suite ${studyCodeId}_hpc --env ${hpcEnv} --out-dir hpc_scripts
# Submit on your GPU/Slurm cluster, then merge artifacts locally:
uv run decoderlab hpc-merge --input ./hpc_out --db bundles/v1_seed/catalog.db`;

  const pluginSnippet = `import time, numpy as np, decoderlab as dl

class MyDecoder(dl.Decoder):
    name = "my_decoder"
    capabilities = dl.DecoderCapabilities(
        supported_families=("surface", "hgp", "bb", "css"),
        outputs_physical_correction=True,
    )
    def prepare(self, code, built_circuit):
        self.l_mat = code.lz if built_circuit.basis == "Z" else code.lx
        self.n = code.n
    def decode_batch(self, syndromes, channel_llrs=None, erasure_masks=None):
        shots = syndromes.shape[0]
        corr = np.zeros((shots, self.n), dtype=np.uint8)
        obs = ((corr @ self.l_mat.T) % 2).astype(np.uint8)
        return dl.DecodeResult(observable_preds=obs, corrections=corr, latencies_us=np.ones(shots))

dl.register_decoder("my_decoder", lambda params: MyDecoder())`;

  return (
    <div className="flex flex-col gap-4">
      {/* Header Banner */}
      <div className="dl-card flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-3">
        <div className="flex items-center gap-2.5">
          <Cpu className="h-4 w-4 text-[var(--dl-primary)]" />
          <div>
            <h2 className="text-sm font-semibold text-[var(--dl-text)]">
              Decoder Registry, ONNX Model Zoo &amp; Quantization ({studyCodeId.toUpperCase()})
            </h2>
            <p className="text-[11px] text-[var(--dl-muted)]">
              Inspect classical baselines, static FP32 / INT8-PTQ / INT8-QAT neural models, or bring your own custom decoder plugin.
            </p>
          </div>
        </div>
        <button
          onClick={onNextStage}
          className="dl-btn-primary inline-flex items-center gap-1.5 rounded-md px-3.5 py-1.5 text-xs font-semibold"
        >
          Next: Standard Benchmark
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Registered Decoder Backends Grid */}
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-3">
        {decoders.map((d) => (
          <div key={d.name} className="dl-card dl-card-interactive flex flex-col justify-between rounded-xl p-3.5">
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold text-[var(--dl-text)]">{d.title}</span>
                <span
                  className={`font-mono-num rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                    d.kind === "classical"
                      ? "bg-[var(--dl-primary)]/15 text-[var(--dl-primary)]"
                      : d.kind === "neural"
                        ? "bg-[var(--dl-success)]/15 text-[var(--dl-success)]"
                        : d.kind === "hybrid"
                          ? "bg-[var(--dl-violet)]/15 text-[var(--dl-violet)]"
                          : "bg-[var(--dl-warning)]/15 text-[var(--dl-warning)]"
                  }`}
                >
                  {d.is_custom ? "custom plugin" : d.kind}
                </span>
              </div>
              <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--dl-muted)]">
                {d.description}
              </p>
            </div>
            <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-[var(--dl-border)]/70 pt-2 text-[10px]">
              {d.families.map((f) => (
                <span
                  key={f}
                  className="font-mono-num rounded bg-[var(--dl-canvas)] px-1.5 py-0.5 text-[var(--dl-muted)]"
                >
                  {f}
                </span>
              ))}
              {d.supports_erasure && (
                <span className="rounded bg-[var(--dl-success)]/10 px-1.5 py-0.5 text-[var(--dl-success)]">
                  erasure
                </span>
              )}
              {d.supports_spacetime && (
                <span className="rounded bg-[var(--dl-primary)]/10 px-1.5 py-0.5 text-[var(--dl-primary)]">
                  spacetime
                </span>
              )}
            </div>
          </div>
        ))}
      </div>

      {/* Neural Model Zoo & Paired Quantization Impact */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
        <div className="dl-card rounded-xl p-4 xl:col-span-7">
          <div className="mb-3 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-[var(--dl-success)]" />
              <h3 className="text-sm font-semibold text-[var(--dl-text)]">
                Exported Static ONNX Zoo ({studyCodeId.toUpperCase()})
              </h3>
            </div>
            <span className="font-mono-num text-[11px] text-[var(--dl-muted)]">
              {codeModels.length} checkpoint(s) for {studyCodeId} · {models.length} total in catalog
            </span>
          </div>

          {codeModels.length === 0 ? (
            <div className="flex h-[180px] flex-col items-center justify-center rounded-md border border-dashed border-[var(--dl-border)] p-4 text-center text-xs text-[var(--dl-muted)]">
              No static ONNX checkpoints registered for <code>{studyCodeId}</code> yet. Use the training command below to train &amp; quantize one on your CPU/GPU.
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[var(--dl-border)] text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                    <th className="pb-2">Model ID</th>
                    <th className="pb-2">Precision</th>
                    <th className="pb-2">Transfer</th>
                    <th className="pb-2">Params</th>
                    <th className="pb-2">Size</th>
                    <th className="pb-2 text-right">Gate G5</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--dl-border)]/50">
                  {codeModels.map((m) => (
                    <tr key={m.model_id} className="hover:bg-[var(--dl-canvas)]/60">
                      <td className="font-mono-num py-2.5 font-medium text-[var(--dl-text)]">
                        {m.model_id}
                      </td>
                      <td className="font-mono-num py-2.5 text-[var(--dl-primary)]">
                        {m.precision}
                      </td>
                      <td className="font-mono-num py-2.5 text-[var(--dl-muted)]">
                        {m.source_code_preset ? `zero-shot ← ${m.source_code_preset}` : "native"}
                      </td>
                      <td className="font-mono-num py-2.5 text-[var(--dl-muted)]">
                        {(m.num_params / 1000).toFixed(1)}k
                      </td>
                      <td className="font-mono-num py-2.5 text-[var(--dl-success)]">
                        {m.file_size_kb.toFixed(1)} KB
                      </td>
                      <td className="py-2.5 text-right">
                        <span className="inline-flex items-center gap-1 rounded bg-[var(--dl-success)]/15 px-1.5 py-0.5 text-[10px] font-semibold text-[var(--dl-success)]">
                          <CheckCircle2 className="h-3 w-3" />
                          {m.gate_g5?.passed ? "EQUIV" : "—"}
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="dl-card rounded-xl p-4 xl:col-span-5">
          <div className="mb-3 flex items-center gap-2">
            <Zap className="h-4 w-4 text-[var(--dl-warning)]" />
            <h3 className="text-sm font-semibold text-[var(--dl-text)]">
              FP32 → INT8 Quantization Impact ({studyCodeId.toUpperCase()})
            </h3>
          </div>
          {codeFlips.length === 0 ? (
            <div className="flex h-[180px] items-center justify-center rounded-md border border-dashed border-[var(--dl-border)] px-4 text-center text-xs text-[var(--dl-muted)]">
              No paired FP32 vs. INT8 flip records for {studyCodeId}. Switch Study Code to <code>surface_d3</code>, <code>bb18</code>, or <code>bb72</code> to compare PTQ vs. QAT.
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
                    <th className="pb-2 text-right">Inspect</th>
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
                      <td className="py-2.5 text-right">
                        <button
                          onClick={() => onInspectFlipInDebugger(f)}
                          className="rounded border border-[var(--dl-border)] px-2 py-0.5 text-[11px] text-[var(--dl-primary)] hover:border-[var(--dl-primary)]"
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

      {/* Train, Quantize & Bring Your Own Decoder Panel */}
      <div className="dl-card rounded-xl p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Puzzle className="h-4 w-4 text-[var(--dl-primary)]" />
            <h3 className="text-sm font-semibold text-[var(--dl-text)]">
              Train, Quantize or Plug In Your Own Decoder
            </h3>
          </div>
          <div className="inline-flex rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-0.5 text-xs">
            {(
              [
                { id: "train", label: "Local Train + QAT" },
                { id: "plugin", label: "Bring Your Own Decoder" },
                { id: "hpc", label: "BYO-GPU / Slurm HPC" },
              ] as const
            ).map((t) => (
              <button
                key={t.id}
                onClick={() => setGuideTab(t.id)}
                className={`rounded px-2.5 py-1 font-medium ${
                  guideTab === t.id
                    ? "bg-[var(--dl-primary)] font-semibold text-[#08101D]"
                    : "text-[var(--dl-muted)] hover:text-[var(--dl-text)]"
                }`}
              >
                {t.label}
              </button>
            ))}
          </div>
        </div>

        {guideTab === "train" && (
          <div className="flex flex-col gap-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <span className="text-[var(--dl-muted)]">QEC Training Loss:</span>
                {(["degeneracy_aware", "syndrome_bce", "bce"] as const).map((l) => (
                  <button
                    key={l}
                    onClick={() => setLossType(l)}
                    className={`font-mono-num rounded border px-2 py-0.5 text-[11px] ${
                      lossType === l
                        ? "border-[var(--dl-success)] bg-[var(--dl-success)]/15 text-[var(--dl-success)]"
                        : "border-[var(--dl-border)] text-[var(--dl-muted)]"
                    }`}
                  >
                    {l}
                  </button>
                ))}
              </div>
              <button
                onClick={() => copyText("train", trainSnippet)}
                className="dl-btn-secondary inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px]"
              >
                {copiedId === "train" ? (
                  <Check className="h-3.5 w-3.5 text-[var(--dl-success)]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedId === "train" ? "Copied" : "Copy Commands"}
              </button>
            </div>
            <pre className="font-mono-num overflow-x-auto rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3 text-[11px] leading-relaxed text-[var(--dl-success)]">
              {trainSnippet}
            </pre>
          </div>
        )}

        {guideTab === "plugin" && (
          <div className="flex flex-col gap-2.5 text-xs">
            <div className="flex items-center justify-between">
              <span className="text-[var(--dl-muted)]">
                Subclass <code>dl.Decoder</code> and register with <code>dl.register_decoder()</code> to benchmark against standard baselines under Gates G0–G3.
              </span>
              <button
                onClick={() => copyText("plugin", pluginSnippet)}
                className="dl-btn-secondary inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px]"
              >
                {copiedId === "plugin" ? (
                  <Check className="h-3.5 w-3.5 text-[var(--dl-success)]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedId === "plugin" ? "Copied" : "Copy Python Plugin"}
              </button>
            </div>
            <pre className="font-mono-num overflow-x-auto rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3 text-[11px] leading-relaxed text-[var(--dl-text)]">
              {pluginSnippet}
            </pre>
          </div>
        )}

        {guideTab === "hpc" && (
          <div className="flex flex-col gap-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Server className="h-3.5 w-3.5 text-[var(--dl-primary)]" />
                <span className="text-[var(--dl-muted)]">Cluster Environment:</span>
                {(["uv", "conda", "apptainer"] as const).map((env) => (
                  <button
                    key={env}
                    onClick={() => setHpcEnv(env)}
                    className={`font-mono-num rounded border px-2 py-0.5 text-[11px] ${
                      hpcEnv === env
                        ? "border-[var(--dl-primary)] bg-[var(--dl-primary)]/15 text-[var(--dl-primary)]"
                        : "border-[var(--dl-border)] text-[var(--dl-muted)]"
                    }`}
                  >
                    {env}
                  </button>
                ))}
              </div>
              <button
                onClick={() => copyText("hpc", hpcSnippet)}
                className="dl-btn-secondary inline-flex items-center gap-1 rounded px-2.5 py-1 text-[11px]"
              >
                {copiedId === "hpc" ? (
                  <Check className="h-3.5 w-3.5 text-[var(--dl-success)]" />
                ) : (
                  <Copy className="h-3.5 w-3.5" />
                )}
                {copiedId === "hpc" ? "Copied" : "Copy Slurm CLI"}
              </button>
            </div>
            <pre className="font-mono-num overflow-x-auto rounded-md border border-[var(--dl-border)] bg-[var(--dl-canvas)] p-3 text-[11px] leading-relaxed text-[var(--dl-success)]">
              {hpcSnippet}
            </pre>
          </div>
        )}
      </div>
    </div>
  );
}
