import { useEffect, useMemo, useState } from "react";
import { Command, CornerDownLeft, Search } from "lucide-react";
import type { WorkspaceTab } from "../api/client";

export interface CommandItem {
  id: string;
  label: string;
  group: string;
  hint?: string;
  action: () => void;
}

interface CommandPaletteProps {
  open: boolean;
  onClose: () => void;
  items: CommandItem[];
  onSwitchTab: (tab: WorkspaceTab) => void;
}

export function CommandPalette({ open, onClose, items }: CommandPaletteProps) {
  const [query, setQuery] = useState("");
  const [selected, setSelected] = useState(0);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return items;
    return items.filter(
      (i) => i.label.toLowerCase().includes(q) || i.group.toLowerCase().includes(q)
    );
  }, [items, query]);

  useEffect(() => {
    if (open) {
      setQuery("");
      setSelected(0);
    }
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelected((s) => Math.min(s + 1, Math.max(0, filtered.length - 1)));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelected((s) => Math.max(s - 1, 0));
      } else if (e.key === "Enter" && filtered[selected]) {
        e.preventDefault();
        filtered[selected].action();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, filtered, selected, onClose]);

  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-start justify-center bg-black/60 pt-24 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <div
        className="w-full max-w-lg overflow-hidden rounded-lg border border-[var(--dl-border)] bg-[var(--dl-surface)] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2.5 border-b border-[var(--dl-border)] px-3.5 py-2.5">
          <Search className="h-4 w-4 text-[var(--dl-muted)]" />
          <input
            autoFocus
            value={query}
            onChange={(e) => {
              setQuery(e.target.value);
              setSelected(0);
            }}
            placeholder="Jump to workspace, algebraic code preset, or action..."
            className="w-full bg-transparent text-sm text-[var(--dl-text)] placeholder-[var(--dl-muted)] focus:outline-none"
          />
          <kbd className="font-mono-num rounded border border-[var(--dl-border)] px-1.5 py-0.5 text-[10px] text-[var(--dl-muted)]">
            ESC
          </kbd>
        </div>

        <div className="max-h-72 overflow-y-auto py-1.5">
          {filtered.length === 0 && (
            <div className="px-4 py-6 text-center text-xs text-[var(--dl-muted)]">
              No matching commands.
            </div>
          )}
          {filtered.map((item, idx) => (
            <button
              key={item.id}
              onClick={() => {
                item.action();
                onClose();
              }}
              onMouseEnter={() => setSelected(idx)}
              className={`flex w-full items-center justify-between px-3.5 py-2 text-left text-xs transition-colors ${
                idx === selected
                  ? "bg-[var(--dl-primary)]/15 text-[var(--dl-text)]"
                  : "text-[var(--dl-muted)] hover:bg-[var(--dl-surface-2)]"
              }`}
            >
              <div className="flex items-center gap-2.5">
                <Command className="h-3.5 w-3.5 text-[var(--dl-primary)]" />
                <span className="font-medium text-[var(--dl-text)]">{item.label}</span>
                <span className="rounded bg-[var(--dl-canvas)] px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-[var(--dl-muted)]">
                  {item.group}
                </span>
              </div>
              <div className="flex items-center gap-1.5 text-[10px] text-[var(--dl-muted)]">
                {item.hint && <span className="font-mono-num">{item.hint}</span>}
                {idx === selected && <CornerDownLeft className="h-3 w-3 text-[var(--dl-primary)]" />}
              </div>
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
