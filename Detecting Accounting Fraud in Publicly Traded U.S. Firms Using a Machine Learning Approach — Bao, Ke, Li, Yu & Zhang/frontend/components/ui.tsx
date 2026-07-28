import { ReactNode } from "react";

export function Panel({ children, className = "", label, right }:
  { children: ReactNode; className?: string; label?: string; right?: ReactNode }) {
  return (
    <section className={`rounded-lg border border-border bg-panel/70 ${className}`}>
      {label && (
        <div className="flex items-center justify-between border-b border-border px-4 py-2.5">
          <h3 className="num text-[11px] uppercase tracking-[0.18em] text-mut">{label}</h3>
          {right}
        </div>
      )}
      <div className="p-4">{children}</div>
    </section>
  );
}

export function Stat({ label, value, sub, accent }:
  { label: string; value: ReactNode; sub?: ReactNode; accent?: string }) {
  return (
    <div className="rounded-lg border border-border bg-panel/70 px-4 py-3">
      <div className="num text-[10px] uppercase tracking-[0.16em] text-mut2">{label}</div>
      <div className="num mt-1 text-2xl font-medium tabular-nums" style={accent ? { color: accent } : undefined}>{value}</div>
      {sub && <div className="mt-0.5 text-[11px] text-mut">{sub}</div>}
    </div>
  );
}

export function Tag({ children, color = "#9aa2ad", bg }: { children: ReactNode; color?: string; bg?: string }) {
  return (
    <span className="num rounded-sm px-1.5 py-0.5 text-[10px] font-medium uppercase tracking-wider"
      style={{ color, background: bg ?? `${color}1f` }}>{children}</span>
  );
}

const GROUP_COLORS: Record<string, string> = {
  raw: "#7aa2f7", beneish: "#bb9af7", altman: "#7dcfff", sizenorm: "#9ece6a",
  yoy: "#e0af68", peerz: "#f7768e", text: "#f5a623", flag: "#565f89",
};
export function groupColor(g: string) { return GROUP_COLORS[g] ?? "#9aa2ad"; }

export function Skeleton({ className = "" }: { className?: string }) {
  return <div className={`skeleton ${className}`} />;
}
