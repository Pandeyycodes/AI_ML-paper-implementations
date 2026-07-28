"use client";
import { useState } from "react";
import { Feature, fmt } from "@/lib/api";
import { groupColor } from "@/components/ui";

// Diverging SHAP-contribution chart: each feature pushes the risk up (red,
// right) or down (green, left) from the model's base rate. Sorted by impact.
export function ShapWaterfall({ features, baseValue, score }:
  { features: Feature[]; baseValue: number; score: number }) {
  const [hover, setHover] = useState<number | null>(null);
  const rows = features.slice(0, 9);
  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.shap)), 1e-6);

  return (
    <div>
      <div className="mb-3 flex items-center justify-between text-[11px] text-mut">
        <span className="flex items-center gap-1.5"><Dot c="#34d399" /> lowers risk</span>
        <span className="num text-mut2">base rate → {(score * 100).toFixed(1)} score</span>
        <span className="flex items-center gap-1.5">raises risk <Dot c="#ff5b5b" /></span>
      </div>
      <div className="space-y-[3px]">
        {rows.map((f, i) => {
          const pos = f.shap >= 0;
          const w = (Math.abs(f.shap) / maxAbs) * 50; // percent of half-width
          const c = pos ? "#ff5b5b" : "#34d399";
          return (
            <div key={f.feature} className="group relative flex items-center gap-2 rounded px-1 py-[3px] hover:bg-panel2"
              onMouseEnter={() => setHover(i)} onMouseLeave={() => setHover(null)}>
              <div className="w-[38%] shrink-0 text-right">
                <div className="truncate text-[12px] text-ink" title={f.name}>{f.name}</div>
                <div className="num text-[10px]" style={{ color: groupColor(f.group) }}>
                  {f.group} · {fmt.num(f.value, 2)}
                </div>
              </div>
              <div className="relative h-[22px] flex-1">
                <div className="absolute left-1/2 top-0 h-full w-px bg-borderlt" />
                <div className="absolute top-1/2 h-[10px] -translate-y-1/2 rounded-[2px]"
                  style={{
                    [pos ? "left" : "right"]: "50%",
                    width: `${w}%`, background: c,
                    boxShadow: hover === i ? `0 0 0 1px ${c}, 0 0 10px ${c}66` : "none",
                    transition: "width 600ms cubic-bezier(.2,.7,.2,1), box-shadow 150ms",
                  } as React.CSSProperties} />
              </div>
              <div className="num w-[52px] shrink-0 text-right text-[11px] tabular-nums" style={{ color: c }}>
                {pos ? "+" : ""}{f.shap.toFixed(3)}
              </div>
              {hover === i && f.why && (
                <div className="absolute -top-1 left-[38%] z-20 max-w-[260px] -translate-y-full rounded border border-borderlt bg-panel2 px-2.5 py-1.5 text-[11px] text-mut shadow-xl">
                  {f.why}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

function Dot({ c }: { c: string }) {
  return <span className="inline-block h-2 w-2 rounded-full" style={{ background: c }} />;
}
