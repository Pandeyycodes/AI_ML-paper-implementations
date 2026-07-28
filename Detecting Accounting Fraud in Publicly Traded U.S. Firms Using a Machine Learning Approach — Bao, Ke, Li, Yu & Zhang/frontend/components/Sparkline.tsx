"use client";
import { useState } from "react";
import { SparkPoint, fmt } from "@/lib/api";

// Compact YoY sparkline for one raw variable, with the focal fiscal year marked
// and hover readout of exact values.
export function Sparkline({ label, points, focusYear }:
  { label: string; points: SparkPoint[]; focusYear: number }) {
  const [hi, setHi] = useState<number | null>(null);
  const pts = points.filter((p) => p.value !== null) as { fyear: number; value: number }[];
  if (pts.length < 2) return (
    <div className="rounded border border-border bg-panel/60 px-3 py-2">
      <div className="num text-[10px] uppercase tracking-wider text-mut2">{label}</div>
      <div className="mt-2 text-[11px] text-mut2">insufficient history</div>
    </div>
  );

  const W = 150, H = 40, P = 4;
  const xs = pts.map((p) => p.fyear);
  const ys = pts.map((p) => p.value);
  const xmin = Math.min(...xs), xmax = Math.max(...xs);
  const ymin = Math.min(...ys), ymax = Math.max(...ys);
  const sx = (x: number) => P + ((x - xmin) / (xmax - xmin || 1)) * (W - 2 * P);
  const sy = (y: number) => H - P - ((y - ymin) / (ymax - ymin || 1)) * (H - 2 * P);
  const d = pts.map((p, i) => `${i ? "L" : "M"} ${sx(p.fyear).toFixed(1)} ${sy(p.value).toFixed(1)}`).join(" ");
  const area = `${d} L ${sx(xmax)} ${H - P} L ${sx(xmin)} ${H - P} Z`;
  const fi = pts.findIndex((p) => p.fyear === focusYear);
  const last = pts[pts.length - 1];
  // true YoY change at the focal year (focus vs prior contiguous year), which
  // is what the "sudden jump" fraud signal is about — not total 25-yr growth.
  const anchor = fi >= 0 ? fi : pts.length - 1;
  const prev = anchor > 0 ? pts[anchor - 1] : null;
  const chg = prev && prev.value !== 0
    ? (pts[anchor].value - prev.value) / Math.abs(prev.value) : 0;
  const show = hi != null ? pts[hi] : (fi >= 0 ? pts[fi] : last);
  const trendUp = chg >= 0;

  return (
    <div className="rounded border border-border bg-panel/60 px-3 py-2 transition hover:border-borderlt">
      <div className="flex items-center justify-between">
        <span className="num text-[10px] uppercase tracking-wider text-mut2">{label}</span>
        <span className="num text-[10px]" style={{ color: trendUp ? "#7dcfff" : "#e0af68" }}>
          {chg >= 0 ? "▲" : "▼"} {fmt.pct(Math.abs(chg), 0)}
        </span>
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} width="100%" className="mt-1"
        onMouseLeave={() => setHi(null)}
        onMouseMove={(e) => {
          const r = (e.target as SVGElement).closest("svg")!.getBoundingClientRect();
          const rx = ((e.clientX - r.left) / r.width) * W;
          let bi = 0, bd = 1e9;
          pts.forEach((p, i) => { const dd = Math.abs(sx(p.fyear) - rx); if (dd < bd) { bd = dd; bi = i; } });
          setHi(bi);
        }}>
        <defs>
          <linearGradient id={`g-${label}`} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#f5a623" stopOpacity="0.18" />
            <stop offset="100%" stopColor="#f5a623" stopOpacity="0" />
          </linearGradient>
        </defs>
        <path d={area} fill={`url(#g-${label})`} />
        <path d={d} fill="none" stroke="#f5a623" strokeWidth="1.4" />
        {fi >= 0 && <circle cx={sx(pts[fi].fyear)} cy={sy(pts[fi].value)} r="2.6" fill="#f5a623" />}
        {hi != null && <>
          <line x1={sx(pts[hi].fyear)} y1="0" x2={sx(pts[hi].fyear)} y2={H} stroke="#2b313a" strokeWidth="1" />
          <circle cx={sx(pts[hi].fyear)} cy={sy(pts[hi].value)} r="3" fill="#fff" />
        </>}
      </svg>
      <div className="mt-1 flex items-center justify-between text-[11px]">
        <span className="num text-mut2">FY{show.fyear}</span>
        <span className="num text-ink">{fmt.num(show.value, 1)}</span>
      </div>
    </div>
  );
}
