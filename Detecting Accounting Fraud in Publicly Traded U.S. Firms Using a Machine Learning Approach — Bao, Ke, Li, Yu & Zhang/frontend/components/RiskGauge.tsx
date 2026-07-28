"use client";
import { riskColor, riskLevel } from "@/lib/api";

// Semicircular risk gauge. Score in [0,1]; colour reserved for risk level only.
export function RiskGauge({ score, percentile }: { score: number; percentile?: number | null }) {
  const level = riskLevel(score);
  const color = riskColor[level];
  const R = 92, CX = 110, CY = 110, W = 16;
  const a0 = Math.PI, a1 = 0; // 180deg -> 0deg
  const ang = a0 + (a1 - a0) * Math.min(1, Math.max(0, score));
  const pt = (a: number, r = R) => [CX + r * Math.cos(a), CY - r * Math.sin(a)];
  const arc = (from: number, to: number, r = R) => {
    const [x0, y0] = pt(from, r), [x1, y1] = pt(to, r);
    const large = Math.abs(to - from) > Math.PI ? 1 : 0;
    const sweep = to < from ? 1 : 0;
    return `M ${x0} ${y0} A ${r} ${r} 0 ${large} ${sweep} ${x1} ${y1}`;
  };
  const [nx, ny] = pt(ang, R - 2);

  return (
    <div className="flex flex-col items-center">
      <svg viewBox="0 0 220 132" width="100%" style={{ maxWidth: 260 }}>
        {/* ticks for low/med/high zones */}
        <path d={arc(a0, a1)} fill="none" stroke="#20242b" strokeWidth={W} strokeLinecap="round" />
        {/* zone hints (very subtle) */}
        <path d={arc(a0, a0 + (a1 - a0) * 0.15)} fill="none" stroke="#34d399" strokeOpacity={0.22} strokeWidth={W} strokeLinecap="round" />
        <path d={arc(a0 + (a1 - a0) * 0.5, a1)} fill="none" stroke="#ff5b5b" strokeOpacity={0.22} strokeWidth={W} strokeLinecap="round" />
        {/* value arc */}
        <path d={arc(a0, ang)} fill="none" stroke={color} strokeWidth={W} strokeLinecap="round"
          style={{ transition: "all 700ms cubic-bezier(.2,.7,.2,1)" }} />
        {/* needle dot */}
        <circle cx={nx} cy={ny} r={5.5} fill={color} style={{ transition: "all 700ms cubic-bezier(.2,.7,.2,1)" }} />
        <circle cx={nx} cy={ny} r={11} fill={color} fillOpacity={0.18} style={{ transition: "all 700ms cubic-bezier(.2,.7,.2,1)" }} />
      </svg>
      <div className="-mt-6 flex flex-col items-center">
        <div className="num text-4xl font-semibold tabular-nums" style={{ color }}>
          {(score * 100).toFixed(1)}
        </div>
        <div className="num text-[10px] uppercase tracking-[0.22em] text-mut2">risk score /100</div>
        <div className="num mt-2 rounded px-2 py-0.5 text-[11px] font-medium uppercase tracking-wider"
          style={{ color, background: `${color}1a` }}>
          {level} risk
        </div>
        {percentile != null && (
          <div className="mt-1.5 text-[11px] text-mut">
            ranks in top <span className="num text-ink">{(100 - percentile).toFixed(2)}%</span> of test set
          </div>
        )}
      </div>
    </div>
  );
}
