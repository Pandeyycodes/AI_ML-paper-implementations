"use client";
import { useEffect, useState } from "react";
import { useParams, useRouter } from "next/navigation";
import Link from "next/link";
import { api, FirmDetail, fmt, riskColor, riskLevel } from "@/lib/api";
import { Panel, Stat, Tag, Skeleton } from "@/components/ui";
import { RiskGauge } from "@/components/RiskGauge";
import { ShapWaterfall } from "@/components/ShapWaterfall";
import { Sparkline } from "@/components/Sparkline";

const SPARK_LABELS: Record<string, string> = {
  sale: "Sales", ni: "Net income", rect: "Receivables", invt: "Inventory",
  at: "Total assets", che: "Cash", cogs: "COGS", ceq: "Common equity",
};

export default function FirmPage() {
  const { gvkey, fyear } = useParams<{ gvkey: string; fyear: string }>();
  const router = useRouter();
  const [d, setD] = useState<FirmDetail | null>(null);
  const [loading, setLoading] = useState(true);
  const [err, setErr] = useState(false);

  useEffect(() => {
    setLoading(true); setErr(false);
    api.firm(Number(gvkey), Number(fyear))
      .then((x) => { setD(x); setLoading(false); })
      .catch(() => { setErr(true); setLoading(false); });
  }, [gvkey, fyear]);

  const years = d ? (d.sparklines.at || []).map((p) => p.fyear) : [];
  const idx = years.indexOf(Number(fyear));

  if (err) return (
    <div className="mt-10 text-center text-mut">
      Could not load firm <span className="num text-ink">{gvkey}</span> / FY{fyear}.
      <div className="mt-3"><Link href="/leaderboard" className="text-accent">← back to leaderboard</Link></div>
    </div>
  );

  if (loading || !d) return <FirmSkeleton />;

  const level = riskLevel(d.score);
  const color = riskColor[level];
  const isFraud = d.misstate === 1;

  return (
    <div className="animate-fadeup">
      {/* header */}
      <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="serif text-3xl font-semibold text-ink">Firm <span className="num">{d.gvkey}</span></h1>
            {isFraud
              ? <Tag color="#ff5b5b">AAER fraud · confirmed</Tag>
              : <Tag color="#34d399">no enforcement action</Tag>}
            {d.out_of_sample && <Tag color="#7dcfff">out-of-sample</Tag>}
          </div>
          <p className="mt-1 text-[13px] text-mut">
            Fiscal year <span className="num text-ink">{d.fyear}</span> · Compustat gvkey ·
            scored by XGBoost on 90 accounting + fraud-theory features
          </p>
        </div>
        {/* year stepper */}
        <div className="flex items-center gap-1 rounded border border-border bg-panel px-1 py-1">
          <StepBtn dir="◀" disabled={idx <= 0} onClick={() => router.push(`/firm/${gvkey}/${years[idx - 1]}`)} />
          <span className="num px-2 text-[13px] text-ink">FY {d.fyear}</span>
          <StepBtn dir="▶" disabled={idx < 0 || idx >= years.length - 1} onClick={() => router.push(`/firm/${gvkey}/${years[idx + 1]}`)} />
        </div>
      </div>

      <div className="grid grid-cols-12 gap-4">
        {/* left: gauge + stats */}
        <div className="col-span-12 lg:col-span-4 space-y-4">
          <Panel label="Risk assessment">
            <RiskGauge score={d.score} percentile={d.percentile} />
          </Panel>
          <div className="grid grid-cols-2 gap-3">
            <Stat label="Model rank" value={d.rank ? `#${fmt.int(d.rank)}` : "—"} sub={d.rank ? "of 35,166 firm-yrs" : "not in test set"} />
            <Stat label="Percentile" value={d.percentile != null ? fmt.num(d.percentile, 1) : "—"} sub="risk ranking" accent={color} />
            <Stat label="Sales" value={fmt.money(d.raw.sale ?? null)} sub={`FY${d.fyear}`} />
            <Stat label="Net income" value={fmt.money(d.raw.ni ?? null)} accent={(d.raw.ni ?? 0) < 0 ? "#ff5b5b" : undefined} />
          </div>
        </div>

        {/* right: SHAP waterfall */}
        <div className="col-span-12 lg:col-span-8">
          <Panel label="Why — SHAP feature contributions" className="h-full"
            right={<span className="num text-[10px] text-mut2">top drivers of this score</span>}>
            <ShapWaterfall features={d.top_features} baseValue={d.base_value} score={d.score} />
            <p className="mt-3 border-t border-border pt-3 text-[11px] leading-relaxed text-mut2">
              Contributions are Shapley values from the trained model: how much each feature moved this
              firm's risk above (red) or below (green) the baseline rate. Hover a row for the fraud rationale.
            </p>
          </Panel>
        </div>

        {/* AAER cross-reference (fraud only) */}
        {isFraud && (
          <div className="col-span-12">
            <Panel label="AAER cross-reference — real SEC enforcement vs model" className="border-risk-high/30">
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                <div>
                  <div className="num mb-2 text-[11px] uppercase tracking-wider text-risk-high">SEC allegation</div>
                  <div className="rounded border border-border bg-panel2/50 p-3">
                    <div className="flex items-center justify-between">
                      <span className="text-[13px] text-ink">
                        {d.aaer_case?.respondents || "SEC-named respondents"}
                      </span>
                      <Tag color="#ff5b5b">AAER #{d.p_aaer}</Tag>
                    </div>
                    <p className="mt-2 text-[12px] leading-relaxed text-mut">
                      This firm-year is a confirmed accounting fraud in the SEC's Accounting &amp; Auditing
                      Enforcement Releases — the ground-truth label from Bao et al. (2020). AAER #{d.p_aaer}.
                    </p>
                    <a className="num mt-2 inline-block text-[11px] text-accent hover:underline"
                      href={`https://www.sec.gov/enforcement-litigation/accounting-auditing-enforcement-releases?aId=&year=${d.fyear + 2}&month=All`}
                      target="_blank" rel="noreferrer">view SEC AAER records ↗</a>
                  </div>
                </div>
                <div>
                  <div className="num mb-2 text-[11px] uppercase tracking-wider" style={{ color }}>What the model flagged</div>
                  <div className="rounded border border-border bg-panel2/50 p-3">
                    <p className="text-[12px] leading-relaxed text-mut">
                      LedgerGuard independently scored this firm <span className="num" style={{ color }}>{(d.score * 100).toFixed(1)}/100</span>
                      {d.rank && <> — rank <span className="num text-ink">#{d.rank}</span> of 35,166, top <span className="num text-ink">{(100 - (d.percentile ?? 0)).toFixed(2)}%</span></>}.
                      Primary red flags:
                    </p>
                    <ul className="mt-2 space-y-1">
                      {d.top_features.filter((f) => f.shap > 0).slice(0, 4).map((f) => (
                        <li key={f.feature} className="flex items-center justify-between text-[12px]">
                          <span className="text-ink">{f.name}</span>
                          <span className="num text-risk-high">+{f.shap.toFixed(3)}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>
              </div>
            </Panel>
          </div>
        )}

        {/* sparklines */}
        <div className="col-span-12">
          <Panel label="Year-over-year trends — key raw variables">
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-4">
              {Object.entries(d.sparklines).map(([k, pts]) => (
                <Sparkline key={k} label={SPARK_LABELS[k] || k} points={pts} focusYear={d.fyear} />
              ))}
            </div>
          </Panel>
        </div>
      </div>
    </div>
  );
}

function StepBtn({ dir, disabled, onClick }: { dir: string; disabled: boolean; onClick: () => void }) {
  return (
    <button disabled={disabled} onClick={onClick}
      className="num rounded px-2 py-1 text-[12px] text-mut transition enabled:hover:bg-panel2 enabled:hover:text-ink disabled:opacity-30">
      {dir}
    </button>
  );
}

function FirmSkeleton() {
  return (
    <div>
      <Skeleton className="mb-5 h-9 w-64" />
      <div className="grid grid-cols-12 gap-4">
        <div className="col-span-12 space-y-4 lg:col-span-4">
          <Skeleton className="h-64 w-full rounded-lg" />
          <div className="grid grid-cols-2 gap-3">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-20 rounded-lg" />)}</div>
        </div>
        <div className="col-span-12 lg:col-span-8"><Skeleton className="h-80 w-full rounded-lg" /></div>
        <div className="col-span-12"><Skeleton className="h-40 w-full rounded-lg" /></div>
      </div>
    </div>
  );
}
