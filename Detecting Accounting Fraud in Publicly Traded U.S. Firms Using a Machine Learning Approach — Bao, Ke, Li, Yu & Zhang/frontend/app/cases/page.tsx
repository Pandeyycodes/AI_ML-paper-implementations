"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { api, AAERCase, fmt, riskColor, riskLevel } from "@/lib/api";
import { Panel, Tag, Skeleton } from "@/components/ui";

export default function CasesPage() {
  const [cases, setCases] = useState<AAERCase[] | null>(null);
  useEffect(() => { api.cases().then((r) => setCases(r.cases)).catch(() => setCases([])); }, []);

  return (
    <div className="animate-fadeup">
      <div className="mb-5">
        <h1 className="serif text-3xl font-semibold text-ink">Fraud Case Studies</h1>
        <p className="mt-1 max-w-[720px] text-[13px] text-mut">
          Real SEC Accounting &amp; Auditing Enforcement Release (AAER) frauds from the out-of-sample test window,
          and how highly LedgerGuard independently ranked them — with the exact features that drove each score.
          These are genuine enforcement actions; respondent names are auto-extracted from live SEC records.
        </p>
      </div>

      {!cases ? (
        <div className="space-y-4">{[0, 1, 2].map((i) => <Skeleton key={i} className="h-44 w-full rounded-lg" />)}</div>
      ) : (
        <div className="space-y-4">
          {cases.map((c, i) => <CaseCard key={c.p_aaer ?? i} c={c} i={i} />)}
        </div>
      )}
    </div>
  );
}

function CaseCard({ c, i }: { c: AAERCase; i: number }) {
  const level = riskLevel(c.score);
  const color = riskColor[level];
  return (
    <Panel className="!p-0 overflow-hidden" >
      <div className="grid grid-cols-12">
        {/* left rail: rank */}
        <div className="col-span-12 flex items-center gap-4 border-b border-border bg-panel2/40 p-4 md:col-span-3 md:flex-col md:items-start md:justify-center md:border-b-0 md:border-r">
          <div>
            <div className="num text-[10px] uppercase tracking-wider text-mut2">model rank</div>
            <div className="num text-3xl font-semibold" style={{ color }}>#{c.rank}</div>
            <div className="num text-[11px] text-mut">of 35,166 · top {(100 - c.percentile).toFixed(2)}%</div>
          </div>
          <div className="md:mt-3">
            <div className="num text-[10px] uppercase tracking-wider text-mut2">risk score</div>
            <div className="num text-xl" style={{ color }}>{(c.score * 100).toFixed(1)}<span className="text-[11px] text-mut2">/100</span></div>
          </div>
        </div>

        {/* body */}
        <div className="col-span-12 p-4 md:col-span-9">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Tag color="#ff5b5b">AAER #{c.p_aaer}</Tag>
              <span className="num text-[12px] text-mut">gvkey {c.gvkey} · FY{c.fyear}</span>
            </div>
            <Link href={`/firm/${c.gvkey}/${c.fyear}`} className="num text-[12px] text-accent hover:underline">open full analysis →</Link>
          </div>

          <h3 className="serif mt-2 text-lg text-ink">
            {c.respondents ? c.respondents : `Confirmed accounting fraud · AAER #${c.p_aaer}`}
          </h3>
          <p className="mt-1 text-[12px] leading-relaxed text-mut">
            A confirmed SEC enforcement action in fiscal {c.fyear}. The model flagged it at the
            <span className="num" style={{ color }}> {(100 - c.percentile).toFixed(2)}th</span> percentile of risk without
            ever seeing the label — driven primarily by:
          </p>

          <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
            {c.top_features.filter((f) => f.shap > 0).slice(0, 4).map((f) => (
              <div key={f.feature} className="flex items-center justify-between rounded border border-border bg-panel2/40 px-3 py-2">
                <div>
                  <div className="text-[12px] text-ink">{f.name}</div>
                  <div className="text-[10px] text-mut2">{f.why || f.group}</div>
                </div>
                <span className="num text-[12px] text-risk-high">+{f.shap.toFixed(3)}</span>
              </div>
            ))}
          </div>

          <a className="num mt-3 inline-block text-[11px] text-mut2 hover:text-accent"
            href="https://www.sec.gov/enforcement-litigation/accounting-auditing-enforcement-releases"
            target="_blank" rel="noreferrer">cross-reference on SEC.gov ↗</a>
        </div>
      </div>
    </Panel>
  );
}
