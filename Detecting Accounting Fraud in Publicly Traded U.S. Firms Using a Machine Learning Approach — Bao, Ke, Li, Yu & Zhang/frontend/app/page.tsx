"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { api, Summary, ShapGlobal, TextFindings, fmt } from "@/lib/api";
import { Panel, Stat, Skeleton, groupColor } from "@/components/ui";

export default function Overview() {
  const [s, setS] = useState<Summary | null>(null);
  const [shap, setShap] = useState<ShapGlobal | null>(null);
  const [text, setText] = useState<TextFindings | null>(null);

  useEffect(() => {
    api.summary().then(setS).catch(() => {});
    api.shapGlobal().then(setShap).catch(() => {});
    api.textFindings().then(setText).catch(() => {});
  }, []);

  return (
    <div className="animate-fadeup space-y-5">
      {/* hero */}
      <div className="rounded-lg border border-border bg-gradient-to-br from-panel to-bg p-7">
        <div className="flex items-center gap-2 text-[11px] uppercase tracking-[0.2em] text-accent">
          <span className="inline-block h-1.5 w-1.5 rounded-full bg-accent" />
          machine-learning forensic accounting
        </div>
        <h1 className="serif mt-3 max-w-[720px] text-[34px] font-semibold leading-[1.1] text-ink">
          Ranking US public firms by the probability their books are cooked.
        </h1>
        <p className="mt-3 max-w-[680px] text-[14px] leading-relaxed text-mut">
          LedgerGuard replicates and extends Bao et al. (2020, <span className="italic">Journal of Accounting Research</span>),
          learning from <span className="num text-ink">28</span> raw accounting variables plus engineered fraud-theory
          features, and validating against real SEC enforcement actions with a strict 24-month disclosure gap.
        </p>
        <div className="mt-5 flex flex-wrap gap-3">
          <Link href="/leaderboard" className="rounded bg-accent px-4 py-2 text-[13px] font-medium text-bg transition hover:brightness-110">
            Open risk leaderboard →
          </Link>
          <Link href="/cases" className="rounded border border-border px-4 py-2 text-[13px] text-mut transition hover:border-borderlt hover:text-ink">
            View fraud case studies
          </Link>
        </div>

        {/* signature visual: where the confirmed frauds land in the ranking */}
        <div className="mt-7 border-t border-border/70 pt-5">
          <RiskRibbon />
        </div>
      </div>

      {/* headline stats */}
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        {s ? <>
          <Stat label="Firm-years analysed" value={fmt.int(s.dataset.n_rows)} sub={`${s.dataset.fyear_min}–${s.dataset.fyear_max}, ${fmt.int(s.dataset.n_firms)} firms`} />
          <Stat label="Confirmed AAER frauds" value={fmt.int(s.dataset.n_fraud)} sub={`${s.dataset.n_aaer} distinct cases`} accent="#ff5b5b" />
          <Stat label="Base rate" value={`${s.dataset.base_rate_pct}%`} sub="≈ 1 in 151 — extreme imbalance" accent="#f5a623" />
          <Stat label="Model AUC (out-of-sample)" value={fmt.num(s.model.pooled_metrics.auc, 3)} sub="pooled 2003–2008" accent="#34d399" />
        </> : Array.from({ length: 4 }).map((_, i) => <Skeleton key={i} className="h-[86px] rounded-lg" />)}
      </div>

      <div className="grid grid-cols-12 gap-4">
        {/* metric rationale */}
        <div className="col-span-12 lg:col-span-7">
          <Panel label="Why we never report accuracy" className="h-full border-accent/20">
            <p className="text-[13px] leading-relaxed text-mut">
              At a <span className="num text-accent">0.66%</span> fraud base rate, a model that predicts
              <span className="text-ink"> “no fraud” for every firm</span> scores
              <span className="num text-ink"> 99.34%</span> accuracy — while catching
              <span className="text-risk-high"> zero frauds</span>. Accuracy is worse than useless here.
            </p>
            <div className="mt-4 grid grid-cols-2 gap-3">
              <div className="rounded border border-border bg-panel2/40 p-3">
                <div className="num text-[10px] uppercase tracking-wider text-mut2">what we optimise</div>
                <div className="num mt-1 text-[15px] text-ink">AUC · NDCG@k</div>
                <p className="mt-1 text-[11px] text-mut">Ranking metrics: do real frauds sit at the top of the list an auditor would inspect?</p>
              </div>
              <div className="rounded border border-risk-high/25 bg-risk-high/[0.05] p-3">
                <div className="num text-[10px] uppercase tracking-wider text-risk-high/80">what we reject</div>
                <div className="num mt-1 text-[15px] text-mut line-through">accuracy</div>
                <p className="mt-1 text-[11px] text-mut">Rewards a model that never flags anything. Deliberately absent from every result.</p>
              </div>
            </div>
          </Panel>
        </div>

        {/* model comparison */}
        <div className="col-span-12 lg:col-span-5">
          <Panel label="Model performance — pooled OOS 2003–2008" className="h-full">
            {s ? <ModelBars s={s} /> : <Skeleton className="h-40 w-full" />}
          </Panel>
        </div>

        {/* global SHAP */}
        <div className="col-span-12 lg:col-span-7">
          <Panel label="Global feature importance — mean |SHAP|"
            right={<span className="num text-[10px] text-mut2">what drives the model overall</span>}>
            {shap ? <GlobalShap shap={shap} /> : <Skeleton className="h-64 w-full" />}
          </Panel>
        </div>

        {/* text extension */}
        <div className="col-span-12 lg:col-span-5">
          <Panel label="Text extension — does 10-K language help?" className="h-full">
            {text?.available ? <TextPanel t={text} /> : <Skeleton className="h-64 w-full" />}
          </Panel>
        </div>
      </div>

      {/* methodology */}
      <Panel label="Methodology — the 24-month disclosure gap">
        <div className="grid grid-cols-1 items-center gap-4 md:grid-cols-[1fr_auto]">
          <p className="text-[13px] leading-relaxed text-mut">
            Fraud takes ~24 months on average to surface (Dyck, Morse &amp; Zingales 2010). So to predict fiscal year
            <span className="num text-ink"> T</span>, we train only on data through
            <span className="num text-ink"> T−2</span> and discard year
            <span className="num text-accent"> T−1</span> entirely — a firm-year there may be an undiscovered fraud
            still mislabelled “clean,” which would poison the training labels. No naive chronological split.
          </p>
          <GapDiagram />
        </div>
      </Panel>
    </div>
  );
}

function ModelBars({ s }: { s: Summary }) {
  const items = [
    { label: "XGBoost + engineered features", m: s.model.pooled_metrics.auc, c: "#34d399", tag: "production" },
    { label: "RUSBoost · 28 raw (paper baseline)", m: s.baseline?.auc ?? 0, c: "#7aa2f7" },
    { label: "RUSBoost · 14 ratios", m: s.ratio_baseline?.auc ?? 0, c: "#565f89" },
  ];
  const max = 0.85;
  return (
    <div className="space-y-3">
      {items.map((it) => (
        <div key={it.label}>
          <div className="mb-1 flex items-center justify-between text-[12px]">
            <span className="text-mut">{it.label} {it.tag && <span className="num ml-1 rounded-sm bg-risk-low/15 px-1 text-[9px] uppercase text-risk-low">{it.tag}</span>}</span>
            <span className="num text-ink">{fmt.num(it.m, 3)}</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-border">
            <div className="h-full rounded-full" style={{ width: `${(it.m / max) * 100}%`, background: it.c, transition: "width 800ms cubic-bezier(.2,.7,.2,1)" }} />
          </div>
        </div>
      ))}
      <div className="grid grid-cols-3 gap-2 border-t border-border pt-3 text-center">
        <MiniMetric label="NDCG@1%" v={s.model.pooled_metrics["ndcg@1pct"]} />
        <MiniMetric label="NDCG@5%" v={s.model.pooled_metrics["ndcg@5pct"]} />
        <MiniMetric label="NDCG@10%" v={s.model.pooled_metrics["ndcg@10pct"]} />
      </div>
    </div>
  );
}
function MiniMetric({ label, v }: { label: string; v: number }) {
  return (
    <div>
      <div className="num text-lg text-ink">{fmt.num(v, 3)}</div>
      <div className="num text-[9px] uppercase tracking-wider text-mut2">{label}</div>
    </div>
  );
}

function GlobalShap({ shap }: { shap: ShapGlobal }) {
  const top = shap.features.slice(0, 12);
  const max = Math.max(...top.map((f) => f.mean_abs_shap));
  return (
    <div>
      <div className="mb-3 flex flex-wrap gap-2">
        {shap.by_group.map((g) => (
          <div key={g.group} className="flex items-center gap-1.5 rounded border border-border bg-panel2/40 px-2 py-1">
            <span className="h-2 w-2 rounded-full" style={{ background: groupColor(g.group) }} />
            <span className="text-[11px] text-mut">{g.label}</span>
            <span className="num text-[11px] text-ink">{fmt.num(g.total, 2)}</span>
          </div>
        ))}
      </div>
      <div className="space-y-[5px]">
        {top.map((f) => (
          <div key={f.feature} className="flex items-center gap-2" title={f.why}>
            <span className="w-[42%] shrink-0 truncate text-right text-[12px] text-ink">{f.name}</span>
            <div className="h-[10px] flex-1 overflow-hidden rounded-[2px] bg-border">
              <div className="h-full rounded-[2px]" style={{ width: `${(f.mean_abs_shap / max) * 100}%`, background: groupColor(f.group), transition: "width 700ms" }} />
            </div>
            <span className="num w-[46px] shrink-0 text-right text-[11px] text-mut">{fmt.num(f.mean_abs_shap, 3)}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

function TextPanel({ t }: { t: TextFindings }) {
  const fin = t.financial_only!, both = t.financial_text!;
  const lift = both.auc_mean - fin.auc_mean;
  const fm = t.feature_means!;
  const rows: [string, keyof typeof fm & string][] = [
    ["Fog readability", "ling_fog"], ["Hedging words /1k", "ling_hedging_1k"],
    ["Uncertainty words /1k", "ling_uncertain_1k"],
  ];
  return (
    <div>
      <div className="grid grid-cols-2 gap-3">
        <div className="rounded border border-border bg-panel2/40 p-3">
          <div className="num text-[10px] uppercase tracking-wider text-mut2">financial only</div>
          <div className="num mt-1 text-xl text-ink">{fmt.num(fin.auc_mean, 3)}</div>
          <div className="num text-[10px] text-mut2">±{fmt.num(fin.auc_std, 3)} AUC</div>
        </div>
        <div className="rounded border border-risk-low/25 bg-risk-low/[0.05] p-3">
          <div className="num text-[10px] uppercase tracking-wider text-risk-low/80">+ 10-K MD&amp;A text</div>
          <div className="num mt-1 text-xl text-ink">{fmt.num(both.auc_mean, 3)}</div>
          <div className="num text-[10px] text-risk-low">{lift >= 0 ? "+" : ""}{fmt.num(lift, 3)} lift</div>
        </div>
      </div>
      <p className="mt-3 text-[11px] leading-relaxed text-mut">
        Real 10-Ks for <span className="num text-ink">{t.n_sample}</span> firms ({t.n_fraud} fraud) via SEC EDGAR.
        Lift is small and within noise, but fraud MD&amp;As read measurably differently:
      </p>
      <div className="mt-2 space-y-1">
        {rows.map(([label, key]) => {
          const d = fm[key]; if (!d) return null;
          const worse = d.fraud > d.control;
          return (
            <div key={key} className="flex items-center justify-between text-[11px]">
              <span className="text-mut">{label}</span>
              <span className="num">
                <span className="text-risk-high">{fmt.num(d.fraud, 1)}</span>
                <span className="text-mut2"> vs </span>
                <span className="text-mut">{fmt.num(d.control, 1)}</span>
                <span className="ml-1" style={{ color: worse ? "#ff5b5b" : "#34d399" }}>{worse ? "▲" : "▼"}</span>
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function RiskRibbon() {
  const [ps, setPs] = useState<number[] | null>(null);
  const [total, setTotal] = useState(0);
  useEffect(() => {
    api.leaderboard(400, 0, true).then((d) => setPs(d.rows.map((r) => r.pct_rank))).catch(() => {});
    api.summary().then((s) => setTotal(s.n_leaderboard)).catch(() => {});
  }, []);
  const guides = [{ p: 0.01, label: "1%" }, { p: 0.05, label: "5%" }, { p: 0.1, label: "10%" }];
  const inTop10 = ps ? ps.filter((p) => p <= 0.1).length : 0;
  const pctTop10 = ps && ps.length ? Math.round((inTop10 / ps.length) * 100) : 40;
  const totalLabel = total ? fmt.int(total) : "35,166";
  return (
    <div>
      <div className="mb-2.5 flex items-end justify-between gap-4">
        <div>
          <div className="num text-[10px] uppercase tracking-[0.18em] text-mut2">where the confirmed frauds land in the ranking</div>
          <div className="mt-1 text-[13px] text-mut">
            <span className="num text-risk-high">261</span> real SEC frauds spread across{" "}
            <span className="num text-ink">{totalLabel}</span> firm-years, ranked most&#8209;to&#8209;least suspicious
          </div>
        </div>
        <div className="hidden shrink-0 text-right sm:block">
          <div className="num text-[24px] leading-none text-accent">{pctTop10}%</div>
          <div className="num text-[9px] uppercase tracking-wider text-mut2">of frauds in the top 10%</div>
        </div>
      </div>

      <div className="relative h-16 w-full overflow-hidden rounded-md border border-border bg-gradient-to-r from-risk-high/[0.13] via-risk-med/[0.04] to-transparent">
        {guides.map((g) => (
          <div key={g.label} className="absolute top-0 h-full border-l border-dashed border-ink/10" style={{ left: `${g.p * 100}%` }}>
            <span className="num absolute top-0.5 left-1 text-[9px] text-mut2">{g.label}</span>
          </div>
        ))}
        {ps
          ? ps.map((p, i) => (
              <span key={i} className="absolute top-2.5 bottom-2.5 w-[1.5px] rounded-full bg-risk-high"
                style={{ left: `${Math.min(p * 100, 99.7)}%`, opacity: 0.5, boxShadow: "0 0 5px rgba(255,91,91,0.55)" }} />
            ))
          : <div className="skeleton absolute inset-2 rounded" />}
      </div>

      <div className="mt-1.5 flex justify-between">
        <span className="num text-[10px] text-mut2">&larr; rank #1 &middot; highest risk</span>
        <span className="num text-[10px] text-mut2">lowest risk &middot; rank #{totalLabel} &rarr;</span>
      </div>

      <p className="mt-3 max-w-[860px] text-[12px] leading-relaxed text-mut">
        A model with no skill would scatter these ticks evenly. Instead they pile up on the left:{" "}
        <span className="text-ink">{pctTop10}% of all frauds sit in the top 10%</span> of the list — a ~4&times; concentration
        over chance. That clustering is exactly what <span className="num text-accent">NDCG@k</span> rewards, and why an
        auditor working the list top&#8209;down finds real frauds fast.
      </p>
    </div>
  );
}

function GapDiagram() {
  const yrs = [
    { y: "…T−3", t: "train", }, { y: "T−2", t: "train" },
    { y: "T−1", t: "gap" }, { y: "T", t: "test" },
  ];
  const col: Record<string, string> = { train: "#7aa2f7", gap: "#f5a623", test: "#34d399" };
  return (
    <div className="flex items-end gap-1.5">
      {yrs.map((x) => (
        <div key={x.y} className="flex flex-col items-center">
          <div className="h-10 w-12 rounded-t border-x border-t"
            style={{ borderColor: `${col[x.t]}55`, background: `${col[x.t]}18` }} />
          <div className="num mt-1 text-[10px] text-mut">{x.y}</div>
          <div className="num text-[9px] uppercase tracking-wider" style={{ color: col[x.t] }}>{x.t}</div>
        </div>
      ))}
    </div>
  );
}
