"use client";
import { useEffect, useMemo, useState } from "react";
import { useRouter } from "next/navigation";
import { api, BoardRow, fmt, riskColor, riskLevel } from "@/lib/api";
import { Panel, Tag, Skeleton } from "@/components/ui";

type SortKey = "rank" | "score" | "fyear" | "sale";

export default function LeaderboardPage() {
  const router = useRouter();
  const [rows, setRows] = useState<BoardRow[]>([]);
  const [total, setTotal] = useState(0);
  const [limit, setLimit] = useState(200);
  const [onlyFraud, setOnlyFraud] = useState(false);
  const [loading, setLoading] = useState(true);
  const [sort, setSort] = useState<SortKey>("rank");
  const [asc, setAsc] = useState(true);

  useEffect(() => {
    setLoading(true);
    api.leaderboard(limit, 0, onlyFraud)
      .then((r) => { setRows(r.rows); setTotal(r.total); setLoading(false); })
      .catch(() => setLoading(false));
  }, [limit, onlyFraud]);

  const sorted = useMemo(() => {
    const s = [...rows].sort((a, b) => {
      const va = a[sort], vb = b[sort];
      return (va < vb ? -1 : va > vb ? 1 : 0) * (asc ? 1 : -1);
    });
    return s;
  }, [rows, sort, asc]);

  const fraudInView = rows.filter((r) => r.misstate === 1).length;

  function clickSort(k: SortKey) {
    if (k === sort) setAsc(!asc); else { setSort(k); setAsc(k === "rank"); }
  }

  return (
    <div className="animate-fadeup">
      <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="serif text-3xl font-semibold text-ink">Risk Leaderboard</h1>
          <p className="mt-1 max-w-[640px] text-[13px] text-mut">
            All <span className="num text-ink">35,166</span> firm-years from the out-of-sample 2003–2008 test window,
            ranked by model risk. Confirmed AAER frauds are marked — how many sit near the top is exactly what
            <span className="text-ink"> NDCG@k</span> measures.
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button onClick={() => setOnlyFraud(!onlyFraud)}
            className={`num rounded border px-3 py-1.5 text-[12px] transition ${onlyFraud ? "border-risk-high/40 bg-risk-high/10 text-risk-high" : "border-border text-mut hover:text-ink"}`}>
            {onlyFraud ? "showing frauds only" : "show all firms"}
          </button>
          <select value={limit} onChange={(e) => setLimit(Number(e.target.value))}
            className="num rounded border border-border bg-panel px-2 py-1.5 text-[12px] text-ink">
            {[100, 200, 500].map((n) => <option key={n} value={n}>top {n}</option>)}
          </select>
        </div>
      </div>

      {/* NDCG strip: fraud positions within the shown ranking */}
      <RankStrip rows={rows} total={total} onlyFraud={onlyFraud} fraudInView={fraudInView} />

      <Panel className="mt-4 !p-0 overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full min-w-[880px] border-collapse text-[13px]">
            <thead>
              <tr className="border-b border-border text-left">
                <Th w="70px" onClick={() => clickSort("rank")} active={sort === "rank"} asc={asc}>Rank</Th>
                <Th w="110px">Firm</Th>
                <Th w="70px" onClick={() => clickSort("fyear")} active={sort === "fyear"} asc={asc}>FY</Th>
                <Th w="150px" onClick={() => clickSort("score")} active={sort === "score"} asc={asc}>Risk score</Th>
                <Th w="90px">Status</Th>
                <Th w="90px" onClick={() => clickSort("sale")} active={sort === "sale"} asc={asc} right>Sales</Th>
                <Th w="90px" right>Net inc.</Th>
                <Th>Top risk drivers</Th>
              </tr>
            </thead>
            <tbody>
              {loading
                ? Array.from({ length: 14 }).map((_, i) => (
                  <tr key={i} className="border-b border-border"><td colSpan={8} className="px-4 py-2.5"><Skeleton className="h-5 w-full" /></td></tr>))
                : sorted.map((r) => <Row key={`${r.gvkey}-${r.fyear}`} r={r} onClick={() => router.push(`/firm/${r.gvkey}/${r.fyear}`)} />)}
            </tbody>
          </table>
        </div>
      </Panel>
      {!loading && (
        <div className="mt-3 flex justify-between text-[11px] text-mut2">
          <span className="num">{sorted.length} rows shown · {fraudInView} confirmed frauds in view</span>
          <span className="num">{fmt.int(total)} total firm-years in test window</span>
        </div>
      )}
    </div>
  );
}

function Row({ r, onClick }: { r: BoardRow; onClick: () => void }) {
  const level = riskLevel(r.score);
  const color = riskColor[level];
  const fraud = r.misstate === 1;
  return (
    <tr onClick={onClick}
      className={`group cursor-pointer border-b border-border/70 transition hover:bg-panel2 ${fraud ? "bg-risk-high/[0.04]" : ""}`}>
      <td className="num px-4 py-2.5 text-mut">
        <span className="text-mut2">#</span><span className="text-ink">{r.rank}</span>
      </td>
      <td className="num px-3 py-2.5 text-ink group-hover:text-accent">{r.gvkey}</td>
      <td className="num px-3 py-2.5 text-mut">{r.fyear}</td>
      <td className="px-3 py-2.5">
        <div className="flex items-center gap-2">
          <div className="h-1.5 w-16 overflow-hidden rounded-full bg-border">
            <div className="h-full rounded-full" style={{ width: `${Math.min(100, r.score * 100)}%`, background: color }} />
          </div>
          <span className="num text-[12px]" style={{ color }}>{(r.score * 100).toFixed(1)}</span>
        </div>
      </td>
      <td className="px-3 py-2.5">
        {fraud ? <Tag color="#ff5b5b">AAER #{r.p_aaer}</Tag> : <span className="num text-[11px] text-mut2">clean</span>}
      </td>
      <td className="num px-3 py-2.5 text-right text-mut">{fmt.money(r.sale)}</td>
      <td className="num px-3 py-2.5 text-right" style={{ color: r.ni < 0 ? "#ff5b5b" : "#9aa2ad" }}>{fmt.money(r.ni)}</td>
      <td className="px-3 py-2.5">
        <div className="flex flex-wrap gap-1">
          {r.top3.map((t) => <span key={t} className="rounded-sm border border-border bg-panel px-1.5 py-0.5 text-[10px] text-mut">{t}</span>)}
        </div>
      </td>
    </tr>
  );
}

function Th({ children, w, onClick, active, asc, right }:
  { children?: React.ReactNode; w?: string; onClick?: () => void; active?: boolean; asc?: boolean; right?: boolean }) {
  return (
    <th style={{ width: w }}
      className={`num select-none px-3 py-2.5 text-[10px] font-medium uppercase tracking-[0.14em] ${right ? "text-right" : "text-left"} ${onClick ? "cursor-pointer hover:text-ink" : ""} ${active ? "text-accent" : "text-mut2"}`}
      onClick={onClick}>
      {children}{active ? (asc ? " ▲" : " ▼") : ""}
    </th>
  );
}

// Horizontal strip: each shown firm is a tick along the ranking; frauds glow red.
function RankStrip({ rows, total, onlyFraud, fraudInView }:
  { rows: BoardRow[]; total: number; onlyFraud: boolean; fraudInView: number }) {
  if (onlyFraud || rows.length === 0) return null;
  const n = rows.length;
  return (
    <Panel label={`Ranking quality — where the ${fraudInView} confirmed frauds land in the top ${n}`}>
      <div className="relative h-9 w-full overflow-hidden rounded bg-panel2">
        {rows.map((r, i) => (
          r.misstate === 1 ? (
            <div key={i} className="absolute top-0 h-full w-[2px] bg-risk-high"
              style={{ left: `${(i / n) * 100}%`, boxShadow: "0 0 6px #ff5b5b" }}
              title={`rank ${r.rank}: fraud (AAER #${r.p_aaer})`} />
          ) : null
        ))}
      </div>
      <div className="mt-1.5 flex justify-between text-[10px] text-mut2">
        <span className="num">rank #1 (highest risk)</span>
        <span className="num">← frauds clustered left = better ranking (higher NDCG@k)</span>
        <span className="num">rank #{n} of {fmt.int(total)}</span>
      </div>
    </Panel>
  );
}
