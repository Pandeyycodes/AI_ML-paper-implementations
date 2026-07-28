// Typed client for the LedgerGuard FastAPI backend (proxied via /api/*).

export type Metrics = {
  auc: number; n: number; n_fraud: number;
  "ndcg@1pct": number; "ndcg@5pct": number; "ndcg@10pct": number;
  "prec@1pct": number; "prec@5pct": number;
};

export type Summary = {
  dataset: {
    n_rows: number; n_firms: number; fyear_min: number; fyear_max: number;
    n_fraud: number; base_rate_pct: number; n_aaer: number;
  };
  model: { name: string; n_features: number; test_years: number[]; pooled_metrics: Metrics };
  baseline: Metrics | null;
  ratio_baseline: Metrics | null;
  n_leaderboard: number; n_leaderboard_fraud: number;
};

export type Feature = {
  feature: string; name: string; group: string;
  value: number; shap: number; why: string;
};

export type BoardRow = {
  rank: number; gvkey: number; fyear: number; score: number;
  misstate: number; p_aaer: number | null; pct_rank: number;
  top3: string[]; sale: number; ni: number; at: number;
};

export type SparkPoint = { fyear: number; value: number | null };

export type AAERCase = {
  gvkey: number; fyear: number; p_aaer: number; rank: number;
  percentile: number; score: number; company_name?: string | null;
  respondents?: string | null;
  top_features: Feature[]; raw: Record<string, number>;
};

export type FirmDetail = {
  gvkey: number; fyear: number; score: number; base_value: number;
  misstate: number; p_aaer: number | null; out_of_sample: boolean;
  rank: number | null; pct_rank: number | null; percentile: number | null;
  top_features: Feature[]; sparklines: Record<string, SparkPoint[]>;
  aaer_case: AAERCase | null; raw: Record<string, number | null>;
};

export type ShapGlobal = {
  features: { feature: string; name: string; group: string; group_label: string; mean_abs_shap: number; why: string }[];
  by_group: { group: string; label: string; total: number }[];
  base_value: number;
};

export type TextFindings = {
  available: boolean;
  n_sample?: number; n_fraud?: number;
  financial_only?: { auc_mean: number; auc_std: number; ndcg5_mean: number };
  financial_text?: { auc_mean: number; auc_std: number; ndcg5_mean: number };
  feature_means?: Record<string, { fraud: number; control: number }>;
};

async function j<T>(url: string): Promise<T> {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(`${url} -> ${r.status}`);
  return r.json();
}

export const api = {
  summary: () => j<Summary>("/api/summary"),
  leaderboard: (limit = 150, offset = 0, onlyFraud = false) =>
    j<{ total: number; rows: BoardRow[] }>(
      `/api/leaderboard?limit=${limit}&offset=${offset}&only_fraud=${onlyFraud}`),
  firm: (gvkey: number, fyear: number) => j<FirmDetail>(`/api/firm/${gvkey}/${fyear}`),
  search: (q: string) => j<{ results: { gvkey: number; years: number[]; ever_fraud: number }[] }>(
    `/api/search?q=${encodeURIComponent(q)}`),
  shapGlobal: () => j<ShapGlobal>("/api/shap/global"),
  cases: () => j<{ cases: AAERCase[] }>("/api/cases"),
  textFindings: () => j<TextFindings>("/api/text-findings"),
};

// ---- formatting helpers ----
export const fmt = {
  num(v: number | null | undefined, d = 2): string {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
  },
  int(v: number | null | undefined): string {
    if (v === null || v === undefined || Number.isNaN(v)) return "—";
    return Math.round(v).toLocaleString("en-US");
  },
  money(v: number | null | undefined): string {
    if (v === null || v === undefined) return "—";
    const a = Math.abs(v);
    if (a >= 1000) return `${(v / 1000).toFixed(1)}B`;
    return `${v.toFixed(0)}M`;
  },
  pct(v: number | null | undefined, d = 1): string {
    if (v === null || v === undefined) return "—";
    return `${(v * 100).toFixed(d)}%`;
  },
};

export function riskLevel(score: number): "high" | "med" | "low" {
  if (score >= 0.5) return "high";
  if (score >= 0.15) return "med";
  return "low";
}
export const riskColor: Record<string, string> = {
  high: "#ff5b5b", med: "#f5a623", low: "#34d399",
};
