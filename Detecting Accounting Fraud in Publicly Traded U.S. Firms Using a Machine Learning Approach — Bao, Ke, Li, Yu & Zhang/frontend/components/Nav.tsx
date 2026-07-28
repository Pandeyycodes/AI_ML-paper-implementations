"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";

const LINKS = [
  { href: "/", label: "Overview" },
  { href: "/leaderboard", label: "Risk Leaderboard" },
  { href: "/cases", label: "Case Studies" },
];

export function Nav() {
  const path = usePathname();
  const router = useRouter();
  const [q, setQ] = useState("");
  const [res, setRes] = useState<{ gvkey: number; years: number[]; ever_fraud: number }[]>([]);
  const [open, setOpen] = useState(false);
  const box = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!q.trim()) { setRes([]); return; }
    const t = setTimeout(async () => {
      try { setRes((await api.search(q)).results); setOpen(true); } catch { /* ignore */ }
    }, 160);
    return () => clearTimeout(t);
  }, [q]);

  useEffect(() => {
    const h = (e: MouseEvent) => { if (box.current && !box.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, []);

  function go(gvkey: number, year: number) {
    setOpen(false); setQ("");
    router.push(`/firm/${gvkey}/${year}`);
  }

  return (
    <header className="sticky top-0 z-30 border-b border-border bg-bg/85 backdrop-blur-md">
      <div className="mx-auto flex max-w-[1240px] items-center gap-6 px-6 py-3">
        <Link href="/" className="group flex items-center gap-2.5">
          <span className="inline-block h-3.5 w-3.5 rotate-45 border-[1.5px] border-accent bg-accent/15 transition group-hover:bg-accent/40" />
          <span className="serif text-[19px] font-semibold tracking-tight text-ink">
            Ledger<span className="text-accent">Guard</span>
          </span>
          <span className="num ml-1 hidden text-[10px] uppercase tracking-[0.2em] text-mut2 sm:inline">audit intelligence</span>
        </Link>

        <nav className="ml-2 hidden items-center gap-1 md:flex">
          {LINKS.map((l) => {
            const active = l.href === "/" ? path === "/" : path.startsWith(l.href);
            return (
              <Link key={l.href} href={l.href}
                className={`rounded px-3 py-1.5 text-[13px] transition ${active ? "bg-panel2 text-ink" : "text-mut hover:text-ink"}`}>
                {l.label}
              </Link>
            );
          })}
        </nav>

        <div ref={box} className="relative ml-auto w-[280px]">
          <div className="flex items-center gap-2 rounded border border-border bg-panel px-3 py-1.5 focus-within:border-borderlt">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" className="text-mut2">
              <circle cx="11" cy="11" r="7" stroke="currentColor" strokeWidth="2" />
              <path d="m20 20-3-3" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
            </svg>
            <input
              value={q} onChange={(e) => setQ(e.target.value)} onFocus={() => res.length && setOpen(true)}
              placeholder="Search firm by gvkey…"
              className="num w-full bg-transparent text-[13px] text-ink placeholder:text-mut2 focus:outline-none" />
          </div>
          {open && res.length > 0 && (
            <div className="absolute right-0 top-[42px] z-40 max-h-[320px] w-[320px] overflow-auto rounded border border-borderlt bg-panel2 shadow-2xl">
              {res.map((r) => (
                <button key={r.gvkey} onClick={() => go(r.gvkey, r.years[r.years.length - 1])}
                  className="flex w-full items-center justify-between border-b border-border px-3 py-2 text-left last:border-0 hover:bg-panel">
                  <span className="num text-[13px] text-ink">gvkey {r.gvkey}</span>
                  <span className="flex items-center gap-2">
                    {r.ever_fraud === 1 && <span className="num rounded-sm bg-risk-high/15 px-1.5 py-0.5 text-[10px] text-risk-high">AAER</span>}
                    <span className="num text-[11px] text-mut2">{r.years.length} yrs</span>
                  </span>
                </button>
              ))}
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
