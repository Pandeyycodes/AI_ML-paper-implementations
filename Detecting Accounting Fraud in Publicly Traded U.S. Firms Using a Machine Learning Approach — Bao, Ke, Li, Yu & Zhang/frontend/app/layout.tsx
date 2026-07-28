import "./globals.css";
import type { Metadata } from "next";
import { Nav } from "@/components/Nav";

export const metadata: Metadata = {
  title: "LedgerGuard — Accounting Fraud Detection",
  description: "Machine-learning detection of accounting fraud in US public firms (Bao et al. 2020, extended).",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <div className="relative z-10 min-h-screen">
          <Nav />
          <main className="mx-auto max-w-[1240px] px-6 pb-24 pt-6">{children}</main>
          <footer className="mx-auto max-w-[1240px] px-6 pb-10 pt-4 text-xs text-mut2">
            <div className="border-t border-border pt-4 flex flex-wrap justify-between gap-2">
              <span>LedgerGuard · replication + extension of Bao, Ke, Li, Yu & Zhang (2020, <span className="italic">Journal of Accounting Research</span>)</span>
              <span className="num">146,045 firm-years · 1990–2014 · 964 fraud cases · 0.66% base rate</span>
            </div>
          </footer>
        </div>
      </body>
    </html>
  );
}
