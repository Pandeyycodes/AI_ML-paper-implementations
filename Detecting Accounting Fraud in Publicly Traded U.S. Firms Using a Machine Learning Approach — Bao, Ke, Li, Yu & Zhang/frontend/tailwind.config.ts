import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        bg: "#08090b",
        panel: "#0f1114",
        panel2: "#14171c",
        border: "#20242b",
        borderlt: "#2b313a",
        ink: "#e8eaed",
        mut: "#9aa2ad",
        mut2: "#646b76",
        accent: "#f5a623",
        accentdim: "#8a6320",
        // risk levels ONLY
        risk: {
          high: "#ff5b5b",
          med: "#f5a623",
          low: "#34d399",
        },
      },
      fontFamily: {
        mono: ["var(--font-mono)", "ui-monospace", "SFMono-Regular", "Menlo", "monospace"],
        serif: ["var(--font-serif)", "Georgia", "'Iowan Old Style'", "'Times New Roman'", "serif"],
        sans: ["var(--font-sans)", "ui-sans-serif", "system-ui", "-apple-system", "sans-serif"],
      },
      keyframes: {
        shimmer: { "100%": { transform: "translateX(100%)" } },
        fadeup: { "0%": { opacity: "0", transform: "translateY(6px)" }, "100%": { opacity: "1", transform: "translateY(0)" } },
      },
      animation: {
        shimmer: "shimmer 1.4s infinite",
        fadeup: "fadeup 0.35s ease-out both",
      },
    },
  },
  plugins: [],
};
export default config;
