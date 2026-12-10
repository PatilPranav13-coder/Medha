import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  poweredByHeader: false,
  devIndicators: false,
  output: process.env.MEDHA_STANDALONE === "true" ? "standalone" : undefined,
  async rewrites() {
    const upstream = process.env.MEDHA_INTERNAL_API_URL;
    if (!upstream) return [];
    const base = new URL(upstream);
    if (!["http:", "https:"].includes(base.protocol) || base.username || base.password) {
      throw new Error("MEDHA_INTERNAL_API_URL must be an HTTP(S) service origin.");
    }
    return [{ source: "/api/:path*", destination: base.origin + "/api/:path*" }];
  },
};

export default nextConfig;
