import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Medha — Technical Intelligence Workspace",
  description: "A focused workspace for coding, research, architecture, and engineering.",
  applicationName: "Medha",
  icons: { icon: [{ url: "/medha-favicon.png", sizes: "32x32", type: "image/png" }, { url: "/medha-logo.webp", sizes: "192x192", type: "image/webp" }], apple: [{ url: "/medha-logo.webp", sizes: "192x192", type: "image/webp" }] },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>{children}</body>
    </html>
  );
}
