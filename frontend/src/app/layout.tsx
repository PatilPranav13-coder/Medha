import type { Metadata, Viewport } from "next";
import "./globals.css";
import "./signin.css";
import "./responsive.css";
import "./chat-files.css";
import "./chat-tools.css";

export const viewport: Viewport = { width: "device-width", initialScale: 1, viewportFit: "cover", interactiveWidget: "resizes-content" };

export const metadata: Metadata = {
  title: "Nivaru — Technical Intelligence Workspace",
  description: "A focused workspace for coding, research, architecture, and engineering.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning>
      <body>{children}</body>
    </html>
  );
}
