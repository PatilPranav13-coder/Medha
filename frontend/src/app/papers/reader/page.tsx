import { Suspense } from "react";
import Reader from "./reader-client";

export default function ReaderPage() {
  return <Suspense fallback={<main style={{ padding: "3rem" }}>Opening source…</main>}><Reader /></Suspense>;
}
