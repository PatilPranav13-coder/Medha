import Image from "next/image";

/** A static brand mark unless the corresponding response is actively streaming. */
export function MedhaLogo({ generating = false, className = "" }: { generating?: boolean; className?: string }) {
  return <span className={`medha-logo ${className}`} data-generating={generating} aria-hidden="true"><Image src="/medha-logo.webp" alt="" width={192} height={192} unoptimized /></span>;
}
