/** Shared by catalogue results, saved references and the chat source cards. */
const providers = {
  crossref: "Crossref",
  openalex: "OpenAlex",
  semantic_scholar: "Semantic Scholar",
  pubmed: "PubMed",
  arxiv: "arXiv",
};
const kinds = {
  original: "Original research",
  review: "Review",
  commentary: "Commentary",
  preprint: "Preprint",
  withdrawn: "Retraction or withdrawal",
  conflicting: "Publication types disagree",
  unknown: "Type unconfirmed",
};
export type Provider = keyof typeof providers;
export type PublicationType = keyof typeof kinds;
export type Publication = {
  publication_type?: PublicationType;
  publication_date_conflict?: boolean;
  published?: string;
  year?: number | string | null;
  retrieved_at?: string | null;
};

export function providerName(provider?: Provider): string {
  return provider && Object.hasOwn(providers, provider) ? providers[provider] : "Catalogue";
}

export function publicationKind(type?: PublicationType): string {
  return type && Object.hasOwn(kinds, type) ? kinds[type] : kinds.unknown;
}

function validDate(value: string): boolean {
  if (!/^[1-9]\d{3}(-\d{2}(-\d{2})?)?$/.test(value)) return false;
  // Fill missing components only for validation. A year is never displayed as January 1.
  const [year, month = "01", day = "01"] = value.split("-");
  const full = [year, month, day].join("-");
  const date = new Date(full);
  return Number.isFinite(date.getTime()) && date.toISOString().slice(0, 10) === full;
}

export function publicationDates(record: Publication): string {
  const year = String(record.year ?? "");
  const published = record.published && validDate(record.published) ? record.published
    : /^[1-9]\d{3}$/.test(year) ? year : "";
  const label = record.publication_date_conflict ? "Publication dates disagree"
    : published ? `Published ${published}` : "Publication date unknown";
  // Retrieval is a UTC snapshot. Locale conversion can change the day near midnight.
  const retrieved = record.retrieved_at?.slice(0, 10);
  return retrieved && retrieved.length === 10 && validDate(retrieved)
    ? `${label} · Retrieved ${retrieved}` : label;
}

export function catalogueLink(url: string, provider?: Provider, externalId?: string): string | null {
  // Old saved records may predate source validation. Never trust a provider name as a URL.
  if (typeof url !== "string" || !/^https:\/\//.test(url) || /[\s\\]/.test(url)) return null;
  if (provider === "pubmed") {
    const match = /^https:\/\/pubmed\.ncbi\.nlm\.nih\.gov\/([1-9]\d*)\/$/.exec(url);
    if (!match || (externalId !== undefined && match[1] !== externalId)) return null;
  }
  try {
    const link = new URL(url);
    return link.username || link.password ? null : link.href;
  } catch {
    return null;
  }
}

export function catalogueRequest(query: string, includePubMed = false) {
  // Omit optional fields unless the user requested this provider for this search.
  return { query: query.trim(), ...(includePubMed ? { pubmed: true } : {}) };
}
