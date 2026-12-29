export type ReaderLocation = {
  project: string;
  document: string;
  page: number;
  chunk: number | null;
  sha256: string | null;
};

export type PassageSnapshot = {
  project_id?: string;
  document_id: string;
  page: number | null;
  chunk: number;
  passage: string;
  passage_sha256?: string | null;
  citation_path?: string;
};

type PagePreview = {
  project_id?: string;
  document: { id: string; project_id?: string; extension?: string };
  page: number;
  total_pages?: number;
  preview_method?: string;
};

export function readerLocation(params: Pick<URLSearchParams, "get" | "getAll" | "keys">): ReaderLocation | null;
export function documentPath(target: ReaderLocation): string;
export function withPassageHash(readerPath?: string, sha256?: string | null, citationUrl?: string): string | null;
export function linkPassages<T extends PassageSnapshot>(
  project: string, passages: T[], expectedDocument?: string
): Promise<(Omit<T, "reader_path"> & { reader_path: string | null })[]>;
export function verifyReaderPassage(
  target: ReaderLocation, preview: PagePreview, cited: PassageSnapshot | null
): Promise<string | null>;
export function loadReaderPage<T extends PagePreview>(
  target: ReaderLocation, request: <R>(path: string, init?: RequestInit) => Promise<R>, signal: AbortSignal
): Promise<{ preview: T; passage: string | null }>;
