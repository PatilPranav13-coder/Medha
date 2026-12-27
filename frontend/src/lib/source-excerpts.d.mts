import type { Source } from "./api";

export function sourceExcerpts(source: Source): { start: number; text: string }[];
