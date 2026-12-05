type SourceNumber = { n?: number };
export function citationParts(text: string, messageId: string, sources: SourceNumber[]): { value: string; href?: string }[];
export function remarkCitations(options: { messageId: string; sources: SourceNumber[] }): (tree: unknown) => void;
