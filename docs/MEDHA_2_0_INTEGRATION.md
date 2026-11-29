> Historical branch document. The unified entry point and current status are in [WORKSPACE_SETUP.md](WORKSPACE_SETUP.md) and [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

# Medha 2.0 integration

The application foundation is [PR #4](https://github.com/PatilPranav13-coder/Medha/pull/4),
the existing Next.js and FastAPI workspace with PostgreSQL/pgvector and a configurable
model gateway. Integrate on `medha-2.0`; this does not merge the PR into `main` or
replace the separate launch branch. The root HTML prototype remains a reference.

- **Research Lab:** Paper Finder is the first vertical slice. Open it from the workspace sidebar or `/papers` after signing in. Search Crossref and optionally OpenAlex and Semantic Scholar, review the provider records, then save results to a project and export an RIS bibliography. Search uploaded files in the same view for matching excerpts with real PDF page numbers.
- **Model Lab:** [PR #3](https://github.com/PatilPranav13-coder/Medha/pull/3) remains separate from the web backend. The subsequent [native 1B training track](https://github.com/PatilPranav13-coder/Medha/tree/feat/medha-1b-from-scratch) and [1T research design](https://github.com/PatilPranav13-coder/Medha/tree/feat/medha-1t-from-scratch) are preserved on their own branches. No pretrained weights are adopted or loaded by this work.
- **Engineering Lab:** Defer simulation infrastructure. [PR #5](https://github.com/PatilPranav13-coder/Medha/pull/5) is preserved but not integrated wholesale.

## Research delivery status

Paper Finder uses fixed scholarly API endpoints and does not download or interpret
paper full text. Only an explicitly submitted search query goes to enabled providers.
The UI distinguishes unavailable providers from no matches. Duplicate DOI records
share a result with links to each provider. Without a shared identifier, matching is
conservative and different DOIs are not merged. Saved collections store bibliographic
snapshots inside the owning project; the database enforces duplicate-key uniqueness.
A saved record or provider abstract is not verified evidence and is not training data.

Crossref is enabled by default. Enable OpenAlex via `MEDHA_OPENALEX_ENABLED=true`,
with an optional operator-supplied key. Semantic Scholar is enabled only with an
operator-supplied key. See [Crossref REST API](https://www.crossref.org/documentation/retrieve-metadata/rest-api/),
[OpenAlex authentication](https://help.openalex.org/api/authentication/), and
[Semantic Scholar Academic Graph](https://api.semanticscholar.org/api-docs).
Provider limits and configured credentials govern live availability.

Private evidence lookup is local lexical search over stored project passages. It
does not send the query or PDF to academic providers and does not generate an
answer. New digital PDFs preserve original page numbers, including blank pages.
Older uploads have unknown page numbers and can be re-uploaded to index them.
The current search bounds large projects, does not provide OCR, and does not
store, serve, or link to the original PDF file.

The browser UI needs the existing backend and an account. Paper Finder itself
does not require a model or GPU. The branch adds backend test, PostgreSQL migration,
and frontend lint/build jobs. Full Compose deployment, evaluation on a real model,
and production security review are release gates, not implied by passing fixture tests.

## Next milestone

The next vertical slice is a paper reader with private original-file storage,
page deep links, and hybrid retrieval. Then add evidence-linked comparison and
cited report generation with an abstention path and a human-checked benchmark.
Research files uploaded for analysis stay out of model training by default. Keep the
initial product in one region and gate public deployment separately.

The integration also upgrades Next.js to 16.4.6, past the fixes in the upstream
[16.4.5 security release](https://github.com/vercel/next.js/releases/tag/v16.4.5).

## Phase 1 follow-up: saved searches and evidence comparison

A project can save an explicitly submitted scholarly search. A saved search only
loads its text back into the form; it does not automatically contact outside
providers. Within the same project, compare two to five uploaded files by
shared terms. Each file has its own result, including an explicit no-match
state, rather than an AI-generated consensus. Private citation links reopen the
exact stored passage with its source filename and PDF page number when known.
A text export preserves the selected query, method, excerpts, and citation URLs.
Those URLs require access to the original Medha project; there is no public
sharing permission or standalone original-PDF copy in the export.

Lexical matching accepts Unicode terms with combining marks, verified with
Marathi text. This is distinct from PDF extraction: some PDFs lose glyphs
during extraction and scans still need OCR. Comparison is not yet semantic
retrieval, live paper fetching, automated scientific synthesis, or verification
that a claim is true. Secure original-file storage with page links, stronger
retrieval, and human-reviewed synthesis remain separate work.
