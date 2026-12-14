# Scientific source discovery

Medha lists bibliographic records and links to their sources. A listing identifies a publication. It cannot establish peer review, the validity of a finding, or what the full text says. Review the original before relying on any scientific claim.

## Using the workspace

- In **Papers**, search for a title, topic or DOI. Crossref is the default catalogue. OpenAlex and Semantic Scholar depend on the existing deployment settings. **Include PubMed** applies to one submission. Checking it adds PubMed to the other enabled providers. The checkbox resets after submission. Provider status distinguishes a completed search, a disabled provider and an unavailable service.
- In **Research**, set **Web sources** to **Auto** or **Always** and ask “Find PubMed papers on wearable pressure sensors”. The explicit catalogue request uses PubMed alone. With web sources off, the service makes no public request. A disabled, busy or unavailable catalogue produces a notice. Medha does not substitute another index. The same rule applies to an owner-confirmed Intelligence task.
- Use a short public topic. Medha rejects common private record phrases and credential patterns. Detection is incomplete. Leave out personal data, project secrets and unpublished measurements.
- Open a source to review its original catalogue record. Saving a paper preserves a project snapshot. The RIS export includes known publication precision, retrieval date and any classified type. Saving again does not overwrite an earlier snapshot. Check the current catalogue for corrections and retractions.

## Operator settings

PubMed is off by default. For an authorized deployment, configure the following settings in the existing backend environment and restart it. Replace the example contact with a monitored operator mailbox.

```dotenv
MEDHA_PUBMED_ENABLED=true
MEDHA_PUBMED_EMAIL=operator@example.org
```

The service checks the contact format on startup. It sends the contact, the tool name `medha` and search terms to NCBI. The second request fetches summaries for at most 20 matching identifiers in one batch. Neither request includes chat history, workspace uploads or credentials from the other catalogues. The operator contact is independent of the signed-in person's email.

Review the [NCBI usage guidelines and registration instructions](https://www.ncbi.nlm.nih.gov/books/NBK25497/) and [E-utilities request parameters](https://www.ncbi.nlm.nih.gov/books/NBK25499/) before activation. Arrange the required tool and contact registration. See also the [NCBI policy and disclaimer](https://www.ncbi.nlm.nih.gov/home/about/policies/). The keyless integration is designed for **one process controlling the outbound IP**. Only one lookup can be in flight. The process waits at least 350 ms between requests, including after a failure. Disable the integration when sharing that IP with other clients unless a shared quota is enforced.

A PubMed lookup has a 6.5-second wall limit, including the wait. Both POSTs require uncompressed JSON from the fixed E-utilities endpoint, cap each response at 512 KiB and reject redirects. The existing metadata GET providers share a 1 MiB per-response limit and seven-second timeout. The agent tool retains its three GET destinations. A chat request also has its existing 12-second budget. Cancellation closes the response and releases the catalogue slot.

## Evidence and limitations

- Publication dates can be a year, a year and month, or a complete date. Invalid calendar dates are discarded. Medha never fills in an unknown month or day for display. Sources that disagree about publication dates get a visible conflict label. Online and print dates can differ legitimately.
- Explicit provider labels identify preprints, reviews, commentary, selected original study types and known withdrawals. A generic journal article has an unconfirmed type. A retraction takes precedence when merging records. Conflicting types and known withdrawals remain reviewable in Papers and stay out of Research chat. Coverage depends on the records supplied by each service.
- DOI matches can combine provider links. An abstract excerpt links back to the provider that supplied it. PubMed ESummary supplies catalogue metadata here. A PubMed-only answer quotes matching titles and lists the corresponding source numbers. Metadata and saved snapshots are untrusted, and a saved copy can be edited by its owner.
- The ingestion path uses [Crossref metadata](https://www.crossref.org/documentation/retrieve-metadata/rest-api/), [OpenAlex work attributes](https://help.openalex.org/data/works/attributes/) and [Semantic Scholar fields](https://api.semanticscholar.org/api-docs/). A syntactically valid link or date cannot establish factual accuracy.

## Verification

From the repository root with the existing backend development environment, run the offline suites.

```sh
python -m pytest backend/tests/test_pubmed.py backend/tests/test_scientific_sources.py backend/tests/test_papers.py backend/tests/test_grounded_chat.py backend/tests/test_agent_tools_builtins.py
cd frontend
npm test
```

The automated checks use synthetic provider responses. For the staging review, repeat the two public searches above, check the title, identifier, publication type and date against the catalogue and inspect the saved source after reload. Record discrepancies and provider availability separately from citation syntax. The [research evaluation](../evals/research_search/README.md) covers the broader search panel. A fixture run cannot clear the staging or real-model gates.
