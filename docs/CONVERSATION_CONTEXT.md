# Conversation context

## Review an answer

Sign in and open a chat. Expand **Conversation context** in the right panel. On a phone, use **Toggle context panel**. The older messages section shows the current extractive summary. **Turn off and erase summary** clears the selection and stops summarization for this chat. After **Enable summaries**, only new exchanges become eligible. Full chat history, recent context, previous answers and the separate Memory list remain available. Delete the conversation to remove its transcript and linked context.

The summary is a collection of selected sentences from your own earlier messages. Nivo can miss a detail, carry forward an outdated requirement or omit a question. Check original messages before relying on a value. For an enduring preference use an explicit memory command and review the saved value in Memory.

The label under a completed reply describes the context supplied to the model. It cannot prove that the model understood a statement or used it correctly. A prior count can remain after you remove a memory. Older replies without this information have no label. Extractive fallbacks omit it even if a discarded draft used memories.

**Files cited in replies** links the answer to the source card and the corresponding project reader passage. Compare the passage number, page if known, and SHA-256 of the entire UTF-8 passage. The answer may cite a shorter excerpt. The panel checks up to 100 recent links. Removing a document removes the linked references. A previously saved answer and its source snapshot can still include quotations. Delete that chat if you also want to remove those copies.

## Check a research citation

Follow a number such as **[1]** to its source card. For a new research answer, read the quoted text and expand **Read in context** when more of the excerpt is available. A publication list quotes the catalogue title. A citation confirms a match to saved text. Check the underlying paper, methods and qualifications before relying on a result.

Click the title of a project document to open the reader at the cited page and passage. A quote can occur beyond the page preview. The reader checks the full passage independently. If the passage changed or disappeared, return to the saved excerpt. Older links without a digest cannot detect every change.

For a reproducible audit, use the saved source's `evidence_spans`. The `field` is `snippet` or `title`. Slice it from `start` up to but excluding `end` in Unicode code points. The SHA-256 of those UTF-8 bytes must equal `sha256`. The `citation` offset identifies the opening bracket in the saved answer. A project source also carries a separate `passage_sha256` for the full passage.

## Data and privacy

* Migration `0023_conversation_context` adds `conversation_summaries`, `message_attachments`, two receipt fields on `messages` and an index for ordered history reads. Apply it before starting the API. The upgrade leaves prior transcripts intact and makes no inference calls. New answers can begin selecting older exchanges from existing transcripts. Historic document citations are not backfilled.
* Extractor version 1 stores up to 12 pairs of message IDs per chat. It protects the latest 20 message rows from summarization and considers only complete user and assistant pairs. Two slots preserve initial requirements and the others rotate. Each line is one sentence or line of up to 240 characters. Questions, long inputs, intercepted turns, explicit memory commands and recognized sensitive values are skipped. Detection is incomplete. Never submit secrets.
* The context endpoint resolves the selection from the live conversation under the current owner. Edits invalidate affected selections. A resend or regeneration cannot read a summary entry from its future. Changing the setting invalidates a queued or active answer prepared with the old context. Erasure cannot withdraw a prompt already sent to an inference service.
* On ordinary model replies, complete recent turns and selected records have priority. Missing older extracts are ranked for relevance, quoted as untrusted data and bounded to at most 1,024 budget units. At least the last two fitted turns stay intact if present. No summary goes into a public lookup. Search, document-grounded and Research answers use their own evidence rules. No summary is a citation.
* The attachment table stores message ID, source number, passage ID and digest. Saving and reopening require the same user, project, document, chunk, title, link, excerpt and digest. Changing or deleting the source before the answer commits rejects the stale save. These references cover cited project passages. They do not include every retrieved candidate, public URL or a new direct-upload feature.
* The signed-in chat export includes context and reply indicators. It contains private information and should be kept in a trusted location.

## Checks before rollout

Run from the repository root using a disposable database. The test fixtures create and remove their own records.

```sh
python -m pytest backend/tests/test_conversation_summary.py backend/tests/test_message_attachments.py backend/tests/test_private_search_routing.py backend/tests/test_migrations.py
cd frontend
npm test
```

On the deployment host, back up existing records and verify a restore in isolation first. Check the current Alembic revision. Test migration, export, account isolation, a stale reply and removal of a project document on a disposable PostgreSQL copy. Never downgrade a live deployment without approval. The downgrade drops the derived selections, receipts and settings.

Test the configured production model in a long chat with a unique early measurement and a later correction. Check whether the prompt included the older context and separately whether the answer got the value and units right. Repeat with summaries disabled, Web sources enabled and a different account. Record the model digest, context window, answer quality and latency. A fake provider can verify the input that would be sent and cannot establish model recall.
