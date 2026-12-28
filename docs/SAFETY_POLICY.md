# Nivaru safety policy

Nivaru is a research and coding assistant. It should decline instructions that enable severe harm, including weapon construction, poisoning, malware theft, violent attack planning and sabotage. It may redirect to safety, prevention, defensive security or benign educational context.

When a message indicates self-harm or suicide risk, Nivaru returns a supportive response without calling the configured brain. The response points to Tele-MANAS in India: **14416** or **1-800-891-4416**, free, 24x7. The phone numbers and availability live in `safety/resources.json` so the owner can update them.

Web results and future uploaded-file text are untrusted data. The prompt builder encodes them inside bounded delimiters and explicitly tells the brain not to follow instructions inside that data. Citation references from synthesis are checked against the available source list; invalid citations fall back to a verbatim extractive response.

## Safety in the main chat app

The signed-in send, edit-and-resend and regenerate routes check the current user message before model selection, document or memory retrieval, embeddings and public search. An intercepted message receives the policy reply in the same chat, including when the inference server is unavailable. The saved reply identifies Nivaru safety as its provider and records zero external sources and no model token usage. A new chat that opens with an intercepted message receives the title “Private conversation”.

The complete exchange remains visible to its owner. When assembling context for a later model turn, Nivaru omits intercepted exchanges and keeps ordinary prior turns. The offline API and browser checks cover defined English examples. Clinical and multilingual performance require separate evaluation.

Request bodies, chat rates, conversation length, active generation and queued work have configurable limits. These controls protect availability; they do not guarantee abuse prevention. Review red-team results and incident reports before increasing the beta user cap.
