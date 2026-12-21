# KnowledgeOps 1.0.0

The release freezes the simplified app around Chat, Documents, Settings, Login and Registration. Release changes align Settings with the other pages, reduce spacing above mobile login and registration, and keep the mobile composer from covering expanded evidence. Retrieval, routing, verification and authentication behavior are preserved.

## Verification

- Chrome at 1440 × 950 and 390 × 844 covered all five screens. The browser test uploaded the bundled SLA text and ticket CSV, waited for both to index, previewed structured rows, answered and cited an exact table lookup, reloaded saved history, checked a separate account's isolation, deleted a document, and exercised sign-out and sign-in. The [README](../README.md#screenshots) links all ten captures.
- Ten backend regression checks passed, including the six-format ingestion fixture and the web consent and egress checks. TypeScript, ESLint, dependency consistency, the production build and Docker start-up passed. The production bundle still emits a size advisory.
- The archived benchmark files match the approved artifacts byte for byte. Paired accuracy was 6/15 for Dense RAG and 11/15 for Adaptive RAG. Adaptive routing matched 30/30 labels, retrieved 10/10 labeled sources at K=6, and correctly abstained on 5/5 unsupported document questions. The 30-case run also recorded five local model timeouts.

## Release contents and publishing

The release tree excludes environment files, local databases, generated indexes, model weights, caches, editor state, and retired dashboards. A scan of staged text for common credential patterns found no matches. The bundled sample documents are intentional. The old FAISS files remain in pre-existing Git history and are absent from this release tree.

The separate `codex/advanced-version` branch and `knowledgeops-advanced-checkpoint` tag preserve the advanced app. For publication, push only the release branch to the existing origin and open a pull request against `main`. The local release tag identifies the candidate checkout.

See the [deployment guide](deployment.md) for the proposed free public demo and the [two-minute walkthrough](demo-script.md) for the recording script.
