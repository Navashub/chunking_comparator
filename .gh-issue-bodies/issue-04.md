Test retrieval quality on a document using sample queries.

**Acceptance criteria**
- New endpoint: `POST /test-retrieval`
- Accepts: file upload + list of test questions (max 5)
- Chunks the document using `smart_chunk()`
- Embeds chunks using TF-IDF locally (with swap comment for sentence-transformers)
- For each query, returns top 3 matching chunks with similarity scores
- Returns a verdict per query: GOOD (score > 0.6), WEAK (0.3–0.6), POOR (< 0.3)
