Allow users to pass a test question directly to `/analyze` and see retrieval results inline.

**Acceptance criteria**
- New optional query param on `/analyze`: `?test_query=your+question`
- If provided, runs the query against the recommended strategy's chunks
- Returns top matching chunk + similarity score alongside the existing analysis
- Does not affect response when param is not provided
