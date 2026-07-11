Generate a complete Python script for the recommended chunking strategy.

**Acceptance criteria**
- New endpoint: `POST /generate`
- Accepts same file upload as `/smart`
- Returns a ready-to-run Python script configured for the uploaded document
- Script includes correct imports, strategy function, chunk_size tuned to the document, and a usage example
- Script runs standalone with a `__main__` block
- Endpoint also returns the script as a downloadable `.py` file
