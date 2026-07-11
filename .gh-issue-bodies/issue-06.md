Generate a downloadable PDF report summarizing the full document analysis.

**Acceptance criteria**
- New endpoint: `POST /report`
- Returns a PDF file (`Content-Type: application/pdf`)
- Report includes: document summary, strategy recommendation with reason, score table for all 5 strategies, first 3 chunk previews, generated code block, retrieval test results if available
- Uses existing `parser/` and `evals/` modules — no duplication
