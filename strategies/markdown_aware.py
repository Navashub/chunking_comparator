"""
STRATEGY 4: Markdown / Structure-Aware Chunking
================================================
Ignores character count entirely. Uses the document's OWN structure —
its headers — to define chunk boundaries.

HOW IT WORKS:
  LangChain's MarkdownHeaderTextSplitter scans the text for lines that
  start with # or ##. Each header starts a new chunk. The chunk contains
  everything from that header until the next header of equal or higher level.

  It also attaches METADATA to each chunk:
    { "h1": "Diabetes Patient Care Guide", "h2": "Treatment Options" }

  This metadata is free and extremely useful in RAG:
    - Show users "Answer came from: Treatment Options"
    - Filter retrieval to specific sections (e.g. only search "Billing")
    - Build navigation breadcrumbs in a UI

WHY THIS IS POWERFUL:
  Chunks align perfectly with human-authored topics. The author already did
  the work of deciding where ideas begin and end — the headers ARE the
  semantic boundaries. We just use them.

THE HARD LIMIT:
  This strategy is completely dependent on the document having markdown headers.
  Run it on the fastapi_guide.txt (no headers) and you get ONE chunk — the
  entire document. That's useless for retrieval.

USE WHEN:
  - Technical documentation, wikis, README files
  - Medical or legal guides with defined sections
  - Any well-structured markdown or HTML document

COMMON PRODUCTION PATTERN:
  1. Split by headers first (this strategy) → topic-clean sections
  2. Then run recursive splitting on any section that's still too large
  This gives you topic-clean boundaries AND size control.
"""

from langchain_text_splitters import MarkdownHeaderTextSplitter


def chunk(text: str) -> list[str]:
    """
    Split text by markdown headers (# and ##).

    Args:
        text: The full document string (should contain # or ## headers)

    Returns:
        List of string chunks, one per section.
        Falls back to [full_text] if no headers found (document is unstructured).
    """
    headers_to_split_on = [
        ("#",  "h1"),
        ("##", "h2"),
    ]
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,              # keep the header text inside the chunk
    )
    docs = splitter.split_text(text)

    # MarkdownHeaderTextSplitter returns Document objects, not plain strings.
    # We extract .page_content to keep our interface consistent: list[str]
    chunks = [doc.page_content for doc in docs if doc.page_content.strip()]

    # If no headers were found, the entire text is returned as one chunk.
    # We add a warning comment so the report engine can flag this.
    if len(chunks) == 1 and len(chunks[0]) == len(text.strip()):
        chunks[0] = chunks[0] + "\n\n[NOTE: No markdown headers found — entire document is one chunk]"

    return chunks
