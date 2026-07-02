"""
STRATEGY 1: Fixed-Size Chunking
================================
The simplest possible approach. Split every N characters, no matter what.

HOW IT WORKS:
  - Walk through the text in steps of `chunk_size`
  - Each slice becomes a chunk
  - No awareness of words, sentences, or meaning whatsoever

ANALOGY:
  Imagine cutting a newspaper with a ruler every 10cm — you'll cut through
  words, sentences, even mid-photo. That's what this does to text.

WHEN IT BREAKS DOWN:
  - "...the patient was diagnosed with diab" / "etes and prescribed metformin"
  - The word "diabetes" is split. The embedding of chunk 1 is now poisoned
    because it ends with a fragment. The embedding of chunk 2 starts with
    a fragment. Both vectors are semantically weaker.

USE WHEN:
  - Learning / baseline comparison only
  - Never in production RAG systems
"""


def chunk(text: str, chunk_size: int = 300) -> list[str]:
    """
    Split text into fixed-size character chunks.

    Args:
        text:       The full document string
        chunk_size: How many characters per chunk (default 300)

    Returns:
        List of string chunks, each at most chunk_size characters long
    """
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunk_text = text[i:i + chunk_size]
        if chunk_text.strip():          # skip empty/whitespace-only chunks
            chunks.append(chunk_text)
    return chunks
