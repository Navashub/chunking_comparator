"""
STRATEGY 2: Fixed-Size Chunking WITH Overlap
=============================================
Same as Strategy 1, but consecutive chunks share a tail of repeated text.

HOW IT WORKS:
  Instead of advancing the cursor by `chunk_size` each step, we advance by
  (chunk_size - overlap). This means the last `overlap` characters of chunk N
  are the FIRST `overlap` characters of chunk N+1.

  chunk_size = 300, overlap = 50:
    Chunk 1:  chars   0 → 300
    Chunk 2:  chars 250 → 550   (re-includes chars 250–300 from chunk 1)
    Chunk 3:  chars 500 → 800   (re-includes chars 500–550 from chunk 2)

WHY THIS HELPS:
  Without overlap, an idea that falls exactly on a boundary is split across
  two chunks — neither chunk contains the full thought. With overlap, that
  idea is more likely to appear COMPLETELY in at least one chunk.

THE TRADEOFF:
  - More chunks than Strategy 1 (larger index, higher embedding cost)
  - Still cuts mid-sentence — just less damaging than pure fixed-size
  - This is a band-aid, not a real solution

USE WHEN:
  - You need a quick upgrade over Strategy 1
  - You're using a model with a small context window and can't use larger chunks
  - Overlap of 10–20% of chunk_size is a common rule of thumb
"""


def chunk(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Split text into fixed-size chunks with overlapping boundaries.

    Args:
        text:       The full document string
        chunk_size: Characters per chunk (default 300)
        overlap:    Characters to repeat between consecutive chunks (default 50)

    Returns:
        List of string chunks with overlapping content at boundaries
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    step  = chunk_size - overlap           # how far we move the cursor each time

    while start < len(text):
        end        = start + chunk_size
        chunk_text = text[start:end]
        if chunk_text.strip():
            chunks.append(chunk_text)
        start += step

    return chunks
