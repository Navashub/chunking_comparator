"""
STRATEGY 3: Recursive Character Splitting
==========================================
The most common default in production RAG systems. Smarter than fixed-size
because it tries to split at natural language boundaries first.

HOW IT WORKS:
  LangChain's RecursiveCharacterTextSplitter receives a priority list of
  separators. It tries them in order:

    1. "\\n\\n"   - paragraph breaks (blank lines between sections)
    2. "\\n"      - single line breaks
    3. ". "       - sentence endings
    4. " "        - word boundaries
    5. ""         - individual characters (last resort, never ideal)

  For each separator, it splits the text. If a resulting piece is still
  LARGER than chunk_size, it recurses into that piece using the NEXT
  separator in the list. It keeps going until everything fits.

WHY THIS IS BETTER:
  It almost never cuts mid-word. It almost never cuts mid-sentence. The
  resulting chunks are semantically more complete. They embed better.

THE TRADEOFF:
  - Still unaware of meaning - it doesn't know where topics shift
  - Two completely unrelated topics can end up in the same chunk if
    they happen to fit within chunk_size characters

USE WHEN:
  - You want a reliable, fast, dependency-light baseline
  - Your documents are plain text with no headers
  - Most real-world general-purpose RAG systems start here
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk(text: str, chunk_size: int = 300, overlap: int = 50) -> list[str]:
    """
    Split text using recursive character splitting.

    Args:
        text:       The full document string
        chunk_size: Target max characters per chunk (default 300)
        overlap:    Characters to repeat at chunk boundaries (default 50)

    Returns:
        List of string chunks that respect natural language boundaries
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)
