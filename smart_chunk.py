"""
smart_chunk.py — Automatic Strategy Router
============================================
The brain of the API. Inspects a document and decides which chunking
strategy fits it best, then returns the result with a full explanation.

DETECTION LOGIC
================
We look at four signals from the document:

  1. HEADER COUNT
     Count lines starting with # or ##. More than 2 headers means the
     author already defined semantic boundaries for us — markdown_aware
     is the obvious choice. We don't need to detect topics ourselves
     because the author already labeled them.

  2. PARAGRAPH STRUCTURE
     Count double-newline paragraph breaks. A document with many clear
     paragraphs (like a FastAPI guide or essay) has natural units that
     recursive splitting can respect well.

  3. DOCUMENT LENGTH
     Short documents (< 500 chars) don't benefit from semantic chunking —
     the TF-IDF vocabulary is too small to produce meaningful similarity
     scores. Recursive is safer for short text.
     Very long documents (> 5000 chars) benefit most from semantic
     chunking because topic drift across a long document is significant.

  4. VOCABULARY DIVERSITY
     Type-token ratio: unique words / total words.
     High diversity (> 0.6) suggests rich, varied content where topics
     shift — semantic chunking shines here.
     Low diversity suggests repetitive/structured content (changelogs,
     tables, code) where structure-based splitting works better.

DECISION TREE
==============

  Has 2+ markdown headers?
    YES → markdown_aware
          Reason: author-defined structure is the most reliable signal

  No headers — is document short (< 500 chars)?
    YES → recursive
          Reason: too short for meaningful semantic analysis

  No headers — is document long (> 3000 chars) AND vocab diverse?
    YES → semantic
          Reason: long, rich documents have real topic shifts worth detecting

  No headers — moderate length with clear paragraphs?
    YES → recursive
          Reason: paragraph breaks give recursive good natural split points

  Fallback → recursive
    Reason: never catastrophically fails on any document type

CONFIDENCE SCORE
=================
Each recommendation comes with a confidence score (0.0–1.0).
This tells users how certain the system is about its recommendation.
Low confidence means the document is borderline — they should consider
running --eval to compare strategies manually.
"""

import re
import statistics
from dataclasses import dataclass

from strategies import fixed_size, fixed_overlap, recursive, markdown_aware, semantic


# ── Detection helpers ─────────────────────────────────────────────────────────

def _count_headers(text: str) -> int:
    """Count lines that are markdown headers (# or ##)."""
    return sum(
        1 for line in text.splitlines()
        if re.match(r'^#{1,2}\s+\S', line.strip())
    )

def _count_paragraphs(text: str) -> int:
    """Count double-newline paragraph breaks."""
    return len([p for p in text.split("\n\n") if p.strip()])

def _vocab_diversity(text: str) -> float:
    """
    Type-token ratio: unique words / total words.
    Range: 0.0 (all words repeated) to 1.0 (all words unique).
    Meaningful text typically sits between 0.4 and 0.8.
    """
    words = re.findall(r'\b\w+\b', text.lower())
    if not words:
        return 0.0
    return len(set(words)) / len(words)

def _avg_paragraph_length(text: str) -> float:
    """Average character length of paragraphs."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        return len(text)
    return statistics.mean(len(p) for p in paragraphs)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class SmartChunkResult:
    """
    Everything the API returns about a smart chunking decision.

    Fields:
        strategy:       Name of the chosen strategy
        chunks:         The actual chunks
        confidence:     0.0–1.0 how certain we are
        reason:         Human-readable explanation of why this strategy was chosen
        signals:        The raw document signals used to make the decision
        alternatives:   Other strategies that were considered with notes
        recommended_settings: The exact parameters used (useful for code generation)
    """
    strategy:              str
    chunks:                list[str]
    confidence:            float
    reason:                str
    signals:               dict
    alternatives:          list[dict]
    recommended_settings:  dict


# ── Main router ───────────────────────────────────────────────────────────────

def smart_chunk(text: str) -> SmartChunkResult:
    """
    Inspect a document and automatically select + apply the best chunking strategy.

    Args:
        text: The full document string

    Returns:
        SmartChunkResult with chunks, explanation, and metadata
    """
    # ── Step 1: Gather signals ────────────────────────────────────────────────
    doc_length      = len(text.strip())
    header_count    = _count_headers(text)
    paragraph_count = _count_paragraphs(text)
    vocab_diversity = round(_vocab_diversity(text), 3)
    avg_para_len    = round(_avg_paragraph_length(text), 1)

    signals = {
        "doc_length":       doc_length,
        "header_count":     header_count,
        "paragraph_count":  paragraph_count,
        "vocab_diversity":  vocab_diversity,
        "avg_para_length":  avg_para_len,
    }

    # ── Step 2: Decision tree ─────────────────────────────────────────────────

    # BRANCH 1: Structured document with headers
    if header_count >= 2:
        chunks     = markdown_aware.chunk(text)
        confidence = min(0.95, 0.75 + (header_count * 0.04))
        return SmartChunkResult(
            strategy="markdown_aware",
            chunks=chunks,
            confidence=round(confidence, 2),
            reason=(
                f"Your document has {header_count} markdown headers (# / ##). "
                f"These headers are semantic boundaries the author already defined — "
                f"markdown_aware chunking uses them directly, giving you {len(chunks)} "
                f"topic-clean chunks with zero guesswork."
            ),
            signals=signals,
            alternatives=[
                {"strategy": "recursive",  "note": "Would also work, but ignores your headers — misses free structure"},
                {"strategy": "semantic",   "note": "Unnecessary here — headers already do what semantic detection would do"},
            ],
            recommended_settings={
                "strategy":        "markdown_aware",
                "headers_to_split_on": [("#", "h1"), ("##", "h2")],
                "strip_headers":   False,
            }
        )

    # BRANCH 2: Too short for semantic analysis
    if doc_length < 500:
        chunks = recursive.chunk(text, chunk_size=200, overlap=30)
        return SmartChunkResult(
            strategy="recursive",
            chunks=chunks,
            confidence=0.80,
            reason=(
                f"Your document is short ({doc_length} chars). "
                f"Semantic chunking needs a large enough vocabulary to produce "
                f"meaningful similarity scores — this document is too small for that. "
                f"Recursive splitting with a smaller chunk_size works cleanly here."
            ),
            signals=signals,
            alternatives=[
                {"strategy": "fixed_overlap", "note": "Also fine for short docs, slightly less clean boundaries"},
            ],
            recommended_settings={
                "strategy":    "recursive",
                "chunk_size":  200,
                "overlap":     30,
                "separators":  ["\n\n", "\n", ". ", " ", ""],
            }
        )

    # BRANCH 3: Long + vocabulary-rich = real topic shifts worth detecting
    if doc_length > 3000 and vocab_diversity > 0.55:
        # Tune percentile based on paragraph count:
        # more paragraphs = more natural breaks = less aggressive cutting needed
        percentile = 20 if paragraph_count > 10 else 30
        chunks     = semantic.chunk(text, threshold_percentile=percentile)
        confidence = min(0.90, 0.65 + vocab_diversity * 0.35)
        return SmartChunkResult(
            strategy="semantic",
            chunks=chunks,
            confidence=round(confidence, 2),
            reason=(
                f"Your document is long ({doc_length} chars) with high vocabulary "
                f"diversity ({vocab_diversity:.2f}) and no markdown headers. "
                f"These are the conditions where semantic chunking outperforms recursive: "
                f"there are real topic shifts in the content but no structural markers to "
                f"find them. Semantic chunking detected {len(chunks)} topic groups using "
                f"cosine similarity between consecutive sentences."
            ),
            signals=signals,
            alternatives=[
                {"strategy": "recursive",      "note": "Safer fallback, slightly lower retrieval quality for topic-rich text"},
                {"strategy": "markdown_aware", "note": "Would return 1 chunk (no headers) — not useful"},
            ],
            recommended_settings={
                "strategy":             "semantic",
                "threshold_percentile": percentile,
                "note": (
                    "Replace TfidfVectorizer with SentenceTransformer('all-MiniLM-L6-v2') "
                    "for production-quality embeddings."
                ),
            }
        )

    # BRANCH 4: Moderate length with clear paragraph structure
    if paragraph_count >= 4 and avg_para_len < 600:
        # Tune chunk size to roughly match the document's natural paragraph size
        chunk_size = min(500, max(200, int(avg_para_len * 1.2)))
        overlap    = int(chunk_size * 0.15)
        chunks     = recursive.chunk(text, chunk_size=chunk_size, overlap=overlap)
        confidence = 0.75
        return SmartChunkResult(
            strategy="recursive",
            chunks=chunks,
            confidence=confidence,
            reason=(
                f"Your document has {paragraph_count} clear paragraphs "
                f"(avg {avg_para_len:.0f} chars each) with no markdown headers. "
                f"Recursive splitting follows those paragraph breaks naturally. "
                f"chunk_size was tuned to {chunk_size} to match your document's "
                f"natural paragraph rhythm."
            ),
            signals=signals,
            alternatives=[
                {"strategy": "semantic",      "note": "Worth trying if retrieval quality matters — may detect finer topic shifts"},
                {"strategy": "fixed_overlap", "note": "Simpler but ignores paragraph breaks"},
            ],
            recommended_settings={
                "strategy":   "recursive",
                "chunk_size": chunk_size,
                "overlap":    overlap,
                "separators": ["\n\n", "\n", ". ", " ", ""],
            }
        )

    # BRANCH 5: Fallback — recursive with standard settings
    chunks = recursive.chunk(text)
    return SmartChunkResult(
        strategy="recursive",
        chunks=chunks,
        confidence=0.65,
        reason=(
            "No strong structural signals were detected (no headers, moderate length, "
            "standard vocabulary diversity). Recursive splitting is the reliable default "
            "that never catastrophically fails — it respects sentence and paragraph "
            "boundaries and produces clean chunks on most document types."
        ),
        signals=signals,
        alternatives=[
            {"strategy": "semantic",      "note": "Try this if you notice topic drift in retrieval results"},
            {"strategy": "fixed_overlap", "note": "Simpler, slightly lower quality"},
        ],
        recommended_settings={
            "strategy":   "recursive",
            "chunk_size": 300,
            "overlap":    50,
            "separators": ["\n\n", "\n", ". ", " ", ""],
        }
    )
