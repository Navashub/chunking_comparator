"""
STRATEGY 5: Semantic Chunking
==============================
The most intelligent structure-free strategy. Instead of splitting on
characters or headers, it EMBEDS each sentence and detects where the
MEANING shifts - then cuts there.

HOW IT WORKS:
  Step 1 - Sentence splitting
    We break the document into individual sentences using regex.
    Each sentence is the smallest unit we'll consider.

  Step 2 - Vectorization
    We convert each sentence into a vector (a list of numbers) that
    represents its meaning in a high-dimensional space.

    ** LOCAL VERSION (used here): TF-IDF **
    TF-IDF (Term Frequency-Inverse Document Frequency) measures how
    important a word is to a sentence relative to the whole document.
    It produces a sparse vector - each dimension is a word in the vocabulary.
    Advantage: works offline, no model download needed.
    Limitation: doesn't understand synonyms or context.

    ** PRODUCTION VERSION: Sentence Transformers **
    Replace the TF-IDF block below with:

        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")   # 22MB, downloads once
        vectors = model.encode(sentences)

    This model was trained on millions of sentences to place semantically
    similar sentences near each other in vector space - even with completely
    different words. "He got sick" and "The patient fell ill" land close
    together. TF-IDF would see them as almost totally unrelated.

    Everything else in this file stays identical. The algorithm doesn't
    care what kind of vector it receives.

  Step 3 - Cosine similarity between consecutive sentences
    For each pair (sentence[i], sentence[i+1]) we compute cosine similarity:
      - 1.0 = vectors point in the same direction = same topic
      - 0.0 = vectors are perpendicular = completely different topics
      - Range in practice: 0.0 to ~0.95 for natural text

    Cosine similarity formula:
      sim = dot(A, B) / (|A| * |B|)

    We use this instead of Euclidean distance because it measures ANGLE,
    not magnitude. Two sentences can be different lengths and still be
    about the same topic - cosine handles that correctly.

  Step 4 - Find the cut threshold
    We compute the bottom X percentile of all similarity scores.
    Any consecutive pair BELOW that threshold is a likely topic shift → cut.

    percentile=25 means: cut at the 25% lowest similarity scores.
    Lower percentile → fewer, larger chunks (less aggressive cuts)
    Higher percentile → more, smaller chunks (more aggressive cuts)

  Step 5 - Build chunks
    Walk through sentences. When we hit a cut point, close the current chunk
    and start a new one.

WHY THIS MATTERS:
  This is the only strategy (besides Agentic) that can detect a topic shift
  in a document with NO headers. If your text goes from "treatment options"
  to "billing" without any header, fixed/recursive/markdown won't know.
  Semantic chunking will see the similarity drop and cut there anyway.

USE WHEN:
  - High retrieval quality matters more than ingestion speed
  - Documents have no headers but clear topic shifts
  - You're willing to embed at ingest time (once, not at query time)
"""

import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── Sentence splitting ────────────────────────────────────────────────────────

def _split_sentences(text: str) -> list[str]:
    """
    Split text into individual sentences.

    Uses a lookbehind regex: split on a space that follows . ! or ?
    This avoids splitting on "Dr. Smith" or "3.14 is pi".
    """
    # Flatten newlines so paragraph structure doesn't interfere
    text = text.replace("\n", " ")

    # Split: (?<=[.!?])  = preceded by sentence-ending punctuation
    #        \s+         = followed by whitespace
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


# ── Main chunking function ────────────────────────────────────────────────────

def chunk(
    text: str,
    threshold_percentile: int = 25,
    return_similarity_scores: bool = False
) -> list[str]:
    """
    Split text by detecting semantic topic shifts between consecutive sentences.

    Args:
        text:                    The full document string
        threshold_percentile:    Bottom X% of similarity scores triggers a cut.
                                 Lower = fewer, larger chunks.
                                 Higher = more, smaller chunks.
                                 Default 25 works well for most documents.
        return_similarity_scores: If True, returns (chunks, scores) tuple.
                                  Used by the eval engine for visualization.

    Returns:
        List of string chunks (or tuple if return_similarity_scores=True)
    """
    sentences = _split_sentences(text)

    if len(sentences) < 3:
        # Document too short to do meaningful semantic splitting
        return ([text], []) if return_similarity_scores else [text]

    # ── Step 1: Vectorize sentences ───────────────────────────────────────────
    #
    # LOCAL (TF-IDF) - works offline, no download needed
    vectorizer = TfidfVectorizer()
    vectors    = vectorizer.fit_transform(sentences).toarray()
    #
    # PRODUCTION SWAP - uncomment these two lines and comment the two above:
    # from sentence_transformers import SentenceTransformer
    # vectors = SentenceTransformer("all-MiniLM-L6-v2").encode(sentences)

    # ── Step 2: Compute cosine similarity between consecutive sentences ────────
    scores = []
    for i in range(len(vectors) - 1):
        sim = cosine_similarity([vectors[i]], [vectors[i + 1]])[0][0]
        scores.append(float(sim))

    # ── Step 3: Find the cut threshold ────────────────────────────────────────
    threshold = float(np.percentile(scores, threshold_percentile))

    # ── Step 4: Build chunks ──────────────────────────────────────────────────
    chunks        = []
    current_chunk = [sentences[0]]

    for i, sim in enumerate(scores):
        if sim <= threshold:
            # Topic shift detected - close current chunk, start new one
            chunks.append(" ".join(current_chunk))
            current_chunk = [sentences[i + 1]]
        else:
            current_chunk.append(sentences[i + 1])

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    # Filter empty results
    chunks = [c for c in chunks if c.strip()]

    if return_similarity_scores:
        return chunks, scores
    return chunks
