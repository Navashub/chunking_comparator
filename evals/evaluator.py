"""
evals/evaluator.py — Chunking Strategy Evaluator
==================================================
Answers the question: "Which strategy performs best on this document?"

The answer is: IT DEPENDS ON THE DOCUMENT. This evaluator proves it by
scoring every strategy on every document and showing you why.

EVALUATION METRICS EXPLAINED
==============================

1. COHERENCE SCORE (higher is better, 0.0–1.0)
   ----------------------------------------------
   Measures how "complete" each chunk is as a unit of thought.
   We use two signals:
     a) Does the chunk end with sentence-ending punctuation (.!?)?
        A chunk ending in "...he was diagnos" is incoherent.
        A chunk ending in "...he was diagnosed with diabetes." is coherent.
     b) Does the chunk contain at least one full sentence?
        Very short chunks (< 50 chars) are penalized.
   Formula: coherent_chunks / total_chunks

2. CONSISTENCY SCORE (higher is better, 0.0–1.0)
   -------------------------------------------------
   Measures how uniform the chunk sizes are.
   Uniform chunks are better for embedding models because they set
   consistent expectations for how much information fits per vector.
   Very uneven chunks (one 20-char chunk and one 2000-char chunk) make
   retrieval unreliable — the 20-char chunk gets a weak embedding.
   Formula: 1 - (std_dev / avg_size), clamped to 0.0–1.0

3. COVERAGE SCORE (higher is better, 0.0–1.0)
   -----------------------------------------------
   Measures how much of the original document is preserved.
   Some strategies (especially with large overlaps) can EXPAND the total
   character count beyond the original. Others may drop whitespace.
   We measure: min(total_chunk_chars, original_chars) / original_chars
   A score of 1.0 means all content is covered.

4. GRANULARITY FIT SCORE (higher is better, 0.0–1.0)
   -----------------------------------------------------
   Measures how close the average chunk size is to the IDEAL size for
   RAG retrieval. Research suggests 256–512 tokens (roughly 200–400 chars)
   is the sweet spot for most embedding models. Too small → weak vectors.
   Too large → noisy retrieval. We score on a curve peaking at 300 chars.
   Formula: gaussian curve centered at 300, sigma=200

5. BOUNDARY QUALITY SCORE (higher is better, 0.0–1.0)
   -------------------------------------------------------
   Estimates how well chunk boundaries align with topic shifts.
   This is computed differently per strategy:
     - Fixed-size: penalized heavily (known to break boundaries)
     - Fixed-overlap: slightly less penalty
     - Recursive: medium score (respects sentences but not topics)
     - Markdown: high score IF document has headers (verified)
     - Semantic: scored by inter-chunk similarity diversity
       (chunks should be about different things → low avg inter-chunk sim)

OVERALL SCORE
=============
Weighted average of the above:
  Coherence         30%  — most important for retrieval quality
  Boundary quality  25%  — second most important
  Granularity fit   20%  — affects embedding strength
  Consistency       15%  — affects retrieval reliability
  Coverage          10%  — usually 1.0 unless something went wrong

VERDICT
=======
The strategy with the highest overall score wins FOR THAT DOCUMENT.
Run this on all three sample docs and you'll see different winners —
that's the whole point. There is no universally best chunking strategy.
"""

import re
import math
import statistics
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ── Metric calculations ───────────────────────────────────────────────────────

def coherence_score(chunks: list[str]) -> float:
    """
    What fraction of chunks end cleanly on a sentence boundary?
    Penalizes chunks that end mid-sentence.
    """
    if not chunks:
        return 0.0
    good = 0
    for c in chunks:
        text = c.strip()
        if not text:
            continue
        ends_cleanly = text[-1] in '.!?"\')'
        long_enough  = len(text) >= 40
        if ends_cleanly and long_enough:
            good += 1
    return good / len(chunks)


def consistency_score(chunks: list[str]) -> float:
    """
    How uniform are the chunk sizes?
    A perfectly uniform set of chunks scores 1.0.
    """
    if len(chunks) < 2:
        return 1.0
    sizes = [len(c) for c in chunks]
    avg   = statistics.mean(sizes)
    if avg == 0:
        return 0.0
    std   = statistics.stdev(sizes)
    score = 1.0 - (std / avg)
    return max(0.0, min(1.0, score))


def coverage_score(chunks: list[str], original_text: str) -> float:
    """
    What fraction of the original document is represented in the chunks?
    Accounts for overlap (chunks may sum to more than original).
    """
    original_len   = len(original_text.strip())
    total_in_chunks = sum(len(c) for c in chunks)
    if original_len == 0:
        return 0.0
    # Coverage is capped at 1.0 (overlap will push total_in_chunks above original)
    return min(1.0, total_in_chunks / original_len)


def granularity_fit_score(chunks: list[str], ideal_size: int = 300) -> float:
    """
    How close is the average chunk size to the ideal RAG chunk size?
    Uses a Gaussian curve: peaks at ideal_size, degrades smoothly on both sides.
    Sigma=200 means a chunk of 100 or 500 chars still scores ~0.78.
    """
    if not chunks:
        return 0.0
    avg   = statistics.mean(len(c) for c in chunks)
    sigma = 200
    score = math.exp(-0.5 * ((avg - ideal_size) / sigma) ** 2)
    return round(score, 3)


def boundary_quality_score(
    strategy_name: str,
    chunks: list[str],
    original_text: str
) -> float:
    """
    Estimate how well chunk boundaries align with actual topic shifts.

    For semantic chunking: measure inter-chunk similarity diversity.
    Low average similarity between chunks = they're actually about different
    topics = boundaries are well placed.

    For other strategies: use heuristics based on known properties.
    """
    name = strategy_name.lower()

    # Fixed-size: known to break sentences and topics — low base score
    if name == "fixed_size":
        sizes  = [len(c) for c in chunks]
        # Small bonus if at least chunks are consistent
        std    = statistics.stdev(sizes) if len(sizes) > 1 else 0
        avg    = statistics.mean(sizes) if sizes else 1
        return 0.20 + min(0.10, 1.0 - std / avg)

    # Fixed-overlap: slightly better than fixed-size, still character-based
    if name == "fixed_overlap":
        return 0.30

    # Recursive: respects sentences, partial topic awareness
    if name == "recursive":
        # Bonus if chunks end on sentence boundaries
        return 0.55 + coherence_score(chunks) * 0.15

    # Markdown: excellent for structured docs, useless for unstructured
    if name == "markdown_aware":
        # Check if the doc had headers (markdown worked well)
        has_no_headers = (
            len(chunks) == 1 and
            "[NOTE: No markdown headers found" in (chunks[0] if chunks else "")
        )
        if has_no_headers:
            return 0.15   # strategy failed for this document type
        return 0.85 + min(0.10, len(chunks) / 20)   # more sections = finer granularity

    # Semantic: measure actual inter-chunk similarity diversity
    if name == "semantic":
        if len(chunks) < 2:
            return 0.50
        # Vectorize each chunk and compute all pairwise cosine similarities
        try:
            vec   = TfidfVectorizer()
            vecs  = vec.fit_transform(chunks).toarray()
            sims  = []
            for i in range(len(vecs)):
                for j in range(i + 1, len(vecs)):
                    sim = cosine_similarity([vecs[i]], [vecs[j]])[0][0]
                    sims.append(sim)
            if not sims:
                return 0.50
            avg_inter_chunk_sim = statistics.mean(sims)
            # Low inter-chunk similarity → chunks are about different topics → good
            # We invert: high diversity = high score
            diversity = 1.0 - avg_inter_chunk_sim
            return max(0.40, min(0.95, 0.50 + diversity * 0.60))
        except Exception:
            return 0.55

    return 0.50   # fallback for unknown strategies


# ── Overall scoring ───────────────────────────────────────────────────────────

WEIGHTS = {
    "coherence":        0.30,
    "boundary_quality": 0.25,
    "granularity_fit":  0.20,
    "consistency":      0.15,
    "coverage":         0.10,
}


def score_strategy(
    strategy_name: str,
    chunks: list[str],
    original_text: str
) -> dict:
    """
    Compute all metrics for one strategy and return a result dict.

    Args:
        strategy_name: Name string (must match heuristic keys above)
        chunks:        List of chunk strings
        original_text: The raw original document

    Returns:
        Dict with individual scores, overall score, and a verdict string
    """
    scores = {
        "coherence":        coherence_score(chunks),
        "consistency":      consistency_score(chunks),
        "coverage":         coverage_score(chunks, original_text),
        "granularity_fit":  granularity_fit_score(chunks),
        "boundary_quality": boundary_quality_score(strategy_name, chunks, original_text),
    }

    overall = sum(scores[k] * WEIGHTS[k] for k in WEIGHTS)

    return {
        "strategy":   strategy_name,
        "num_chunks": len(chunks),
        "avg_size":   round(statistics.mean(len(c) for c in chunks), 1) if chunks else 0,
        **{k: round(v, 3) for k, v in scores.items()},
        "overall":    round(overall, 3),
    }


# ── Report printer ────────────────────────────────────────────────────────────

def _bar(value: float, width: int = 20) -> str:
    filled = int(value * width)
    return "█" * filled + "░" * (width - filled)


def print_eval_report(results: list[dict], doc_name: str) -> None:
    """
    Print a full evaluation report comparing all strategies on one document.
    Highlights the winner and explains why.
    """
    results_sorted = sorted(results, key=lambda r: r["overall"], reverse=True)
    winner         = results_sorted[0]

    print("\n\n" + "╔" + "═" * 63 + "╗")
    print(f"║  EVALUATION REPORT  ·  {doc_name:<38}║")
    print("╚" + "═" * 63 + "╝")

    print(f"\n  {'Strategy':<20} {'Chunks':>6} {'AvgSz':>6}  "
          f"{'Coher':>6} {'Bound':>6} {'Gran':>6} {'Cons':>6} {'Cov':>6}  {'SCORE':>6}")
    print("  " + "-" * 75)

    for r in results_sorted:
        marker = " ⭐" if r["strategy"] == winner["strategy"] else "  "
        print(
            f"  {r['strategy'].replace('_',' '):<20}"
            f" {r['num_chunks']:>6}"
            f" {r['avg_size']:>6.0f}"
            f"  {r['coherence']:>6.2f}"
            f" {r['boundary_quality']:>6.2f}"
            f" {r['granularity_fit']:>6.2f}"
            f" {r['consistency']:>6.2f}"
            f" {r['coverage']:>6.2f}"
            f"  {r['overall']:>6.3f}"
            f"{marker}"
        )

    print()
    print(f"  Metric weights: Coherence {WEIGHTS['coherence']*100:.0f}%  "
          f"| Boundary {WEIGHTS['boundary_quality']*100:.0f}%  "
          f"| Granularity {WEIGHTS['granularity_fit']*100:.0f}%  "
          f"| Consistency {WEIGHTS['consistency']*100:.0f}%  "
          f"| Coverage {WEIGHTS['coverage']*100:.0f}%")

    print("\n" + "─" * 65)
    print(f"  🏆 WINNER for '{doc_name}': "
          f"{winner['strategy'].replace('_', ' ').upper()}")
    print(f"     Score: {winner['overall']:.3f}  |  "
          f"{winner['num_chunks']} chunks  |  "
          f"avg {winner['avg_size']:.0f} chars")

    # Visual score breakdown for winner
    print(f"\n  Winner breakdown:")
    for metric, weight in WEIGHTS.items():
        val   = winner[metric]
        label = metric.replace("_", " ").capitalize()
        print(f"    {label:<20} {_bar(val)}  {val:.2f}  (weight {weight*100:.0f}%)")


def print_cross_doc_summary(all_results: dict) -> None:
    """
    After running evals on multiple documents, print a cross-document
    summary showing which strategy won where and why the answer differs.

    Args:
        all_results: { doc_name: [list of result dicts] }
    """
    print("\n\n" + "╔" + "═" * 63 + "╗")
    print("║  CROSS-DOCUMENT SUMMARY — Does it depend on the doc?     ║")
    print("╚" + "═" * 63 + "╝\n")

    winners = {}
    for doc_name, results in all_results.items():
        best = max(results, key=lambda r: r["overall"])
        winners[doc_name] = best

    for doc_name, best in winners.items():
        print(f"  📄 {doc_name}")
        print(f"     Best strategy : {best['strategy'].replace('_', ' ').upper()}")
        print(f"     Score         : {best['overall']:.3f}")
        print()

    # Check if all docs had the same winner
    unique_winners = set(w["strategy"] for w in winners.values())
    if len(unique_winners) == 1:
        print(f"  Interesting: one strategy dominated ALL documents.")
        print(f"  That can happen when docs have similar structure.")
    else:
        print(f"  ✅ CONFIRMED: Different documents have different best strategies.")
        print(f"  This is exactly why RAG engineers evaluate before committing to one approach.")

    print()
    print("  Strategy selection guide based on these results:")
    for doc_name, best in winners.items():
        strat = best["strategy"]
        advice = {
            "markdown_aware": "→ Document has clear headers/sections. Use markdown chunking.",
            "semantic":       "→ Document has topic shifts but no headers. Use semantic chunking.",
            "recursive":      "→ General-purpose text. Recursive is the safe default.",
            "fixed_overlap":  "→ Simple text, size-sensitive use case. Overlap helps.",
            "fixed_size":     "→ Unusual result. Consider tuning other strategies.",
        }.get(strat, "→ Review manually.")
        print(f"    {doc_name:<30} {advice}")
