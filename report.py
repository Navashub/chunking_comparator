"""
report.py — Comparison Report Engine
======================================
Formats and prints a summary of any chunking strategy's output.
Also supports writing the report to a markdown file.
"""

import os


# ── Formatting helpers ────────────────────────────────────────────────────────

def _bar(value: float, max_value: float, width: int = 30) -> str:
    """Draw a simple ASCII bar proportional to value/max_value."""
    filled = int((value / max_value) * width) if max_value > 0 else 0
    return "█" * filled + "░" * (width - filled)


def _truncate(text: str, max_len: int = 180) -> str:
    """Truncate text to max_len characters and add ellipsis if needed."""
    text = text.replace("\n", " ").strip()
    if len(text) <= max_len:
        return text
    return text[:max_len] + "..."


# ── Per-strategy report ───────────────────────────────────────────────────────

def print_report(strategy_name: str, chunks: list[str], doc_name: str = "") -> dict:
    """
    Print a human-readable report for one strategy and return stats as a dict.

    Args:
        strategy_name: e.g. "recursive"
        chunks:        The list of strings returned by the strategy
        doc_name:      Optional document name for the header

    Returns:
        Dictionary of stats (used by the eval engine)
    """
    if not chunks:
        print(f"\n⚠️  {strategy_name}: produced no chunks\n")
        return {}

    sizes       = [len(c) for c in chunks]
    total       = sum(sizes)
    avg         = total / len(sizes)
    min_size    = min(sizes)
    max_size    = max(sizes)
    # Size consistency: how spread out are the chunks?
    # A lower std_dev means more uniform chunks.
    import statistics
    std_dev     = statistics.stdev(sizes) if len(sizes) > 1 else 0.0

    # Count how many chunks end mid-sentence (no sentence-ending punctuation)
    mid_sentence_cuts = sum(
        1 for c in chunks
        if c.strip() and c.strip()[-1] not in ".!?\"'"
    )

    print("\n" + "═" * 65)
    label = f"  Strategy: {strategy_name.upper().replace('_', ' ')}"
    if doc_name:
        label += f"  |  Doc: {doc_name}"
    print(label)
    print("═" * 65)

    print(f"  Total chunks      : {len(chunks)}")
    print(f"  Total chars       : {total:,}")
    print(f"  Avg chunk size    : {avg:.0f} chars")
    print(f"  Min chunk size    : {min_size} chars")
    print(f"  Max chunk size    : {max_size} chars")
    print(f"  Std deviation     : {std_dev:.0f}  (lower = more uniform chunks)")
    print(f"  Mid-sentence cuts : {mid_sentence_cuts} / {len(chunks)}  "
          f"({'⚠️  high' if mid_sentence_cuts > len(chunks) * 0.3 else '✅ low'})")

    print("\n  ── First 2 Chunk Previews ──────────────────────────────")
    for i, ch in enumerate(chunks[:2]):
        print(f"\n  Chunk {i+1} ({len(ch)} chars):")
        print(f"  \"{_truncate(ch, 200)}\"")

    return {
        "strategy":          strategy_name,
        "num_chunks":        len(chunks),
        "avg_size":          round(avg, 1),
        "min_size":          min_size,
        "max_size":          max_size,
        "std_dev":           round(std_dev, 1),
        "mid_sentence_cuts": mid_sentence_cuts,
        "total_chars":       total,
    }


# ── Summary table ─────────────────────────────────────────────────────────────

def print_summary_table(all_stats: list[dict]) -> None:
    """
    Print a final comparison table across all strategies.

    Args:
        all_stats: List of stat dicts returned by print_report()
    """
    if not all_stats:
        return

    print("\n\n" + "═" * 65)
    print("  SUMMARY TABLE")
    print("═" * 65)
    header = f"  {'Strategy':<20} {'Chunks':>6} {'Avg Size':>9} {'Std Dev':>8} {'Bad Cuts':>9}"
    print(header)
    print("  " + "-" * 60)

    max_std = max(s["std_dev"] for s in all_stats) or 1

    for s in all_stats:
        name     = s["strategy"].replace("_", " ")
        chunks   = s["num_chunks"]
        avg      = s["avg_size"]
        std      = s["std_dev"]
        bad      = s["mid_sentence_cuts"]
        bar      = _bar(std, max_std, width=15)
        print(f"  {name:<20} {chunks:>6} {avg:>9.0f} {std:>8.0f}  {bar}  {bad:>3} bad cuts")

    print()
    print("  Std Dev bar: longer bar = more uneven chunk sizes")
    print("  Bad cuts: chunks that end mid-sentence (lower is better)")


# ── Markdown export ───────────────────────────────────────────────────────────

def export_markdown(all_stats: list[dict], doc_path: str, output_path: str) -> None:
    """
    Write the comparison report to a markdown file.

    Args:
        all_stats:   List of stat dicts from print_report()
        doc_path:    Path of the input document
        output_path: Where to write the .md file
    """
    doc_name = os.path.basename(doc_path)
    lines = [
        f"# Chunking Strategy Comparison Report",
        f"",
        f"**Document:** `{doc_name}`  ",
        f"**Total characters:** {all_stats[0]['total_chars']:,} (shared across all strategies)",
        f"",
        f"| Strategy | Chunks | Avg Size | Std Dev | Bad Cuts |",
        f"|----------|--------|----------|---------|----------|",
    ]
    for s in all_stats:
        lines.append(
            f"| {s['strategy'].replace('_',' ')} "
            f"| {s['num_chunks']} "
            f"| {s['avg_size']:.0f} "
            f"| {s['std_dev']:.0f} "
            f"| {s['mid_sentence_cuts']} |"
        )
    lines += [
        f"",
        f"## Notes",
        f"- **Std Dev**: lower means chunk sizes are more uniform.",
        f"- **Bad Cuts**: chunks that end mid-sentence. Lower is better.",
        f"- Semantic chunking uses TF-IDF locally. Swap to `sentence-transformers` for production.",
    ]

    with open(output_path, "w") as f:
        f.write("\n".join(lines))

    print(f"\n  ✅ Report written to: {output_path}")
