"""
main.py — RAG Chunking Comparator CLI
=======================================
Entry point for the tool. Accepts a document path, runs all (or one)
chunking strategies, prints a comparison report, and optionally scores them.

USAGE EXAMPLES:
  # Run all strategies on one document, show report
  python main.py sample_docs/medical.txt

  # Run all strategies + evaluation scores
  python main.py sample_docs/medical.txt --eval

  # Run all strategies on ALL sample docs + cross-document summary
  python main.py --eval-all

  # Run only one strategy
  python main.py sample_docs/fastapi_guide.txt --strategy recursive

  # Export report to markdown file
  python main.py sample_docs/medical.txt --output reports/medical_report.md

  # Show similarity scores for semantic chunking
  python main.py sample_docs/medical.txt --strategy semantic --show-similarity
"""

import os
import sys
import argparse

from strategies import fixed_size, fixed_overlap, recursive, markdown_aware, semantic
from report import print_report, print_summary_table, export_markdown
from evals.evaluator import score_strategy, print_eval_report, print_cross_doc_summary


# ── Strategy registry ─────────────────────────────────────────────────────────
# Adding a new strategy? Just add it here. main.py needs no other changes.

STRATEGIES = {
    "fixed_size":     fixed_size.chunk,
    "fixed_overlap":  fixed_overlap.chunk,
    "recursive":      recursive.chunk,
    "markdown_aware": markdown_aware.chunk,
    "semantic":       semantic.chunk,
}

SAMPLE_DOCS_DIR = os.path.join(os.path.dirname(__file__), "sample_docs")


# ── Run one document ──────────────────────────────────────────────────────────

def run_on_document(
    filepath: str,
    strategy_filter: str = None,
    show_eval: bool = False,
    output_path: str = None,
    show_similarity: bool = False,
) -> list[dict]:
    """
    Load a document, run strategies, print report, optionally score them.

    Args:
        filepath:        Path to the .txt document
        strategy_filter: If set, run only this strategy name
        show_eval:       If True, print evaluation scores
        output_path:     If set, write report to this .md file
        show_similarity: If True, show similarity scores (semantic only)

    Returns:
        List of eval result dicts (empty if show_eval=False)
    """
    if not os.path.exists(filepath):
        print(f"❌ File not found: {filepath}")
        sys.exit(1)

    with open(filepath, encoding="utf-8") as f:
        text = f.read()

    doc_name = os.path.basename(filepath)

    print(f"\n{'━' * 65}")
    print(f"  Document : {doc_name}")
    print(f"  Size     : {len(text):,} characters")
    print(f"{'━' * 65}")

    all_stats   = []
    eval_results = []

    for name, fn in STRATEGIES.items():
        if strategy_filter and name != strategy_filter:
            continue

        # Special case: semantic with similarity display
        if name == "semantic" and show_similarity and not strategy_filter or \
           name == "semantic" and show_similarity and strategy_filter == "semantic":
            chunks, scores = semantic.chunk(text, return_similarity_scores=True)
            _print_similarity_scores(scores)
        else:
            chunks = fn(text)

        stats = print_report(name, chunks, doc_name)
        all_stats.append(stats)

        if show_eval:
            result = score_strategy(name, chunks, text)
            eval_results.append(result)

    # Summary table across all strategies
    if len(all_stats) > 1:
        print_summary_table(all_stats)

    # Evaluation report
    if show_eval and eval_results:
        print_eval_report(eval_results, doc_name)

    # Export to markdown
    if output_path and all_stats:
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
        export_markdown(all_stats, filepath, output_path)

    return eval_results


def _print_similarity_scores(scores: list[float]) -> None:
    """Print an ASCII heatmap of sentence-to-sentence similarity scores."""
    if not scores:
        return
    print("\n  ── Semantic Similarity Heatmap ─────────────────────────────")
    print("  (shows topic shifts — lower bar = bigger jump in meaning)\n")
    max_score = max(scores) if scores else 1.0
    for i, score in enumerate(scores):
        bar    = "█" * int(score * 30) + "░" * (30 - int(score * 30))
        marker = "  ← CUT" if score <= sorted(scores)[int(len(scores) * 0.25)] else ""
        print(f"  [{i:2d}→{i+1:2d}] {bar} {score:.3f}{marker}")
    print()


# ── Run all documents ─────────────────────────────────────────────────────────

def run_on_all_docs(show_eval: bool = True) -> None:
    """
    Run all strategies on every .txt file in sample_docs/ and print
    a cross-document summary showing which strategy wins where.
    """
    txt_files = [
        os.path.join(SAMPLE_DOCS_DIR, f)
        for f in os.listdir(SAMPLE_DOCS_DIR)
        if f.endswith(".txt")
    ]

    if not txt_files:
        print(f"❌ No .txt files found in {SAMPLE_DOCS_DIR}/")
        sys.exit(1)

    all_results = {}
    for filepath in sorted(txt_files):
        doc_name     = os.path.basename(filepath)
        eval_results = run_on_document(filepath, show_eval=True)
        all_results[doc_name] = eval_results

    print_cross_doc_summary(all_results)


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="RAG Chunking Comparator — compare chunking strategies on any document.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py sample_docs/medical.txt
  python main.py sample_docs/medical.txt --eval
  python main.py sample_docs/fastapi_guide.txt --strategy semantic --show-similarity
  python main.py --eval-all
        """
    )
    parser.add_argument(
        "filepath",
        nargs="?",
        help="Path to the .txt document to chunk"
    )
    parser.add_argument(
        "--strategy",
        choices=list(STRATEGIES.keys()),
        help="Run only one strategy instead of all"
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Show evaluation scores (coherence, boundary quality, etc.)"
    )
    parser.add_argument(
        "--eval-all",
        action="store_true",
        help="Run all strategies on all sample_docs/*.txt files + cross-doc summary"
    )
    parser.add_argument(
        "--output",
        metavar="FILE.md",
        help="Export report to a markdown file"
    )
    parser.add_argument(
        "--show-similarity",
        action="store_true",
        help="Show sentence similarity heatmap (semantic strategy only)"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.eval_all:
        run_on_all_docs(show_eval=True)
        return

    if not args.filepath:
        print("❌ Please provide a filepath, or use --eval-all to run on all sample docs.")
        print("   Example: python main.py sample_docs/medical.txt --eval")
        sys.exit(1)

    run_on_document(
        filepath=args.filepath,
        strategy_filter=args.strategy,
        show_eval=args.eval,
        output_path=args.output,
        show_similarity=args.show_similarity,
    )


if __name__ == "__main__":
    main()
