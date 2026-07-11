# chunking-comparator

A CLI tool that runs five RAG chunking strategies on any `.txt, .pdf, .md` document and compares them with evaluation scores.

Built as part of the **RAG-PROJECTS** portfolio at [Navashub](https://github.com/Navashub) in collaboration with [Shaquille](https://github.com/ShaqMK).

---

## What It Does

Chunking is one of the most impactful decisions in a RAG pipeline. This tool lets you:
- See exactly how each strategy splits the same document
- Score each strategy across five quality metrics
- Discover that **the best strategy depends on the document type**

---

## Setup

```bash
git clone https://github.com/Navashub/chunking-comparator
cd chunking-comparator
pip install -r requirements.txt
```

---

## Usage

```bash
# Run all strategies on a document
python main.py sample_docs/medical.txt

# Run all strategies + evaluation scores
python main.py sample_docs/medical.txt --eval

# Run all strategies on ALL sample docs + cross-doc summary (most useful)
python main.py --eval-all

# Run only one strategy
python main.py sample_docs/fastapi_guide.txt --strategy recursive

# Show semantic similarity heatmap
python main.py sample_docs/medical.txt --strategy semantic --show-similarity

# Export report to markdown
python main.py sample_docs/medical.txt --output reports/medical_report.md
```

---

## The Five Strategies

| Strategy | How It Splits | Best For |
|---|---|---|
| `fixed_size` | Every N characters | Baseline only |
| `fixed_overlap` | Every N chars, repeated tail | Quick upgrade over fixed |
| `recursive` | Paragraph → sentence → word (priority order) | General-purpose text |
| `markdown_aware` | By `#` and `##` headers | Structured docs/wikis |
| `semantic` | Where cosine similarity drops (topic shifts) | Topic-rich unstructured text |

---

## Evaluation Metrics

| Metric | Weight | Measures |
|---|---|---|
| Coherence | 30% | Chunks ending on complete sentences |
| Boundary quality | 25% | Chunk boundaries aligning with topic shifts |
| Granularity fit | 20% | Avg chunk size close to RAG ideal (~300 chars) |
| Consistency | 15% | Uniformity of chunk sizes |
| Coverage | 10% | How much of the original doc is preserved |

---

## Upgrading Semantic Chunking

`semantic.py` uses TF-IDF by default (works offline). For better results, swap two lines:

```python
# Replace this:
vectorizer = TfidfVectorizer()
vectors    = vectorizer.fit_transform(sentences).toarray()

# With this:
from sentence_transformers import SentenceTransformer
vectors = SentenceTransformer("all-MiniLM-L6-v2").encode(sentences)
```

Then `pip install sentence-transformers`. Everything else stays the same.

---

## Project Structure

```
chunking-comparator/
├── main.py                  # CLI entry point
├── strategies/
│   ├── fixed_size.py
│   ├── fixed_overlap.py
│   ├── recursive.py
│   ├── markdown_aware.py
│   └── semantic.py
├── evals/
│   └── evaluator.py         # Scoring engine
├── report.py                # Report printer
├── sample_docs/
│   ├── medical.txt          # Structured (has headers)
│   ├── fastapi_guide.txt    # Unstructured (no headers)
│   └── changelog.txt        # Mixed (versioned entries)
└── requirements.txt
```

---

*RAG-PROJECTS · Navashub*
