# Contributing to chunking-comparator

Thanks for your interest in contributing. This project is actively being built
and collaboration is welcome at every stage.

## What we're building

A tool that accepts any document, recommends the right RAG chunking strategy,
and generates production-ready code. The roadmap runs from a CLI tool today
to a full SaaS product.

See the [open issues](https://github.com/Navashub/chunking-comparator/issues)
for a full list of what needs to be built. Each issue is tied to a milestone
so you can see where it fits in the bigger picture.

---

## Getting started

```bash
git clone https://github.com/Navashub/chunking-comparator
cd chunking-comparator
pip install -r requirements.txt
uvicorn api.app:app --reload --port 8000
```

Visit `http://localhost:8000/docs` to see the API running.

---

## Project structure

```
chunking-comparator/
├── api/             # FastAPI application
├── strategies/      # One file per chunking strategy
├── evals/           # Scoring and evaluation engine
├── parser/          # File type parsers (txt, pdf, docx, md)
├── smart_chunk.py   # Auto strategy router
├── main.py          # CLI entry point
└── sample_docs/     # Sample documents for testing
```

---

## How to contribute

### 1. Pick an issue

Browse the [issues](https://github.com/Navashub/chunking-comparator/issues).
Issues labelled **good first issue** are a good starting point if you are new
to the project.

Comment on the issue to let others know you are working on it.

### 2. Branch naming

```
feat/your-feature-name
fix/what-you-are-fixing
docs/what-you-are-documenting
```

Example:
```bash
git checkout -b feat/code-generation-endpoint
```

### 3. The interface contract

Every file in `strategies/` must export exactly one function:

```python
def chunk(text: str) -> list[str]:
    ...
```

If you are adding a new strategy, follow this signature. The eval engine,
the API, and `smart_chunk()` all depend on it.

### 4. Test before opening a PR

```bash
# Run the API and confirm it starts cleanly
uvicorn api.app:app --reload --port 8000

# Test your changes with a sample document
python main.py sample_docs/medical.txt --eval

# If you changed an endpoint, test it with curl
curl -X POST http://localhost:8000/smart \
  -F "file=@sample_docs/medical.txt"
```

All existing endpoints must still return correct results after your change.

### 5. Open a pull request

- Title: same as your issue title
- Description: what you changed and why
- Link the issue: `Closes #issue_number`
- Keep PRs focused — one issue per PR

---

## Adding a new file type parser

New parsers go in `parser/document.py`. Follow this pattern:

```python
def _parse_xyz(file_bytes: bytes) -> ParsedDocument:
    text = ...  # extract text from the file
    return ParsedDocument(
        text=text,
        file_type="xyz",
        page_count=1,
        char_count=len(text),
    )
```

Then add `.xyz` to `SUPPORTED_EXTENSIONS` and add an `elif` branch in the
`parse()` function. That is it — the API picks it up automatically.

---

## Adding a new chunking strategy

1. Create `strategies/your_strategy.py` with a `chunk(text) -> list[str]` function
2. Add it to the `STRATEGIES` dict in `api/app.py` and `main.py`
3. Add a `boundary_quality_score` heuristic for it in `evals/evaluator.py`
4. Add detection logic in `smart_chunk.py` if it should be auto-selected
5. Include a sample output in your PR description showing it working

---

## Versioning

| Version | Focus |
|---------|-------|
| v0.5.0 | ✅ CLI tool — 5 strategies, eval engine |
| v1.0.0 | ✅ smart_chunk() + FastAPI wrapper |
| v1.1.0 | ✅ File type support — pdf, docx, md |
| v1.2.0 | Code generation endpoint |
| v1.3.0 | Query testing endpoint |
| v1.4.0 | Downloadable PDF quality report |
| v2.0.0 | Auth + user accounts |
| v2.2.0 | Stripe billing |
| v3.0.0 | Web UI |

---

## Questions

Open a [discussion](https://github.com/Navashub/chunking-comparator/discussions)
or comment directly on the relevant issue.

---

*Built by [Navas](https://github.com/Navashub) · RAG-PROJECTS*