"""
api/app.py — Chunking Comparator API
======================================
FastAPI application that exposes the chunking engine over HTTP.

ENDPOINTS
==========

  POST /analyze
    Upload a .txt document.
    Returns: smart strategy recommendation + all 5 strategy scores.
    This is the main endpoint — the one users hit first.

  POST /chunk
    Upload a .txt document + specify a strategy name.
    Returns: the actual chunks for that strategy.
    Use this when the user accepts the recommendation and wants the chunks.

  POST /smart
    Upload a .txt document.
    Returns: smart_chunk() result — recommended strategy + chunks + explanation.
    This is the "just do it for me" endpoint.

  GET /strategies
    Returns the list of available strategies and what each does.
    Useful for a frontend dropdown.

  GET /health
    Basic health check. Returns {"status": "ok"}.

RUNNING LOCALLY
================
  uvicorn api.app:app --reload --port 8000

Then visit:
  http://localhost:8000/docs     ← Swagger UI (interactive)
  http://localhost:8000/redoc    ← ReDoc (clean docs)
"""

import os
import sys
import statistics

# Allow imports from the project root (strategies/, evals/, smart_chunk.py)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from strategies import fixed_size, fixed_overlap, recursive, markdown_aware, semantic
from evals.evaluator import score_strategy
from smart_chunk import smart_chunk


# ── App setup ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="RAG Chunking Comparator API",
    description=(
        "Upload a document and get the right chunking strategy automatically. "
        "Compares all strategies with evaluation scores and explains the recommendation."
    ),
    version="1.0.0",
)

# Allow all origins for now (lock this down when you add auth)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Strategy registry ─────────────────────────────────────────────────────────

STRATEGIES = {
    "fixed_size":     fixed_size.chunk,
    "fixed_overlap":  fixed_overlap.chunk,
    "recursive":      recursive.chunk,
    "markdown_aware": markdown_aware.chunk,
    "semantic":       semantic.chunk,
}

STRATEGY_DESCRIPTIONS = {
    "fixed_size":     "Split every N characters. Baseline only — cuts mid-sentence.",
    "fixed_overlap":  "Fixed-size with repeated tail. Reduces hard boundary cuts.",
    "recursive":      "Tries paragraph → sentence → word breaks. Best general-purpose default.",
    "markdown_aware": "Splits on # and ## headers. Best for structured documents.",
    "semantic":       "Detects topic shifts via cosine similarity. Best for unstructured long text.",
}


# ── Helper ────────────────────────────────────────────────────────────────────

async def _read_upload(file: UploadFile) -> str:
    """Read uploaded file content. Validates it's a .txt file."""
    if not file.filename.endswith(".txt"):
        raise HTTPException(
            status_code=400,
            detail=f"Only .txt files are supported right now. Got: {file.filename}"
        )
    raw = await file.read()
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")   # fallback encoding


def _chunk_preview(chunks: list[str], max_chars: int = 150) -> list[str]:
    """Return first 3 chunks truncated to max_chars for API responses."""
    previews = []
    for c in chunks[:3]:
        text = c.replace("\n", " ").strip()
        previews.append(text[:max_chars] + ("..." if len(text) > max_chars else ""))
    return previews


# ── Response models ───────────────────────────────────────────────────────────

class StrategyScore(BaseModel):
    strategy:         str
    num_chunks:       int
    avg_size:         float
    coherence:        float
    boundary_quality: float
    granularity_fit:  float
    consistency:      float
    coverage:         float
    overall:          float


class AnalyzeResponse(BaseModel):
    filename:            str
    doc_length:          int
    recommendation:      str
    recommendation_confidence: float
    recommendation_reason: str
    signals:             dict
    all_scores:          list[StrategyScore]
    winner:              StrategyScore


class ChunkResponse(BaseModel):
    filename:    str
    strategy:    str
    num_chunks:  int
    avg_size:    float
    chunks:      list[str]
    previews:    list[str]


class SmartResponse(BaseModel):
    filename:             str
    strategy:             str
    confidence:           float
    reason:               str
    signals:              dict
    alternatives:         list[dict]
    recommended_settings: dict
    num_chunks:           int
    avg_size:             float
    previews:             list[str]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Basic health check."""
    return {"status": "ok", "version": "1.0.0"}


@app.get("/strategies")
def list_strategies():
    """List all available chunking strategies."""
    return {
        "strategies": [
            {"name": name, "description": desc}
            for name, desc in STRATEGY_DESCRIPTIONS.items()
        ]
    }


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    """
    Upload a .txt document to get:
    - A recommended strategy with explanation
    - Evaluation scores for ALL strategies side by side
    - The winner based on scoring

    This is the main endpoint. Use it to understand which strategy
    suits your document before committing to one.
    """
    text = await _read_upload(file)

    # Run smart_chunk to get the recommendation
    smart_result = smart_chunk(text)

    # Score all strategies
    all_scores = []
    for name, fn in STRATEGIES.items():
        chunks = fn(text)
        score  = score_strategy(name, chunks, text)
        all_scores.append(StrategyScore(**score))

    # Sort by overall score descending
    all_scores.sort(key=lambda s: s.overall, reverse=True)
    winner = all_scores[0]

    return AnalyzeResponse(
        filename=file.filename,
        doc_length=len(text),
        recommendation=smart_result.strategy,
        recommendation_confidence=smart_result.confidence,
        recommendation_reason=smart_result.reason,
        signals=smart_result.signals,
        all_scores=all_scores,
        winner=winner,
    )


@app.post("/chunk", response_model=ChunkResponse)
async def chunk_document(
    file: UploadFile = File(...),
    strategy: str    = Form(...),
):
    """
    Upload a .txt document and choose a specific strategy.
    Returns all chunks for that strategy.

    Use this after /analyze when you've decided which strategy to use
    and want the actual chunks back.
    """
    if strategy not in STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown strategy '{strategy}'. Choose from: {list(STRATEGIES.keys())}"
        )

    text   = await _read_upload(file)
    chunks = STRATEGIES[strategy](text)
    sizes  = [len(c) for c in chunks]
    avg    = round(statistics.mean(sizes), 1) if sizes else 0

    return ChunkResponse(
        filename=file.filename,
        strategy=strategy,
        num_chunks=len(chunks),
        avg_size=avg,
        chunks=chunks,
        previews=_chunk_preview(chunks),
    )


@app.post("/smart", response_model=SmartResponse)
async def smart_analyze(file: UploadFile = File(...)):
    """
    Upload a .txt document and let the system pick the best strategy
    automatically. Returns chunks + full explanation of why.

    This is the "just do it for me" endpoint — ideal for users who
    don't want to think about chunking strategy selection.
    """
    text   = await _read_upload(file)
    result = smart_chunk(text)

    sizes = [len(c) for c in result.chunks]
    avg   = round(statistics.mean(sizes), 1) if sizes else 0

    return SmartResponse(
        filename=file.filename,
        strategy=result.strategy,
        confidence=result.confidence,
        reason=result.reason,
        signals=result.signals,
        alternatives=result.alternatives,
        recommended_settings=result.recommended_settings,
        num_chunks=len(result.chunks),
        avg_size=avg,
        previews=_chunk_preview(result.chunks),
    )
