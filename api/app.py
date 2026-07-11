"""
api/app.py — Chunking Comparator API v1.1.0
"""

import os
import sys
import statistics

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

from strategies import fixed_size, fixed_overlap, recursive, markdown_aware, semantic
from evals.evaluator import score_strategy
from smart_chunk import smart_chunk
from parser.document import parse, SUPPORTED_EXTENSIONS


app = FastAPI(
    title="RAG Chunking Comparator API",
    description=(
        "Upload any document (.txt, .pdf, .docx, .md) and get the right "
        "chunking strategy automatically."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STRATEGIES = {
    "fixed_size":     fixed_size.chunk,
    "fixed_overlap":  fixed_overlap.chunk,
    "recursive":      recursive.chunk,
    "markdown_aware": markdown_aware.chunk,
    "semantic":       semantic.chunk,
}

STRATEGY_DESCRIPTIONS = {
    "fixed_size":     "Split every N characters. Baseline only.",
    "fixed_overlap":  "Fixed-size with repeated tail. Reduces hard boundary cuts.",
    "recursive":      "Paragraph → sentence → word breaks. Best general-purpose default.",
    "markdown_aware": "Splits on # and ## headers. Best for structured documents.",
    "semantic":       "Detects topic shifts via cosine similarity. Best for long unstructured text.",
}


async def _parse_upload(file: UploadFile) -> tuple[str, dict]:
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    filename  = file.filename or ""

    if not any(filename.lower().endswith(ext) for ext in SUPPORTED_EXTENSIONS):
        ext = filename.rsplit(".", 1)[-1] if "." in filename else "unknown"
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Supported: {supported}"
        )

    raw = await file.read()
    try:
        parsed = parse(raw, filename)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except ImportError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return parsed.text, {
        "file_type":  parsed.file_type,
        "page_count": parsed.page_count,
        "char_count": parsed.char_count,
        "warning":    parsed.warning,
    }


def _chunk_preview(chunks: list[str], max_chars: int = 150) -> list[str]:
    previews = []
    for c in chunks[:3]:
        text = c.replace("\n", " ").strip()
        previews.append(text[:max_chars] + ("..." if len(text) > max_chars else ""))
    return previews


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

class FileMeta(BaseModel):
    file_type:  str
    page_count: int
    char_count: int
    warning:    Optional[str] = None

class AnalyzeResponse(BaseModel):
    filename:                  str
    file_meta:                 FileMeta
    doc_length:                int
    recommendation:            str
    recommendation_confidence: float
    recommendation_reason:     str
    signals:                   dict
    all_scores:                list[StrategyScore]
    winner:                    StrategyScore

class ChunkResponse(BaseModel):
    filename:   str
    file_meta:  FileMeta
    strategy:   str
    num_chunks: int
    avg_size:   float
    chunks:     list[str]
    previews:   list[str]

class SmartResponse(BaseModel):
    filename:             str
    file_meta:            FileMeta
    strategy:             str
    confidence:           float
    reason:               str
    signals:              dict
    alternatives:         list[dict]
    recommended_settings: dict
    num_chunks:           int
    avg_size:             float
    previews:             list[str]


@app.get("/health")
def health():
    return {
        "status":               "ok",
        "version":              "1.1.0",
        "supported_file_types": sorted(SUPPORTED_EXTENSIONS),
    }

@app.get("/strategies")
def list_strategies():
    return {
        "strategies": [
            {"name": name, "description": desc}
            for name, desc in STRATEGY_DESCRIPTIONS.items()
        ]
    }

@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(file: UploadFile = File(...)):
    """Upload a document to score all 5 strategies and get a recommendation."""
    text, file_meta = await _parse_upload(file)
    smart_result    = smart_chunk(text)

    all_scores = []
    for name, fn in STRATEGIES.items():
        chunks = fn(text)
        score  = score_strategy(name, chunks, text)
        all_scores.append(StrategyScore(**score))

    all_scores.sort(key=lambda s: s.overall, reverse=True)

    return AnalyzeResponse(
        filename=file.filename,
        file_meta=FileMeta(**file_meta),
        doc_length=len(text),
        recommendation=smart_result.strategy,
        recommendation_confidence=smart_result.confidence,
        recommendation_reason=smart_result.reason,
        signals=smart_result.signals,
        all_scores=all_scores,
        winner=all_scores[0],
    )

@app.post("/chunk", response_model=ChunkResponse)
async def chunk_document(file: UploadFile = File(...), strategy: str = Form(...)):
    """Upload a document and get chunks for a specific strategy."""
    if strategy not in STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown strategy '{strategy}'. Choose from: {list(STRATEGIES.keys())}"
        )
    text, file_meta = await _parse_upload(file)
    chunks = STRATEGIES[strategy](text)
    sizes  = [len(c) for c in chunks]
    return ChunkResponse(
        filename=file.filename,
        file_meta=FileMeta(**file_meta),
        strategy=strategy,
        num_chunks=len(chunks),
        avg_size=round(statistics.mean(sizes), 1) if sizes else 0,
        chunks=chunks,
        previews=_chunk_preview(chunks),
    )

@app.post("/smart", response_model=SmartResponse)
async def smart_analyze(file: UploadFile = File(...)):
    """Upload a document and let the system pick the best strategy automatically."""
    text, file_meta = await _parse_upload(file)
    result = smart_chunk(text)
    sizes  = [len(c) for c in result.chunks]
    return SmartResponse(
        filename=file.filename,
        file_meta=FileMeta(**file_meta),
        strategy=result.strategy,
        confidence=result.confidence,
        reason=result.reason,
        signals=result.signals,
        alternatives=result.alternatives,
        recommended_settings=result.recommended_settings,
        num_chunks=len(result.chunks),
        avg_size=round(statistics.mean(sizes), 1) if sizes else 0,
        previews=_chunk_preview(result.chunks),
    )