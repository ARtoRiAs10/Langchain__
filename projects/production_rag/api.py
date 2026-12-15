"""FastAPI serving layer for the production RAG project.
POST /query {question} -> {answer, mode, citations}; GET /health.
Bundle corpus is loaded at import (small, seeded); swap corpus.py for a real
ingestion pipeline (chunk_text from lesson 06) in deployments."""
from fastapi import FastAPI
from pydantic import BaseModel, Field

from .corpus import CORPUS
from .rag import answer, make_service

app = FastAPI(title="LangChain Production RAG", version="1.0.0")
_service = make_service(CORPUS)


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health():
    return {"status": "healthy", "docs": len(CORPUS)}


@app.post("/query")
def query(q: Query):
    return answer(_service, q.question)


@app.get("/docs-count")
def docs_count():
    return {"documents": len(CORPUS)}
