import asyncio
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .graph import build_graph
from .repository import NovelRepository

router = APIRouter(prefix="/graph", tags=["graph"])
_graph = None


def _default_graph():
    """configure()로 지정하지 않았다면 환경 설정(DATABASE_URL, LiteLLM)으로 저장소를 만든다."""
    from .embeddings import LiteLLMEmbedder
    from .postgres_repo import PostgresRepository, init_schema

    init_schema()
    return build_graph(PostgresRepository(embedder=LiteLLMEmbedder()))


def configure(repo: NovelRepository, model: Optional[str] = None) -> None:
    global _graph
    _graph = build_graph(repo, model)


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class AskRequest(BaseModel):
    query: str
    history: list[HistoryItem] = []


class AskResponse(BaseModel):
    answer: str
    intent: Optional[str] = None
    works: list[dict] = []
    citations: list[dict] = []


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    global _graph
    if _graph is None:
        try:
            _graph = await asyncio.to_thread(_default_graph)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"graph not configured: {e}")
    out = await _graph.ainvoke(
        {"query": req.query, "history": [h.model_dump() for h in req.history]}
    )
    d = out.get("decision")
    return AskResponse(
        answer=out.get("answer", ""),
        intent=d.intent if d else None,
        works=out.get("works", []),
        citations=out.get("citations", []),
    )
