import asyncio
from typing import Literal, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from .graph import build_graph
from .repository import NovelRepository


from langfuse.langchain import CallbackHandler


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
    base_works: list[dict] = []  # 질문에 나온 작품 중 찾은 작품 (work_id, title 등)
    missing_titles: list[str] = []  # 질문에 나왔지만 찾지 못한 제목


@router.post("/ask", response_model=AskResponse)
async def ask(req: AskRequest):
    global _graph
    if _graph is None:
        try:
            _graph = await asyncio.to_thread(_default_graph)
        except Exception as e:
            raise HTTPException(status_code=503, detail=f"graph not configured: {e}")
    # 요청마다 새 핸들러를 만들어 질문 하나 = 트레이스 하나로 기록 (노드별 입력·출력 상태 포함)
    callbacks = [CallbackHandler()] if CallbackHandler else []
    out = await _graph.ainvoke(
        {"query": req.query, "history": [h.model_dump() for h in req.history]},
        config={"callbacks": callbacks, "run_name": "graph-ask"},
    )
    d = out.get("decision")
    return AskResponse(
        answer=out.get("answer", ""),
        intent=d.intent if d else None,
        works=out.get("works", []),
        citations=out.get("citations", []),
        base_works=out.get("resolved", []),
        missing_titles=out.get("missing", []),
    )